"""Tests for the structured bound 3DGS splat pipeline & shared splat-viewer integration."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import sys
import threading
import urllib.request

import numpy as np
from PIL import Image
import pytest

STUDIO_ROOT = Path(__file__).resolve().parents[1] / "studio"
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from puppet_studio.cli import main as cli_main  # noqa: E402
from puppet_studio.splat.laplacian_skin import compute_laplacian_weights, transfer_weights_to_mesh  # noqa: E402
from puppet_studio.splat.pipeline import (  # noqa: E402
    discover_splat_characters,
    init_splat_character,
    load_pipeline,
    mark_stage_done,
    mark_stage_failed,
    mark_stage_running,
)
from puppet_studio.splat.prep import (  # noqa: E402
    harmonic_diffuse_vertex_colors,
    inpaint_rgba_edge,
    normals_to_quats_wxyz,
)
from puppet_studio.server import create_server  # noqa: E402


def test_pipeline_lifecycle_and_staleness(tmp_path: Path):
    cdir = tmp_path / "hero-01"
    mesh = tmp_path / "mesh.glb"
    mesh.write_bytes(b"glTF")
    r0 = tmp_path / "r0"
    r0.mkdir()

    doc = init_splat_character(cdir, source_mesh=mesh, r0_data=r0, project_profile="rusty-dagger")
    assert doc["stages"]["source"]["status"] == "done"
    assert doc["stages"]["rig"]["status"] == "pending"
    assert doc["project_profile"] == "rusty-dagger"

    mark_stage_running(cdir, "rig", host="local")
    assert load_pipeline(cdir)["stages"]["rig"]["status"] == "running"

    mark_stage_done(cdir, "rig", seconds=7.2, metrics={"unweighted_after_heat": 0, "gate_passed": True})
    mark_stage_done(cdir, "prep", seconds=18.5, metrics={"alignment_iou": 0.88})
    mark_stage_done(cdir, "bake", host="gpu-lab", seconds=505.0, metrics={"heldout_psnr": 25.4})

    # Re-running `rig` must mark downstream `prep` and `bake` as stale automatically
    mark_stage_done(cdir, "rig", seconds=6.8, metrics={"unweighted_after_heat": 0, "gate_passed": True})
    reloaded = load_pipeline(cdir)
    assert reloaded["stages"]["rig"]["status"] == "done"
    assert reloaded["stages"]["prep"]["status"] == "stale"
    assert reloaded["stages"]["bake"]["status"] == "stale"
    assert reloaded["stages"]["export"]["status"] == "pending"

    mark_stage_failed(cdir, "prep", "disk full")
    assert load_pipeline(cdir)["stages"]["prep"]["status"] == "failed"
    assert "disk full" in load_pipeline(cdir)["stages"]["prep"]["error"]

    # Workspace discovery finds the character
    found = discover_splat_characters(tmp_path)
    assert len(found) == 1
    assert found[0]["id"] == "hero-01"
    assert found[0]["stages"]["rig"] == "done"


def test_laplacian_skin_handles_isolated_vertex_and_smooth_wrist():
    # Simple forearm+hand tube mesh along X from 0.25 to 0.45 plus 1 isolated vertex (deg=0!)
    xs = np.linspace(0.25, 0.45, 9)
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    verts = []
    for x in xs:
        for a in angles:
            verts.append([x, 0.03 * np.cos(a), 0.90 + 0.03 * np.sin(a)])
    verts.append([0.36, 0.0, 0.90])  # isolated deg=0 vertex
    V = np.array(verts, dtype=np.float64)

    faces = []
    ring = len(angles)
    for i in range(len(xs) - 1):
        for j in range(ring):
            j2 = (j + 1) % ring
            a = i * ring + j
            b = i * ring + j2
            c = (i + 1) * ring + j
            d = (i + 1) * ring + j2
            faces.append([a, b, d])
            faces.append([a, d, c])
    F = np.array(faces, dtype=np.int32)

    bone_names = ["LeftForeArm", "LeftHand"]
    heads = np.array([[0.22, 0.0, 0.90], [0.35, 0.0, 0.90]], dtype=np.float64)
    tails = np.array([[0.35, 0.0, 0.90], [0.46, 0.0, 0.90]], dtype=np.float64)

    W, _, stats = compute_laplacian_weights(V, F, bone_names, heads, tails, smooth_strength=0.85)
    assert np.all(np.isfinite(W))
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-5)
    assert stats["Left_hand_proxy_verts"] > 0
    assert stats["Left_wrist_blend_verts"] > 0  # smooth transition across the wrist, not a cliff

    ids, weights = transfer_weights_to_mesh(V, W, V[:10])
    assert ids.shape == (10, 2)
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-4)


def test_inpaint_rgba_edge_cleans_halo_and_preserves_alpha():
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    # Interior opaque orange square
    arr[10:22, 10:22] = [240, 120, 40, 255]
    # Semi-transparent border contaminated with grey backdrop (128, 128, 128)
    arr[9, 10:22] = [128, 128, 128, 120]
    arr[22, 10:22] = [128, 128, 128, 80]

    cleaned_arr, n_cleaned = inpaint_rgba_edge(arr, alpha_thresh=230, radius_px=8.0)
    assert n_cleaned == 24
    # Exact alpha channel preserved bit-for-bit
    assert np.array_equal(cleaned_arr[..., 3], arr[..., 3])
    # Semi-transparent border RGB replaced with interior orange
    assert np.all(cleaned_arr[9, 10:22, :3] == np.array([240, 120, 40]))
    assert np.all(cleaned_arr[22, 10:22, :3] == np.array([240, 120, 40]))


def test_normals_to_quats_and_harmonic_diffusion():
    normals = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    q = normals_to_quats_wxyz(normals)
    assert q.shape == (4, 4)
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)

    # 3-vertex triangle: 2 vertices observed red, 1 vertex occluded (w=0) -> must diffuse red, not grey!
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    tri = np.array([[0, 1, 2]], dtype=np.int32)
    dom_bone = np.array([0, 0, 0], dtype=np.int32)
    obs_c = np.array([[1.0, 0.2, 0.1], [1.0, 0.2, 0.1], [0.0, 0.0, 0.0]], dtype=np.float64)
    obs_w = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    C = harmonic_diffuse_vertex_colors(pos, tri, dom_bone, obs_c, obs_w)
    assert np.allclose(C[2], [1.0, 0.2, 0.1], atol=0.02)


def test_cli_init_status_and_dry_run_bake(tmp_path: Path, capsys):
    cdir = tmp_path / "npc-test"
    mesh = tmp_path / "clay.glb"
    mesh.write_bytes(b"glTF")
    r0 = tmp_path / "r0"
    r0.mkdir()

    assert cli_main(["splat", "init", str(cdir), "--mesh", str(mesh), "--r0-data", str(r0), "--mode", "fast"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["stages"]["source"] == "done"

    assert cli_main(["splat", "status", str(cdir), "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["id"] == "npc-test"

    # Mock minimal prep outputs for dry-run bake
    (cdir / "prep/fast").mkdir(parents=True)
    np.savez(cdir / "prep/fast/init_points.npz", points=np.zeros((4, 3)), colors=np.zeros((4, 3)), spacing=0.01)
    (cdir / "prep/transform.json").write_text(json.dumps({"scale": 0.58, "rotation": np.eye(3).tolist(), "translation": [0, 0, 0]}))

    assert cli_main(["splat", "bake", str(cdir), "--mode", "fast", "--dry-run"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["dry_run"] is True
    assert dry["steps"] == 10000
    assert dry["host"] == "den-m5"   # never the GPU lab: ComfyUI-only for splat work since 2026-11-28


def test_server_splat_endpoints_and_shared_viewer(tmp_path: Path):
    cdir = tmp_path / "c010"
    mesh = tmp_path / "clay.glb"
    mesh.write_bytes(b"glTF")
    r0 = tmp_path / "r0"
    r0.mkdir()
    init_splat_character(cdir, source_mesh=mesh, r0_data=r0)
    (cdir / "playable").mkdir()
    (cdir / "playable/character.json").write_text(json.dumps({"body": "fast-400k.vsplat", "rig": "scaffold.glb"}))

    srv = create_server(tmp_path, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        chars = json.loads(urllib.request.urlopen(f"{base}/api/splat/characters").read())
        assert len(chars["characters"]) == 1
        assert chars["characters"][0]["id"] == "c010"
        assert chars["characters"][0]["has_playable"] is True

        pipe = json.loads(urllib.request.urlopen(f"{base}/api/splat/c010/pipeline").read())
        assert pipe["pipeline"]["id"] == "c010"
        assert "splat-viewer/embed.html" in pipe["viewer_url"]

        # Shared splat-viewer static files served cleanly
        html = urllib.request.urlopen(f"{base}/splat-viewer/embed.html").read().decode("utf-8")
        assert "mountSplatPreview" in html
        js = urllib.request.urlopen(f"{base}/splat-viewer/index.js").read().decode("utf-8")
        assert "mountSplatAnnotator" in js

        # POST spatial splat defect ticket -> saves ticket + bridges into review-flags.json
        buf = io.BytesIO()
        Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(buf, format="PNG")
        png_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        req = urllib.request.Request(
            f"{base}/api/splat/c010/tickets",
            data=json.dumps({
                "kind": "skinning",
                "note": "wrist pinch",
                "beforePng": png_b64,
                "overlayPng": png_b64,
                "anchors": [{"world": [0.1, 0.9, 0.0], "jointName": "RightHand"}],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = json.loads(urllib.request.urlopen(req).read())
        assert resp["ok"] is True
        tid = resp["ticket"]["id"]
        assert (cdir / "splat-tickets" / tid / "ticket.json").exists()
        assert (cdir / "splat-tickets" / tid / "overlay.png").exists()
        flags = json.loads((cdir / "review-flags.json").read_text())
        assert any(f["id"] == tid and f["source"] == "splat-viewer" for f in flags["flags"])

        # GET tickets + resolve toggle + log endpoint + invalid stage rejection
        tlist = json.loads(urllib.request.urlopen(f"{base}/api/splat/c010/tickets").read())
        assert len(tlist["tickets"]) == 1 and tlist["tickets"][0]["id"] == tid

        rreq = urllib.request.Request(
            f"{base}/api/splat/c010/tickets/{tid}/resolve",
            data=json.dumps({"resolved": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        rresp = json.loads(urllib.request.urlopen(rreq).read())
        assert rresp["ticket"]["status"] == "resolved"
        flags2 = json.loads((cdir / "review-flags.json").read_text())
        assert all(f["resolved"] is True for f in flags2["flags"] if f["id"] == tid)

        log_resp = json.loads(urllib.request.urlopen(f"{base}/api/splat/c010/log?stage=bake").read())
        assert log_resp["character"] == "c010"

        # UI assets served cleanly
        splats_js = urllib.request.urlopen(f"{base}/splats.js").read().decode("utf-8")
        assert "PuppetStudioSplats" in splats_js
    finally:
        srv.shutdown()
        srv.server_close()
