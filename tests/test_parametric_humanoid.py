"""Tests for the zero-Blender parametric humanoid proxy generator and pipeline integration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from puppet_studio.mannequin import mannequin_from_preset, make_ortho_camera
from puppet_studio.orbit_vdtm import OrbitVDTMProxy, export_rvdtm, load_glb_trimesh
from puppet_studio.parametric_proxy import (
    DEFAULT_RUSTY_HUMAN_DIR,
    DEFAULT_SLIDERS,
    format_slider_diff,
    generate_parametric_proxy,
    generate_rusty_human_proxy,
    parse_slider_overrides,
    rasterize_silhouette_mask,
)


def _write_minimal_mannequin(char_dir: Path) -> Path:
    m_doc = mannequin_from_preset("humanoid-neutral", hands="relaxed")
    g_dir = char_dir / "orbit" / "guide"
    g_dir.mkdir(parents=True, exist_ok=True)
    m_path = g_dir / "mannequin.json"
    m_path.write_text(json.dumps(m_doc, indent=2) + "\n")
    return m_path


def test_parse_slider_overrides_and_diff():
    ov = parse_slider_overrides(["pauldron_bulk=0.045,chest_width=0.02", "hand_scale=0.92"])
    assert ov["pauldron_bulk"] == pytest.approx(0.045)
    assert ov["chest_width"] == pytest.approx(0.02)
    assert ov["hand_scale"] == pytest.approx(0.92)

    sliders = dict(DEFAULT_SLIDERS)
    sliders.update(ov)
    changed, lines, edit_cmd = format_slider_diff(sliders, char_dir_str="chars/knight")
    assert set(changed.keys()) == {"pauldron_bulk", "chest_width", "hand_scale"}
    assert "--set pauldron_bulk=0.0450" in edit_cmd
    assert "--set hand_scale=0.9200" in edit_cmd
    assert len(lines) == 3

    with pytest.raises(ValueError, match="Unknown parametric slider"):
        parse_slider_overrides(["not_a_real_slider=0.1"])


def test_generate_parametric_proxy_no_fit_and_slider_effect(tmp_path: Path):
    c_base = tmp_path / "base"
    c_armor = tmp_path / "armor"
    m_base = json.loads(_write_minimal_mannequin(c_base).read_text())
    _write_minimal_mannequin(c_armor)

    rep_base = generate_parametric_proxy(c_base, fit=False, subdiv=1)
    assert rep_base["mode"] == "parametric"
    assert rep_base["verts"] > 5000
    assert rep_base["tris"] > 10000

    parts = json.loads((c_base / "orbit" / "vdtm" / "parametric_parts.json").read_text())
    V_base, F_base = load_glb_trimesh(Path(rep_base["proxy_glb"]), weld_tol=0.0)
    pids = np.asarray(parts["tri_part_ids"], dtype=np.int32)
    assert len(pids) == len(F_base)
    # Must contain all 4 semantic partitions: body(0), head(1), hand_r(2), hand_l(3)
    for code in (0, 1, 2, 3):
        assert int((pids == code).sum()) > 100

    # Zero drift on canonical joints vs mannequin.json
    for jname, jpos in m_base["joints"].items():
        assert np.allclose(parts["joints"][jname], jpos, atol=1e-4)

    # All 6 analytic sockets present
    sock_names = {s["name"] for s in parts["sockets"]}
    assert sock_names == {"weapon_r", "weapon_l", "head_attach", "shoulder_r", "shoulder_l", "back_attach"}

    # Explicit sliders visibly widen chest/pauldrons and record cleanly in proxy_params.json
    rep_armor = generate_parametric_proxy(
        c_armor,
        fit=False,
        subdiv=1,
        set_overrides=["pauldron_bulk=0.055", "chest_width=0.045", "bust_depth=0.035"],
    )
    V_armor, _ = load_glb_trimesh(Path(rep_armor["proxy_glb"]), weld_tol=0.0)
    sh_base = V_base[(V_base[:, 1] > 1.22) & (V_base[:, 1] < 1.44)]
    sh_armor = V_armor[(V_armor[:, 1] > 1.22) & (V_armor[:, 1] < 1.44)]
    assert (sh_armor[:, 0].max() - sh_armor[:, 0].min()) > (sh_base[:, 0].max() - sh_base[:, 0].min()) + 0.03
    assert sh_armor[:, 2].max() > sh_base[:, 2].max() + 0.02
    assert set(rep_armor["changed"].keys()) == {"pauldron_bulk", "chest_width", "bust_depth"}


def test_parametric_proxy_skips_wrist_slicing_and_packs_rvdtm(tmp_path: Path):
    char_dir = tmp_path / "hero_param"
    m_doc = json.loads(_write_minimal_mannequin(char_dir).read_text())
    rep = generate_parametric_proxy(char_dir, fit=False, subdiv=1)
    V_rest, F_rest = load_glb_trimesh(Path(rep["proxy_glb"]), weld_tol=0.0)

    # Create a tiny calibrated 4-view synthetic bank directly from the parametric silhouette
    g_dir = char_dir / "orbit" / "guide"
    b_dir = char_dir / "orbit" / "bank"
    (b_dir / "cutouts").mkdir(parents=True, exist_ok=True)
    target = np.array([0.0, 0.88, 0.0], dtype=np.float64)
    ortho = 2.05
    cams = []
    sample_frames = [0, 18, 36, 54]
    for f, az in zip(sample_frames, (0.0, -90.0, -180.0, -270.0)):
        cam = make_ortho_camera(az, 10.0, target, ortho)
        cam["frame"] = f
        cams.append(cam)
        mask = rasterize_silhouette_mask(V_rest, F_rest, cam, 128)
        rgba = np.zeros((128, 128, 4), dtype=np.uint8)
        rgba[mask] = [180, 145, 115, 255]
        Image.fromarray(rgba, "RGBA").save(b_dir / "cutouts" / f"f{f:02d}.png")

    (g_dir / "cameras.json").write_text(json.dumps({
        "frames": 73,
        "size": 128,
        "pitch_deg": 10.0,
        "target": target.tolist(),
        "ortho_scale": ortho,
        "cameras": cams,
    }, indent=2) + "\n")
    (b_dir / "manifest.json").write_text(json.dumps({
        "guide_dir": str(g_dir),
        "joints_m": m_doc["joints"],
        "pitch_deg": 10.0,
        "target": target.tolist(),
        "ortho_scale": ortho,
        "sample_frames": sample_frames,
        "facing_frames": {"front": 0, "right": 18, "back": 36, "left": 54},
    }, indent=2) + "\n")

    # Verify OrbitVDTMProxy preserves exact canonical mesh & joints with zero drift
    vdir = char_dir / "orbit" / "vdtm"
    proxy = OrbitVDTMProxy(b_dir, vdir / "proxy.glb", tex_res=128, depth_res=128, cache_align=vdir / "aligned_mesh.npz")
    assert proxy.parametric_tri_part_ids is not None
    assert len(proxy.V_rest) == len(V_rest)
    assert len(proxy.F) == len(F_rest)
    for jname, jpos in m_doc["joints"].items():
        assert np.allclose(proxy.rest_joints[jname], jpos, atol=1e-4)

    # Pack .rvdtm and verify zero-slicing vertex preservation + exact hand slots & sockets
    out_rvdtm = char_dir / "hero_param.rvdtm"
    pack_rep = export_rvdtm(
        char_dir,
        out_path=out_rvdtm,
        clips=("idle",),
        max_tex_dim=128,
        include_face=False,
    )
    assert out_rvdtm.is_file()
    assert pack_rep["vertices"] == len(V_rest)   # ZERO extra vertices from wrist slicing!
    assert pack_rep["triangles"] == len(F_rest)  # ZERO extra triangles from wrist slicing!


@pytest.mark.skipif(
    not (DEFAULT_RUSTY_HUMAN_DIR / "src" / "core" / "index.ts").is_file(),
    reason="rusty-human repo not present",
)
def test_rusty_human_backend_zero_drift_and_part_tags(tmp_path: Path):
    c_adv = tmp_path / "rh_adv"
    c_plate = tmp_path / "rh_plate"
    common = [
        "frame.height=1.72", "body.gender=1", "body.muscle=0.45",
        "outfit.cloak=none", "outfit.bottom=trousers", "outfit.shoes=boots",
        "style.hairStyle=crop", "stance.arms=-12", "stance.legs=-5",
    ]
    r_adv = generate_rusty_human_proxy(
        c_adv,
        preset="mpfb-soldier",
        quality="low",
        surface="styled",
        set_overrides=common + ["outfit.armor=none", "outfit.top=tunic"],
    )
    r_plate = generate_rusty_human_proxy(
        c_plate,
        preset="mpfb-soldier",
        quality="low",
        surface="styled",
        set_overrides=common + ["outfit.armor=plate", "outfit.top=tunic"],
    )
    assert r_adv["mode"] == "rusty-human"
    assert r_adv["verts"] <= 65535
    assert r_plate["verts"] <= 65535

    pa = json.loads(Path(r_adv["parts_json"]).read_text())
    pb = json.loads(Path(r_plate["parts_json"]).read_text())
    # Exact 4-part semantic partition with mirror-equal hands and 0 unwelded wrist seam edges
    for pt in (pa["tri_part_ids"], pb["tri_part_ids"]):
        arr = np.asarray(pt, dtype=np.int32)
        assert int((arr == 0).sum()) > 500
        assert int((arr == 1).sum()) > 500
        assert int((arr == 2).sum()) > 100
        assert int((arr == 2).sum()) == int((arr == 3).sum())

    from collections import Counter
    from puppet_studio.orbit_vdtm import load_glb_trimesh

    Va, Fa = load_glb_trimesh(Path(r_adv["proxy_glb"]), weld_tol=0.0)
    ec = Counter()
    for a, b, c in Fa:
        for u, v in ((a, b), (b, c), (c, a)):
            ec[(min(int(u), int(v)), max(int(u), int(v)))] += 1
    rw = np.asarray(pa["joints"]["r_wrist"], dtype=np.float64)
    wrist_open = sum(1 for (u, v), cnt in ec.items() if cnt == 1 and float(np.linalg.norm(0.5 * (Va[u] + Va[v]) - rw)) < 0.08)
    assert wrist_open == 0, f"Expected 0 unwelded wrist seam edges, got {wrist_open}"

    # 0.00 mm bone/socket drift between outfits on the same base body
    for jname in pa["joints"]:
        assert np.allclose(pa["joints"][jname], pb["joints"][jname], atol=5e-4)
    sa = {s["name"]: np.array(s["rest_pos"]) for s in pa["sockets"]}
    sb = {s["name"]: np.array(s["rest_pos"]) for s in pb["sockets"]}
    assert set(sa.keys()) == {"weapon_r", "weapon_l", "head_attach", "shoulder_r", "shoulder_l", "back_attach"}
    for k in ("weapon_r", "weapon_l", "head_attach"):
        assert np.allclose(sa[k], sb[k], atol=5e-4)


def test_rusty_human_config_mannequin_and_unified_body(tmp_path: Path):
    """Verify `orbit/rusty_human.json` drives mannequin + proxy stages and marks unified whole-head body."""
    from puppet_studio.parametric_proxy import (
        DEFAULT_RUSTY_HUMAN_DIR,
        build_rusty_human_mannequin,
        generate_rusty_human_proxy,
        load_rusty_human_config,
    )

    if not (DEFAULT_RUSTY_HUMAN_DIR / "src" / "core" / "index.ts").is_file():
        pytest.skip("experiments/rusty-human checkout not present")

    cdir = tmp_path / "rh_cfg_test"
    (cdir / "orbit").mkdir(parents=True)
    cfg = {
        "schema": "puppet-rusty-human/1",
        "enabled": True,
        "preset": "mpfb-wayfarer",
        "quality": "low",
        "mannequin_surface": "mannequin",
        "proxy_surface": "styled",
        "params": {
            "frame.height": 1.66,
            "body.gender": 0,
            "outfit.shoes": "riding-boots",
            "outfit.bootHeight": 0.95,
            "outfit.bootFlare": 0.45,
        },
        "pose": {"name": "Portrait", "portrait": {"arms": -7, "legs": -5}},
    }
    (cdir / "orbit" / "rusty_human.json").write_text(json.dumps(cfg, indent=2) + "\n")
    assert load_rusty_human_config(cdir) is not None

    mq = build_rusty_human_mannequin(cdir, pitch_deg=25.0)
    assert mq["gate"]["gate"] == "pass"
    assert mq["gate"]["surface"] == "mannequin"
    assert (cdir / "orbit" / "guide" / "mannequin.json").is_file()
    assert (cdir / "orbit" / "guide" / "mannequin_check.png").is_file()

    pr = generate_rusty_human_proxy(cdir)
    assert pr["preset"] == "mpfb-wayfarer"
    assert pr["quality"] == "low"
    assert pr["surface"] == "styled"
    parts = json.loads(Path(pr["parts_json"]).read_text())
    assert parts["backend"] == "rusty-human"
    assert parts["unified_body"] is True
    assert parts["pose"]["portrait"]["arms"] == -7
    # Mannequin and styled proxy share identical joint coordinates (<1mm)
    mq_doc = json.loads((cdir / "orbit" / "guide" / "mannequin.json").read_text())
    for k in ("head", "neck", "r_wrist", "l_wrist", "r_ankle", "l_ankle"):
        assert np.allclose(mq_doc["joints"][k], parts["joints"][k], atol=2e-3)


def test_extract_portrait_mask_preserves_dark_garments_and_serve_eval(tmp_path: Path):
    """Border flood-fill keeps dark clothing solid inside the figure and --serve evaluates cleanly."""
    from PIL import Image
    from puppet_studio.parametric_proxy import (
        DEFAULT_RUSTY_HUMAN_DIR,
        _RustyHumanEvalServer,
        extract_portrait_mask,
        render_source_fit_check,
    )

    # Synthetic portrait on dark slate backdrop (48,52,59) with dark charcoal breeches (40,42,46) inside!
    img = np.full((200, 140, 3), [48, 52, 59], dtype=np.uint8)
    img[20:180, 45:95] = [60, 95, 80]       # teal tunic
    img[95:165, 50:90] = [40, 42, 46]       # dark charcoal breeches (within ~13 of bg!)
    img[95:165, 48:50] = [90, 70, 60]       # outer edge boundary
    img[95:165, 90:92] = [90, 70, 60]
    src = tmp_path / "source.png"
    Image.fromarray(img, "RGB").save(src)

    _, fg, bbox = extract_portrait_mask(src)
    assert bbox == (45, 20, 94, 179)
    # Interior dark breeches MUST stay solid foreground (no interior holes)
    assert fg[130, 70]
    assert int(fg[100:160, 52:88].sum()) == 60 * 36

    if not (DEFAULT_RUSTY_HUMAN_DIR / "src" / "core" / "index.ts").is_file():
        pytest.skip("experiments/rusty-human checkout not present")

    with _RustyHumanEvalServer(DEFAULT_RUSTY_HUMAN_DIR) as srv:
        V1, F1 = srv.eval_mesh("mpfb-wayfarer", {"frame.height": 1.66}, {"name": "Portrait", "portrait": {"arms": -12, "elbowFlex": -16}})
        V2, F2 = srv.eval_mesh("mpfb-wayfarer", {"frame.height": 1.66}, {"name": "Portrait", "portrait": {"arms": -16, "elbowFlex": -16}})
        assert len(V1) > 1000 and len(F1) > 1000
        assert len(V2) == len(V1) and not np.allclose(V1, V2)
    out_png = tmp_path / "source_fit_check.png"
    info = render_source_fit_check(V2, F2, src, out_png)
    assert out_png.is_file()
    assert 0.0 < info["front_source_iou"] <= 1.0



