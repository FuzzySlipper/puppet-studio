"""Rig stage & pre-bake visual verification gate (`rig.py`).

Runs `rig_blender.py` (robust arm tracer + VDTM Laplacian heat-diffusion skinning) and
renders an automatic 3-panel pre-bake verification image (`rig/rig_check.png`):
  - Full-body rig + smooth bone-weight coloring
  - Zoomed Right Hand (ForeArm -> Hand wrist blend + joint dot)
  - Zoomed Left Hand (ForeArm -> Hand wrist blend + joint dot)
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .pipeline import load_pipeline, mark_stage_done, mark_stage_failed, mark_stage_running

SCRIPT_DIR = Path(__file__).resolve().parent
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_rigged_glb(path: Path):
    """Load positions, normals, triangles, skin joints/weights, and rest joint transforms from a GLB."""
    raw = path.read_bytes()
    jl = struct.unpack("<I", raw[12:16])[0]
    g = json.loads(raw[20 : 20 + jl])
    blob = raw[20 + jl + 8 :]

    def acc(i):
        ac = g["accessors"][i]
        bv = g["bufferViews"][ac["bufferView"]]
        n, dt = NC[ac["type"]], np.dtype(CT[ac["componentType"]])
        off = bv.get("byteOffset", 0) + ac.get("byteOffset", 0)
        stride = bv.get("byteStride") or n * dt.itemsize
        if stride == n * dt.itemsize:
            arr = np.frombuffer(blob, dt, ac["count"] * n, off).reshape(ac["count"], n)
        else:
            arr = np.stack([np.frombuffer(blob, dt, n, off + k * stride) for k in range(ac["count"])])
        return arr.astype(np.float32) / np.iinfo(dt).max if ac.get("normalized") else arr

    pr = g["meshes"][0]["primitives"][0]
    at = pr["attributes"]
    pos = acc(at["POSITION"]).astype(np.float64)
    nrm = acc(at["NORMAL"]).astype(np.float64)
    jnt = acc(at["JOINTS_0"]).astype(np.int32)
    wgt = acc(at["WEIGHTS_0"]).astype(np.float64)
    tri = acc(pr["indices"]).astype(np.int32).reshape(-1, 3)

    skin = g["skins"][0]
    joint_nodes = skin["joints"]
    ibm = acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    bind_world = np.linalg.inv(ibm)
    joint_pos = bind_world[:, :3, 3]
    joint_names = [g["nodes"][ni].get("name", f"b{i}") for i, ni in enumerate(joint_nodes)]
    node_to_j = {ni: i for i, ni in enumerate(joint_nodes)}
    parents = {}
    for ni, nd in enumerate(g["nodes"]):
        for ch in nd.get("children", []):
            if ni in node_to_j and ch in node_to_j:
                parents[node_to_j[ch]] = node_to_j[ni]
    return pos, nrm, tri, jnt, wgt, joint_names, joint_pos, parents


def _bone_palette(names: list[str]) -> np.ndarray:
    pal = np.zeros((len(names), 3), dtype=np.float64)
    for i, n in enumerate(names):
        if "Hand" in n:
            pal[i] = [0.98, 0.25, 0.15]
        elif "ForeArm" in n:
            pal[i] = [0.15, 0.55, 0.98]
        elif "Arm" in n:
            pal[i] = [0.20, 0.85, 0.70]
        elif "Shoulder" in n:
            pal[i] = [0.45, 0.82, 0.45]
        elif "Head" in n or "head" in n:
            pal[i] = [0.95, 0.78, 0.22]
        elif "neck" in n:
            pal[i] = [0.85, 0.55, 0.30]
        elif "Spine" in n or "Hips" in n:
            pal[i] = [0.68, 0.62, 0.78]
        elif "UpLeg" in n:
            pal[i] = [0.55, 0.72, 0.55]
        elif "Leg" in n:
            pal[i] = [0.40, 0.65, 0.85]
        else:
            pal[i] = [0.88, 0.45, 0.72]
    return pal


def _render_ortho(pos, nrm, jnt, wgt, jnames, jpos, parents, center, half_w, size, title, highlight=None) -> Image.Image:
    pal = _bone_palette(jnames)
    vcol = np.einsum("vk,vkc->vc", wgt, pal[jnt])
    shade = np.clip(0.45 + 0.55 * np.maximum(0.0, nrm[:, 2]), 0.25, 1.0)
    rgb = np.clip(vcol * shade[:, None] * 255.0, 0, 255).astype(np.uint8)

    sx = ((pos[:, 0] - center[0]) / (2.0 * half_w) + 0.5) * size
    sy = (0.5 - (pos[:, 1] - center[1]) / (2.0 * half_w)) * size
    sz = pos[:, 2]
    inside = (sx >= 0) & (sx < size) & (sy >= 0) & (sy < size)
    ix, iy, iz, ic = sx[inside].astype(np.int32), sy[inside].astype(np.int32), sz[inside], rgb[inside]
    order = np.argsort(iz)

    img = np.full((size, size, 3), 20, dtype=np.uint8)
    rad = 1 if half_w < 0.3 else 0
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            img[np.clip(iy[order] + dy, 0, size - 1), np.clip(ix[order] + dx, 0, size - 1)] = ic[order]

    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)

    def proj_j(p):
        return (
            float(((p[0] - center[0]) / (2.0 * half_w) + 0.5) * size),
            float((0.5 - (p[1] - center[1]) / (2.0 * half_w)) * size),
        )

    j2d = [proj_j(p) for p in jpos]
    for ch, pa in parents.items():
        if "headfront" in jnames[ch]:
            continue
        is_hi = highlight and (jnames[ch] in highlight or jnames[pa] in highlight)
        dr.line([j2d[pa], j2d[ch]], fill=(255, 255, 80) if is_hi else (230, 245, 255), width=3 if is_hi else 2)
    for i, (x, y) in enumerate(j2d):
        if "headfront" in jnames[i]:
            continue
        if 0 <= x < size and 0 <= y < size:
            is_hi = highlight and jnames[i] in highlight
            r = 5 if is_hi else 3
            fill = (255, 60, 60) if "Hand" in jnames[i] else (255, 255, 255)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=(0, 0, 0), width=1)
            if is_hi:
                dr.text((x + 8, y - 6), jnames[i], fill=(255, 255, 160))

    dr.rectangle([0, 0, size, 26], fill=(10, 12, 16))
    dr.text((8, 7), title, fill=(240, 245, 255))
    return im


def render_rig_gate_png(glb_path: Path, out_png: Path, label: str = "Pre-Bake Rig Check", size: int = 512) -> dict[str, Any]:
    """Render 3-panel rig & smooth weight verification gate image and return audit diagnostics."""
    pos, nrm, _, jnt, wgt, jnames, jpos, parents = load_rigged_glb(glb_path)
    mid_y = 0.5 * (pos[:, 1].min() + pos[:, 1].max())

    full = _render_ortho(
        pos, nrm, jnt, wgt, jnames, jpos, parents,
        center=np.array([0.0, mid_y, 0.0]), half_w=1.0, size=size,
        title=f"{label} — Full Rig (Head=gold, ForeArm=blue, Hand=red)",
    )
    r_idx = jnames.index("RightHand") if "RightHand" in jnames else 0
    l_idx = jnames.index("LeftHand") if "LeftHand" in jnames else 0
    r_side_x = -1 if jpos[r_idx, 0] < 0 else 1
    r_pts = pos[(r_side_x * pos[:, 0] > 0.30) & (pos[:, 1] > 0.72) & (pos[:, 1] < 1.00)]
    l_pts = pos[(-r_side_x * pos[:, 0] > 0.30) & (pos[:, 1] > 0.72) & (pos[:, 1] < 1.00)]
    r_ctr = r_pts.mean(0) if len(r_pts) else jpos[r_idx]
    l_ctr = l_pts.mean(0) if len(l_pts) else jpos[l_idx]

    r_zoom = _render_ortho(
        pos, nrm, jnt, wgt, jnames, jpos, parents,
        center=r_ctr, half_w=0.19, size=size,
        title="Right Hand (ForeArm=blue -> Hand=red)",
        highlight={"RightForeArm", "RightHand"},
    )
    l_zoom = _render_ortho(
        pos, nrm, jnt, wgt, jnames, jpos, parents,
        center=l_ctr, half_w=0.19, size=size,
        title="Left Hand (ForeArm=blue -> Hand=red)",
        highlight={"LeftForeArm", "LeftHand"},
    )
    sheet = Image.new("RGB", (size * 3, size))
    sheet.paste(full, (0, 0))
    sheet.paste(r_zoom, (size, 0))
    sheet.paste(l_zoom, (size * 2, 0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)

    # Quantitative weight health checks
    w_sum = wgt.sum(axis=1)
    unweighted = int((w_sum < 0.01).sum())
    return {
        "vertices": int(len(pos)),
        "joints": int(len(jnames)),
        "unweighted_vertices": unweighted,
        "gate_png": str(out_png),
    }


def run_rig_stage(char_dir: Path, *, remesh_output: bool = False) -> dict[str, Any]:
    """Execute the `rig` stage on a splat character workspace and record metrics/artifacts."""
    char_dir = Path(char_dir).resolve()
    doc = load_pipeline(char_dir)
    src_mesh = doc["inputs"].get("source_mesh")
    tmpl = doc["inputs"].get("template_joints")
    if not src_mesh or not Path(src_mesh).exists():
        raise FileNotFoundError(f"Source mesh missing: {src_mesh}")
    if not tmpl or not Path(tmpl).exists():
        raise FileNotFoundError(f"Template joints JSON missing: {tmpl}")
    blender = shutil.which("blender")
    if not blender:
        raise RuntimeError("`blender` executable not found on PATH")

    recipe = doc["recipe"]
    rig_dir = char_dir / "rig"
    rig_dir.mkdir(parents=True, exist_ok=True)
    out_glb = rig_dir / "scaffold.glb"
    fit_json = rig_dir / "fit.json"
    gate_png = rig_dir / "rig_check.png"

    mark_stage_running(char_dir, "rig", host="local")
    t0 = time.monotonic()
    try:
        cmd = [
            blender, "-b", "-P", str(SCRIPT_DIR / "rig_blender.py"), "--",
            str(src_mesh), str(tmpl), str(out_glb),
            "--height", str(recipe.get("height_m", 1.78)),
            "--voxel", str(recipe.get("voxel_size", 0.008)),
            "--smooth", str(recipe.get("skin_smooth", 0.85)),
            "--report", str(fit_json),
        ]
        if remesh_output:
            cmd.append("--remesh-output")
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        (rig_dir / "rig.log").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")

        fit = json.loads(fit_json.read_text(encoding="utf-8"))
        gate = render_rig_gate_png(out_glb, gate_png, label=doc.get("id", char_dir.name))
        warnings: list[str] = []
        if gate["unweighted_vertices"] > 0:
            warnings.append(f"{gate['unweighted_vertices']} unweighted vertices")
        for side in ("Left", "Right"):
            arm_info = fit.get(f"{side}_arm", {})
            if arm_info.get("extended") or arm_info.get("template"):
                warnings.append(f"{side} arm trace fell back ({arm_info})")

        metrics = {
            "vertices": fit.get("vertices"),
            "triangles": fit.get("triangles"),
            "unweighted_after_heat": fit.get("unweighted_after_heat", 0),
            "left_arm_scale": fit.get("Left_arm", {}).get("scale_vs_template"),
            "right_arm_scale": fit.get("Right_arm", {}).get("scale_vs_template"),
            "laplacian_skin": fit.get("laplacian_skin", {}),
            "warnings": warnings,
            "gate_passed": len(warnings) == 0,
        }
        artifacts = {
            "scaffold_glb": "rig/scaffold.glb",
            "fit_json": "rig/fit.json",
            "rig_check_png": "rig/rig_check.png",
        }
        elapsed = time.monotonic() - t0
        mark_stage_done(char_dir, "rig", host="local", seconds=elapsed, metrics=metrics, artifacts=artifacts)
        return {"status": "ok", "seconds": round(elapsed, 2), "metrics": metrics, "artifacts": artifacts}
    except Exception as exc:
        mark_stage_failed(char_dir, "rig", str(exc), host="local")
        raise
