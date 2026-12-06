"""Bone-local View-Dependent Texture Mapping (VDTM) on fast 20s rigged proxies (`orbit_vdtm.py`).

Implements Rung 4 of the orbit-puppet convergence ladder (#11306):
  1. Fast local 3D proxy mesh (`~15–20 s` on RTX 5090 via ComfyUI `Hunyuan3D-2mv` from the
     orbit's front + back cutouts, skipping Gaussian splat training & distillation entirely).
  2. Automatic multi-view orthographic silhouette alignment against the calibrated H3 orbit
     cutouts (exact triangle rasterization, optimizing yaw, pitch, scale & translation).
  3. Topological Laplacian heat-diffusion skinning onto a smooth 12-bone articulated skeleton
     (including a 3-segment bending spine `pelvis -> spine1 -> spine2 -> head` + limbs) so
     extreme hunched/crouched combat poses deform seamlessly with zero rigid-part bunching.
  4. Vectorized pure-NumPy Bone-Local VDTM rasterizer: evaluates each fragment's viewing
     direction in its bone-local rest frame (`R_local.T @ v_to_cam`), selects the top 1–2
     unoccluded unbaked H3 orbit paintings matching that angle, and samples crisp original
     2D brushwork directly at rest-pose projections (any clip, any camera pitch, any resolution).
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from typing import Any
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import spsolve

from . import comfy
from .orbit import FACING_NAMES, FACING_YAWS, ORBIT_DIR
from .orbit_bake import load_weapon_sprite
from .orbit_guide import make_ortho_camera, project_point
from .pipeline import _run_core

VDTM_DIR = "vdtm"
RVDTM_MAGIC = b"RVDTM\x00\x01\x00"

# 14 smooth articulated bones (3-segment spine + rigid head + 8 limbs + 2 independent planted ankles)
VDTM_BONES = (
    "pelvis",
    "spine1",
    "spine2",
    "head",
    "upperarm_r",
    "forearm_r",
    "upperarm_l",
    "forearm_l",
    "thigh_r",
    "shin_r",
    "foot_r",
    "thigh_l",
    "shin_l",
    "foot_l",
)

_GLTF_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_GLTF_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _slerp_rot(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Smooth geodesic interpolation between two 3x3 rotation matrices via Rodrigues axis-angle."""
    dR = R0.T @ R1
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(dR)) - 1.0)))
    theta = math.acos(tr)
    if theta < 1e-5:
        return R0.copy()
    axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64)
    axis = _norm(axis)
    ang = theta * alpha
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]], dtype=np.float64)
    R_step = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
    return R0 @ R_step


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to unit quaternion `(w, x, y, z)` (Shepperd's method)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s], dtype=np.float64)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s], dtype=np.float64)
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s], dtype=np.float64)
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q /= n
    if q[0] < 0.0:
        q = -q
    return q


def _quats_to_mats(q: np.ndarray) -> np.ndarray:
    """Vectorized unit quaternions `(N,4)` `(w,x,y,z)` -> proper orthogonal rotation matrices `(N,3,3)`."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[:, 0, 1] = 2.0 * (xy - wz)
    R[:, 0, 2] = 2.0 * (xz + wy)
    R[:, 1, 0] = 2.0 * (xy + wz)
    R[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[:, 1, 2] = 2.0 * (yz - wx)
    R[:, 2, 0] = 2.0 * (xz - wy)
    R[:, 2, 1] = 2.0 * (yz + wx)
    R[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


# --- Step 1: Fast Local Proxy Generation via ComfyUI Hunyuan3D-2mv ---------------------------

def prepare_multiview_conditioning(
    view_sources: dict[str, Path],
    out_dir: Path,
    *,
    pitch_deg: float = 25.0,
    pitch_correct: bool = True,
    out_size: int = 518,
    pad_factor: float = 1.10,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Prepare uniformly scaled, pitch-corrected `out_size x out_size` white-bg conditioning images
    for Hunyuan3D-2mv directly from calibrated RGBA orbit cutouts (#11336).

    - Applies vertical `1 / cos(pitch_deg)` un-foreshortening around image center so pitched
      orthographic cutouts match Hunyuan3D-2mv's level-camera prior (removing the ~10% width squeeze).
    - Computes ONE shared vertical baseline and ONE shared scale factor centered on the orbit
      rotation axis across all views (removing per-view rescaling/offset mismatch).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    scale_y = 1.0
    if pitch_correct and abs(pitch_deg) > 1.0:
        scale_y = 1.0 / max(math.cos(math.radians(abs(pitch_deg))), 0.5)

    stretched: dict[str, Image.Image] = {}
    bboxes: dict[str, tuple[int, int, int, int]] = {}
    img_w = 0
    img_h = 0
    for vname, src in view_sources.items():
        im = Image.open(src).convert("RGBA")
        w, h = im.size
        if scale_y > 1.001:
            new_h = max(h, int(round(h * scale_y)))
            im = im.resize((w, new_h), Image.LANCZOS)
        stretched[vname] = im
        img_w = max(img_w, im.width)
        img_h = max(img_h, im.height)
        alpha = np.asarray(im)[..., 3] > 128
        if np.any(alpha):
            ys, xs = np.nonzero(alpha)
            bboxes[vname] = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    if not bboxes:
        # Degenerate empty cutouts fallback
        out_paths: dict[str, Path] = {}
        for vname, im in stretched.items():
            dst = out_dir / f"mv_{vname}.png"
            bg = Image.new("RGBA", (out_size, out_size), (255, 255, 255, 255))
            bg.alpha_composite(im.resize((out_size, out_size), Image.LANCZOS))
            bg.convert("RGB").save(dst)
            out_paths[vname] = dst
        return out_paths, {"scale_y": round(scale_y, 5), "shared_side_px": out_size, "out_size": out_size}

    cx = 0.5 * img_w
    y0_shared = min(b[1] for b in bboxes.values())
    y1_shared = max(b[3] for b in bboxes.values())
    cy = 0.5 * (y0_shared + y1_shared)
    shared_h = max(1.0, float(y1_shared - y0_shared))
    max_half_x = max(max(b[2] - cx, cx - b[0]) for b in bboxes.values())
    side = max(shared_h, 2.0 * max_half_x) * max(1.0, float(pad_factor))
    side_i = max(16, int(math.ceil(side)))

    crop_x0 = int(round(cx - 0.5 * side_i))
    crop_y0 = int(round(cy - 0.5 * side_i))

    out_paths = {}
    for vname, im in stretched.items():
        canvas = Image.new("RGBA", (side_i, side_i), (255, 255, 255, 0))
        # Paste stretched image at (-crop_x0, -crop_y0) so out-of-bounds margins stay cleanly transparent
        canvas.paste(im, (-crop_x0, -crop_y0))
        resized = canvas.resize((out_size, out_size), Image.LANCZOS)
        bg = Image.new("RGBA", (out_size, out_size), (255, 255, 255, 255))
        bg.alpha_composite(resized)
        dst = out_dir / f"mv_{vname}.png"
        bg.convert("RGB").save(dst)
        out_paths[vname] = dst

    info = {
        "pitch_deg": round(float(pitch_deg), 3),
        "pitch_correct": bool(pitch_correct),
        "scale_y": round(scale_y, 5),
        "shared_side_px": side_i,
        "shared_y_span": [int(y0_shared), int(y1_shared)],
        "out_size": int(out_size),
        "pad_factor": round(float(pad_factor), 3),
    }
    return out_paths, info


_REMESH_SCRIPT = """\
import sys, bpy
inp, outp, tgt, vdiv, thick = sys.argv[-5], sys.argv[-4], int(sys.argv[-3]), float(sys.argv[-2]), float(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=inp)
for o in bpy.context.scene.objects:
  if o.type == 'MESH':
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    zs = [v.co.z for v in o.data.vertices]
    h = max(1e-3, max(zs) - min(zs)) if zs else 1.0
    voxel = h / vdiv
    if thick > 0.0:
      so = o.modifiers.new('Thicken', 'SOLIDIFY')
      so.thickness = voxel * thick
      so.offset = 0.0
      bpy.ops.object.modifier_apply(modifier=so.name)
    rm = o.modifiers.new('Remesh', 'REMESH')
    rm.mode = 'VOXEL'
    rm.voxel_size = voxel
    rm.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=rm.name)
    sm = o.modifiers.new('Smooth', 'SMOOTH')
    sm.factor = 0.35
    sm.iterations = 2
    bpy.ops.object.modifier_apply(modifier=sm.name)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.mesh.remove_doubles(threshold=1e-4)
    bpy.ops.object.mode_set(mode='OBJECT')
    tris = len(o.data.polygons)
    if tris > tgt:
      m = o.modifiers.new('Dec', 'DECIMATE')
      m.ratio = max(0.05, tgt / float(tris))
      bpy.ops.object.modifier_apply(modifier=m.name)
bpy.ops.export_scene.gltf(filepath=outp, export_format='GLB', export_yup=True, export_materials='NONE')
"""


def remesh_proxy_mesh(
    raw_glb: Path,
    proxy_glb: Path,
    *,
    target_tris: int = 20000,
    voxel_div: float = 160.0,
    thicken: float = 1.0,
) -> dict[str, Any]:
    """Voxel-remesh a raw reconstruction in Blender into the sliver-free proxy and decimate it.

    The voxel is `height / voxel_div` (`h / 160` is about 1.1 cm on a biped), fine enough not to fuse
    near-touching hands, pouches, arms and capes (#11336). A voxel remesh cannot hold a sheet thinner
    than its voxel: a cloak or robe hem that Hunyuan3D returns as a near-zero-thickness shell comes
    out as lace, full of small holes. So the raw surface is first thickened by `thicken` voxels in
    all (half to each side), which makes every sheet at least one voxel thick; 0 turns that off.
    Without Blender, or with `target_tris` 0, the raw mesh is copied as it is."""
    use_voxel_div = max(48.0, float(voxel_div))
    use_thicken = max(0.0, float(thicken))
    if shutil.which("blender") and target_tris > 0:
        tmp_py = proxy_glb.parent / "_remesh.py"
        tmp_py.write_text(_REMESH_SCRIPT)
        try:
            subprocess.run(
                ["blender", "--background", "--python", str(tmp_py), "--", str(raw_glb), str(proxy_glb),
                 str(target_tris), f"{use_voxel_div:.3f}", f"{use_thicken:.3f}"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            tmp_py.unlink(missing_ok=True)
        return {"voxel_div": use_voxel_div, "thicken": use_thicken}
    shutil.copy2(raw_glb, proxy_glb)
    return {"voxel_div": None, "thicken": 0.0}


def _remesh_only(char_dir: Path, *, target_tris: int, voxel_div: float, thicken: float) -> dict[str, Any]:
    """Remesh the kept raw reconstruction again and update `proxy.json`, with no GPU step."""
    vdir = char_dir / ORBIT_DIR / VDTM_DIR
    raw_glb = vdir / "proxy_raw.glb"
    if not raw_glb.is_file():
        raise FileNotFoundError(f"{raw_glb} is missing: run the proxy step without --remesh-only first")
    proxy_glb = vdir / "proxy.glb"
    remesh = remesh_proxy_mesh(raw_glb, proxy_glb, target_tris=target_tris, voxel_div=voxel_div, thicken=thicken)
    (vdir / "aligned_mesh.npz").unlink(missing_ok=True)
    (vdir / "aligned_mesh.json").unlink(missing_ok=True)
    pj = vdir / "proxy.json"
    rec = json.loads(pj.read_text()) if pj.is_file() else {"status": "ok", "raw_glb": str(raw_glb)}
    rec.update({"proxy_glb": str(proxy_glb), **remesh})
    pj.write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def generate_proxy_mesh(
    char_dir: Path,
    host: str,
    *,
    bank_dir: Path | None = None,
    seed: int = 42,
    steps: int = 20,
    resolution: int = 304,
    target_tris: int = 20000,
    voxel_div: float | None = None,
    thicken: float = 1.0,
    pitch_correct: bool = True,
    four_view: bool = True,
    timeout_s: float = 300.0,
    remesh_only: bool = False,
) -> dict[str, Any]:
    """Generate a fast ~16–22 s 3D proxy mesh via ComfyUI `Hunyuan3D-2mv` from uniformly cropped,
    pitch-corrected 4-cardinal orbit cutouts and voxel-remesh in Blender for clean sliver-free triangles.

    `remesh_only` skips the GPU step and remeshes the kept `proxy_raw.glb` again (no `host` needed),
    for trying another `voxel_div` or `thicken` on the same reconstruction. When `voxel_div` is omitted,
    defaults to `320` for mannequins with five-fingered `relaxed` hands (preventing mitten fusion) and
    `160` otherwise."""
    if voxel_div is None:
        m_path = char_dir / ORBIT_DIR / "guide" / "mannequin.json"
        m_hands = json.loads(m_path.read_text()).get("hands", "") if m_path.is_file() else ""
        voxel_div = 320.0 if m_hands == "relaxed" else 160.0
    if remesh_only:
        return _remesh_only(char_dir, target_tris=target_tris, voxel_div=voxel_div, thicken=thicken)
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    manifest = json.loads((b_dir / "manifest.json").read_text())
    ff = manifest["facing_frames"]
    pitch_deg = float(manifest.get("pitch_deg", 25.0))
    f_front = int(ff["s"])
    f_back = int(ff["n"])
    # In our orbit cameras: `e` (-270/+90 deg) sees the character's left side; `w` (-90 deg) sees right side.
    f_left = int(ff["e"]) if "e" in ff else None
    f_right = int(ff["w"]) if "w" in ff else None

    vdir = char_dir / ORBIT_DIR / VDTM_DIR
    vdir.mkdir(parents=True, exist_ok=True)

    view_sources: dict[str, Path] = {
        "front": b_dir / "cutouts" / f"f{f_front:02d}.png",
        "back": b_dir / "cutouts" / f"f{f_back:02d}.png",
    }
    if four_view and f_left is not None and f_right is not None:
        view_sources["left"] = b_dir / "cutouts" / f"f{f_left:02d}.png"
        view_sources["right"] = b_dir / "cutouts" / f"f{f_right:02d}.png"

    view_files, cond_info = prepare_multiview_conditioning(
        view_sources,
        vdir,
        pitch_deg=pitch_deg,
        pitch_correct=pitch_correct,
        out_size=518,
        pad_factor=1.10,
    )

    g: dict[str, Any] = {
        "1": {"class_type": "ImageOnlyCheckpointLoader", "inputs": {"ckpt_name": "hunyuan3d-dit-v2-mv_fp16.safetensors"}},
        "30": {"class_type": "Hunyuan3Dv2ConditioningMultiView", "inputs": {}},
        "31": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 1.0}},
        "32": {"class_type": "EmptyLatentHunyuan3Dv2", "inputs": {"resolution": 3072, "batch_size": 1}},
        "33": {"class_type": "KSampler", "inputs": {
            "model": ["31", 0], "seed": seed, "steps": steps, "cfg": 7.5,
            "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
            "positive": ["30", 0], "negative": ["30", 1], "latent_image": ["32", 0],
        }},
        "34": {"class_type": "VAEDecodeHunyuan3D", "inputs": {"samples": ["33", 0], "vae": ["1", 2], "num_chunks": 8000, "octree_resolution": resolution}},
        "35": {"class_type": "VoxelToMesh", "inputs": {"voxel": ["34", 0], "algorithm": "surface net", "threshold": 0.6}},
        "36": {"class_type": "SaveGLB", "inputs": {"mesh": ["35", 0], "filename_prefix": f"puppet-vdtm/{char_dir.name}/proxy"}},
    }
    for i, (vname, vpath) in enumerate(view_files.items()):
        up = comfy.upload(host, vpath)
        g[str(10 + i)] = {"class_type": "LoadImage", "inputs": {"image": up}}
        g[str(20 + i)] = {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["1", 1], "image": [str(10 + i), 0], "crop": "none"}}
        g["30"]["inputs"][vname] = [str(20 + i), 0]
    t0 = time.monotonic()
    req = urllib.request.Request(
        f"http://{host}/prompt",
        data=json.dumps({"prompt": g, "client_id": "puppet-studio-vdtm"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    sub = json.loads(urllib.request.urlopen(req, timeout=60).read())
    pid = sub.get("prompt_id")
    if not pid or sub.get("node_errors"):
        raise RuntimeError(f"ComfyUI rejected Hunyuan3D-2mv graph: {json.dumps(sub)[:1200]}")

    while True:
        hist = json.loads(urllib.request.urlopen(f"http://{host}/history/{pid}", timeout=60).read())
        if pid in hist:
            h = hist[pid]
            break
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError(f"Hunyuan3D-2mv job {pid} timed out after {timeout_s:.0f}s")
        time.sleep(1.5)

    glb_item = None
    for out in h.get("outputs", {}).values():
        for vals in out.values():
            if isinstance(vals, list):
                for it in vals:
                    if isinstance(it, dict) and str(it.get("filename", "")).endswith(".glb"):
                        glb_item = it
    if not glb_item:
        raise RuntimeError(f"Hunyuan3D-2mv produced no GLB output: {h.get('outputs')}")
    q = urllib.parse.urlencode({
        "filename": glb_item["filename"],
        "subfolder": glb_item.get("subfolder", ""),
        "type": glb_item.get("type", "output"),
    })
    raw_glb = vdir / "proxy_raw.glb"
    raw_glb.write_bytes(urllib.request.urlopen(f"http://{host}/view?{q}", timeout=120).read())
    mesh_s = round(time.monotonic() - t0, 2)

    proxy_glb = vdir / "proxy.glb"
    remesh = remesh_proxy_mesh(raw_glb, proxy_glb, target_tris=target_tris, voxel_div=voxel_div, thicken=thicken)

    # Invalidate any stale alignment cache or parametric metadata when regenerating via Hunyuan3D
    (vdir / "aligned_mesh.npz").unlink(missing_ok=True)
    (vdir / "aligned_mesh.json").unlink(missing_ok=True)
    (vdir / "parametric_parts.json").unlink(missing_ok=True)

    rec = {
        "status": "ok",
        "proxy_glb": str(proxy_glb),
        "raw_glb": str(raw_glb),
        "mesh_seconds": mesh_s,
        "views": list(view_files.keys()),
        **remesh,
        "conditioning": cond_info,
        "host": host,
    }
    (vdir / "proxy.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


# --- Step 2: Pure-NumPy GLB Mesh Loader, Vertex Welding & Vectorized Rasterizer --------------

def load_glb_trimesh(path: Path, *, weld_tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Load and weld a `.glb` triangle mesh into `(verts_Nx3_f64, faces_Mx3_i32)` with zero external deps."""
    raw = path.read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError(f"{path} is not a binary .glb file")
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    pos = 20 + jlen
    blen = struct.unpack_from("<I", raw, pos)[0]
    blob = raw[pos + 8 : pos + 8 + blen]

    def read_acc(idx: int) -> np.ndarray:
        a = doc["accessors"][idx]
        bv = doc["bufferViews"][a["bufferView"]]
        dt = np.dtype(_GLTF_DTYPE[a["componentType"]])
        nc = _GLTF_NCOMP[a["type"]]
        off = int(bv.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
        arr = np.frombuffer(blob, dtype=dt, count=int(a["count"]) * nc, offset=off)
        return arr.reshape((-1, nc)) if nc > 1 else arr

    verts_list, faces_list = [], []
    v_off = 0
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            v = read_acc(prim["attributes"]["POSITION"]).astype(np.float64)
            if "indices" in prim:
                f = read_acc(prim["indices"]).astype(np.int32).reshape((-1, 3))
            else:
                f = np.arange(len(v), dtype=np.int32).reshape((-1, 3))
            verts_list.append(v)
            faces_list.append(f + v_off)
            v_off += len(v)
    V = np.vstack(verts_list)
    F = np.vstack(faces_list)

    if weld_tol > 0.0:
        q = np.round(V / weld_tol).astype(np.int64)
        _, uniq_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        V = V[uniq_idx]
        F = inv[F].astype(np.int32)
        # Drop degenerate triangles after welding
        good = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
        F = F[good]
    return V, F


def compute_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth unit vertex normals."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(V)
    np.add.at(vn, F[:, 0], fn)
    np.add.at(vn, F[:, 1], fn)
    np.add.at(vn, F[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(lens, 1e-8)


def project_verts_ortho(V: np.ndarray, cam: dict[str, Any], size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized orthographic projection of `V (N,3)` -> `(px, py_down, depth_toward_cam_m)`."""
    loc = np.asarray(cam["location"], dtype=np.float64)
    tgt = np.asarray(cam["target"], dtype=np.float64)
    right = np.asarray(cam["right"], dtype=np.float64)
    up = np.asarray(cam["up"], dtype=np.float64)
    v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
    ortho = float(cam["ortho_scale"])
    rel = V - loc[None, :]
    px = ((rel @ right) / ortho + 0.5) * size
    py = (0.5 - (rel @ up) / ortho) * size
    depth = (V - tgt[None, :]) @ v_to_cam
    return px, py, depth


def rasterize_gbuffer(
    V: np.ndarray,
    F: np.ndarray,
    cam: dict[str, Any],
    size: int,
    *,
    cull_backface: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized pure-NumPy orthographic triangle Z-buffer rasterizer.

    Returns:
      - `zbuf` `(size, size)` float32 (depth toward camera, `-1e9` for background)
      - `tri_id` `(size, size)` int32 (`-1` for background)
      - `bary` `(size, size, 3)` float32 barycentric weights `(w0, w1, w2)`
    """
    px, py, pz = project_verts_ortho(V, cam, size)
    x0, y0, z0 = px[F[:, 0]], py[F[:, 0]], pz[F[:, 0]]
    x1, y1, z1 = px[F[:, 1]], py[F[:, 1]], pz[F[:, 1]]
    x2, y2, z2 = px[F[:, 2]], py[F[:, 2]], pz[F[:, 2]]

    # Signed double area in Y-down screen space: CCW in 3D projects to negative in Y-down!
    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    if cull_backface:
        keep = area2 < -1e-4
    else:
        keep = np.abs(area2) > 1e-4

    # Clamp triangle bboxes to exact pixel centers (+0.5) in [0, size-1]
    bx0 = np.maximum(0, np.ceil(np.minimum(np.minimum(x0, x1), x2) - 0.5001).astype(np.int32))
    bx1 = np.minimum(size - 1, np.floor(np.maximum(np.maximum(x0, x1), x2) - 0.4999).astype(np.int32))
    by0 = np.maximum(0, np.ceil(np.minimum(np.minimum(y0, y1), y2) - 0.5001).astype(np.int32))
    by1 = np.minimum(size - 1, np.floor(np.maximum(np.maximum(y0, y1), y2) - 0.4999).astype(np.int32))
    keep &= (bx1 >= bx0) & (by1 >= by0)

    tri_indices = np.nonzero(keep)[0]
    zbuf = np.full((size, size), -1e9, dtype=np.float32)
    tri_id = np.full((size, size), -1, dtype=np.int32)
    bary = np.zeros((size, size, 3), dtype=np.float32)
    if len(tri_indices) == 0:
        return zbuf, tri_id, bary

    bx0_k, bx1_k = bx0[tri_indices], bx1[tri_indices]
    by0_k, by1_k = by0[tri_indices], by1[tri_indices]
    w_k = bx1_k - bx0_k + 1
    h_k = by1_k - by0_k + 1
    n_pix = w_k * h_k

    # Process in chunks to keep peak memory tiny even for huge meshes/resolutions
    chunk_limit = 600_000
    cum = np.cumsum(n_pix)
    start = 0
    n_tris = len(tri_indices)
    while start < n_tris:
        base_c = cum[start - 1] if start > 0 else 0
        end = int(np.searchsorted(cum, base_c + chunk_limit, side="right"))
        end = max(start + 1, min(n_tris, end))

        t_sub = tri_indices[start:end]
        counts = n_pix[start:end]
        total = int(counts.sum())
        if total == 0:
            start = end
            continue

        rep_t = np.repeat(t_sub, counts)
        # Local linear offset inside each triangle's bbox
        offsets = np.arange(total, dtype=np.int32) - np.repeat(np.cumsum(counts) - counts, counts)
        rep_w = np.repeat(w_k[start:end], counts)
        sx = np.repeat(bx0_k[start:end], counts) + (offsets % rep_w)
        sy = np.repeat(by0_k[start:end], counts) + (offsets // rep_w)

        # Evaluate barycentric coordinates at pixel centers (+0.5)
        fx = sx.astype(np.float64) + 0.5
        fy = sy.astype(np.float64) + 0.5
        tx0, ty0 = x0[rep_t], y0[rep_t]
        tx1, ty1 = x1[rep_t], y1[rep_t]
        tx2, ty2 = x2[rep_t], y2[rep_t]
        inv_a = 1.0 / area2[rep_t]

        w0 = ((tx1 - fx) * (ty2 - fy) - (ty1 - fy) * (tx2 - fx)) * inv_a
        w1 = ((tx2 - fx) * (ty0 - fy) - (ty2 - fy) * (tx0 - fx)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(inside):
            sx_i = sx[inside]
            sy_i = sy[inside]
            t_i = rep_t[inside]
            w0_i = w0[inside].astype(np.float32)
            w1_i = w1[inside].astype(np.float32)
            w2_i = w2[inside].astype(np.float32)
            z_i = (w0_i * z0[t_i] + w1_i * z1[t_i] + w2_i * z2[t_i]).astype(np.float32)

            # Sort ascending by z so painter's scatter keeps the nearest (highest z) fragment
            order = np.argsort(z_i, kind="mergesort")
            sx_o, sy_o, z_o = sx_i[order], sy_i[order], z_i[order]
            t_o = t_i[order]
            w0_o, w1_o, w2_o = w0_i[order], w1_i[order], w2_i[order]

            # Update only pixels where z_o beats current zbuf (for cross-chunk correctness)
            better = z_o > zbuf[sy_o, sx_o]
            if np.any(better):
                sx_b, sy_b = sx_o[better], sy_o[better]
                zbuf[sy_b, sx_b] = z_o[better]
                tri_id[sy_b, sx_b] = t_o[better]
                bary[sy_b, sx_b, 0] = w0_o[better]
                bary[sy_b, sx_b, 1] = w1_o[better]
                bary[sy_b, sx_b, 2] = w2_o[better]
        start = end

    return zbuf, tri_id, bary


# --- Step 3: Multi-View Silhouette Alignment & Topological Laplacian Skinning ----------------

def _rasterize_silhouette_mask(
    V: np.ndarray,
    F: np.ndarray,
    cam: dict[str, Any],
    size: int,
) -> np.ndarray:
    """Fast exact binary triangle silhouette mask over ALL faces (no Z-sort or barycentric output).

    Eliminates Swiss-cheese pinhole errors from face-stride subsampling on dense 60k-100k meshes.
    """
    mask = np.zeros((size, size), dtype=bool)
    if len(F) == 0:
        return mask
    px, py, _ = project_verts_ortho(V, cam, size)
    x0, y0 = px[F[:, 0]], py[F[:, 0]]
    x1, y1 = px[F[:, 1]], py[F[:, 1]]
    x2, y2 = px[F[:, 2]], py[F[:, 2]]
    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)

    bx0 = np.maximum(0, np.ceil(np.minimum(np.minimum(x0, x1), x2) - 0.5001).astype(np.int32))
    bx1 = np.minimum(size - 1, np.floor(np.maximum(np.maximum(x0, x1), x2) - 0.4999).astype(np.int32))
    by0 = np.maximum(0, np.ceil(np.minimum(np.minimum(y0, y1), y2) - 0.5001).astype(np.int32))
    by1 = np.minimum(size - 1, np.floor(np.maximum(np.maximum(y0, y1), y2) - 0.4999).astype(np.int32))
    keep = (np.abs(area2) > 1e-4) & (bx1 >= bx0) & (by1 >= by0)
    tri_indices = np.nonzero(keep)[0]
    if len(tri_indices) == 0:
        return mask

    bx0_k, bx1_k = bx0[tri_indices], bx1[tri_indices]
    by0_k, by1_k = by0[tri_indices], by1[tri_indices]
    w_k = bx1_k - bx0_k + 1
    h_k = by1_k - by0_k + 1
    n_pix = w_k * h_k

    chunk_limit = 600_000
    cum = np.cumsum(n_pix)
    start = 0
    n_tris = len(tri_indices)
    while start < n_tris:
        base_c = cum[start - 1] if start > 0 else 0
        end = int(np.searchsorted(cum, base_c + chunk_limit, side="right"))
        end = max(start + 1, min(n_tris, end))
        t_sub = tri_indices[start:end]
        counts = n_pix[start:end]
        total = int(counts.sum())
        if total == 0:
            start = end
            continue
        rep_t = np.repeat(t_sub, counts)
        offsets = np.arange(total, dtype=np.int32) - np.repeat(np.cumsum(counts) - counts, counts)
        rep_w = np.repeat(w_k[start:end], counts)
        sx = np.repeat(bx0_k[start:end], counts) + (offsets % rep_w)
        sy = np.repeat(by0_k[start:end], counts) + (offsets // rep_w)

        fx = sx.astype(np.float64) + 0.5
        fy = sy.astype(np.float64) + 0.5
        tx0, ty0 = x0[rep_t], y0[rep_t]
        tx1, ty1 = x1[rep_t], y1[rep_t]
        tx2, ty2 = x2[rep_t], y2[rep_t]
        inv_a = 1.0 / area2[rep_t]
        w0 = ((tx1 - fx) * (ty2 - fy) - (ty1 - fy) * (tx2 - fx)) * inv_a
        w1 = ((tx2 - fx) * (ty0 - fy) - (ty2 - fy) * (tx0 - fx)) * inv_a
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & ((1.0 - w0 - w1) >= -1e-4)
        if np.any(inside):
            mask[sy[inside], sx[inside]] = True
        start = end
    return mask


def align_proxy_to_orbit(
    V: np.ndarray,
    F: np.ndarray,
    bank_dir: Path,
    cam_by_f: dict[int, dict[str, Any]],
    facing_frames: dict[str, int],
    *,
    align_sz: int = 192,
    height_m: float = 1.72,
    yaw_starts: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align raw Hunyuan3D-2mv mesh to calibrated 8-view H3 orbit cutouts via exact filled-triangle silhouette IoU.

    `height_m` is the standing height the mesh is first scaled to, the rig's own for a body that
    is not a 1.72 m biped. Uses independent `(sx, sy, sz)` scaling around the vertical midpoint and
    upweights the upper 22% silhouette band so head/crown alignment is not sacrificed to torso area."""
    vmin, vmax = V.min(0), V.max(0)
    V0 = V.copy()
    V0[:, 0] -= 0.5 * (vmin[0] + vmax[0])
    V0[:, 2] -= 0.5 * (vmin[2] + vmax[2])
    V0[:, 1] -= vmin[1]
    V0 *= height_m / max(float(vmax[1] - vmin[1]), 1e-4)
    y_mid = 0.5 * height_m
    center = np.array([0.0, y_mid, 0.0], dtype=np.float64)

    test_fs = [int(facing_frames[fn]) for fn in FACING_NAMES if fn in facing_frames]
    masks = {}
    weights = {}
    for f in test_fs:
        im = Image.open(bank_dir / "cutouts" / f"f{f:02d}.png").convert("RGBA").resize((align_sz, align_sz), Image.BILINEAR)
        tm = np.asarray(im)[..., 3] > 128
        masks[f] = tm
        w = np.ones((align_sz, align_sz), dtype=np.float64)
        ys = np.where(tm)[0]
        if len(ys):
            y_head_end = int(ys.min() + 0.22 * (ys.max() - ys.min()))
            w[:y_head_end, :] = 3.0
        weights[f] = w

    def transform_v(pts: np.ndarray, p: tuple[float, float, float, float, float, float, float, float]) -> np.ndarray:
        yaw, pitch, sx, sy, sz, tx, ty, tz = p
        R = _rot_y(yaw) @ _rot_x(pitch)
        S = np.array([sx, sy, sz], dtype=np.float64)
        return ((pts - center) * S[None, :]) @ R.T + center + np.array([tx, ty, tz], dtype=np.float64)

    def eval_iou(p: tuple[float, float, float, float, float, float, float, float]) -> tuple[float, float, list[float]]:
        Vt = transform_v(V0, p)
        ious = []
        wious = []
        for f in test_fs:
            pm = _rasterize_silhouette_mask(Vt, F, cam_by_f[f], align_sz)
            tm = masks[f]
            w = weights[f]
            ious.append(float((pm & tm).sum()) / max(1, int((pm | tm).sum())))
            wious.append(float(w[pm & tm].sum()) / max(1e-6, float(w[pm | tm].sum())))
        return sum(wious) / max(1, len(wious)), sum(ious) / max(1, len(ious)), ious

    # Coarse score of each cardinal facing. It is recorded but cannot be trusted to pick one: the
    # mesh is only centred on its bounding box here, so a figure with a cloak trailing behind it
    # sits forward of its true place, and a robed or caped body, close to a cone, can then score
    # better back to front than the right way round (the archmage: 0.63 the right way, 0.69 reversed).
    coarse: dict[float, tuple[float, float]] = {}
    for y0 in yaw_starts:
        wsc, sc, _ = eval_iou((float(y0), 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0))
        coarse[float(y0)] = (wsc, sc)

    def refine(start: list[float], start_wsc: float) -> tuple[float, list[float]]:
        """Coordinate refinement over (yaw, pitch, sx, sy, sz, tx, ty, tz) from one starting facing."""
        best_sc, best_p = start_wsc, list(start)
        for deltas in [
            (8.0, 6.0, 0.06, 0.06, 0.06, 0.05, 0.05, 0.05),
            (3.0, 2.5, 0.025, 0.025, 0.025, 0.02, 0.02, 0.02),
            (1.0, 1.0, 0.01, 0.01, 0.01, 0.008, 0.008, 0.008),
        ]:
            improved = True
            while improved:
                improved = False
                for dim, d in enumerate(deltas):
                    for sgn in (-1.0, 1.0):
                        cand = list(best_p)
                        cand[dim] += sgn * d
                        # Keep pitch modest so Hunyuan3D doesn't tilt excessively
                        if dim == 1 and abs(cand[1]) > 14.0:
                            continue
                        wsc, _, _ = eval_iou(tuple(cand))  # type: ignore[arg-type]
                        if wsc > best_sc + 2e-4:
                            best_sc, best_p = wsc, cand
                            improved = True
        return best_sc, best_p

    # So every facing is refined in full and the fit after refinement decides (the archmage: 0.90
    # the right way, 0.77 reversed). A tie goes to the earlier start, the reconstruction's own front.
    best_wsc = -1.0
    best_p: list[float] = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    refined: dict[float, float] = {}
    for y0, (c_wsc, _c_sc) in coarse.items():
        wsc, cand = refine([y0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], c_wsc)
        _, u_sc, _ = eval_iou(tuple(cand))  # type: ignore[arg-type]
        refined[y0] = u_sc
        if wsc > best_wsc:
            best_wsc, best_p = wsc, cand

    _, final_iou, per_f = eval_iou(tuple(best_p))  # type: ignore[arg-type]
    V_aligned = transform_v(V0, tuple(best_p))  # type: ignore[arg-type]
    return V_aligned, {
        "mean_iou": round(final_iou, 4),
        "per_facing_iou": [round(x, 3) for x in per_f],
        "params": [round(x, 4) for x in best_p],
        "facings_tried": [
            {"yaw": y0, "coarse_iou": round(coarse[y0][1], 4), "refined_iou": round(refined[y0], 4)}
            for y0 in coarse
        ],
    }


def _vdtm_bone_segments(j: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """Return `(a, b, radius_m)` for each of the 14 smooth articulated VDTM bones."""
    pelvis = 0.5 * (j["r_hip"] + j["l_hip"])
    neck = j["neck"]
    s1 = pelvis + 0.34 * (neck - pelvis)
    s2 = pelvis + 0.68 * (neck - pelvis)
    # Stop spine2 just below the neck collar so upper torso weights don't bleed into the jaw/skull.
    collar_top = neck - np.array([0.0, 0.025, 0.0])
    r_fist = j["r_wrist"] + 0.30 * (j["r_wrist"] - j["r_elbow"])
    l_fist = j["l_wrist"] + 0.30 * (j["l_wrist"] - j["l_elbow"])
    head_top = j["head"] + 0.55 * (j["head"] - neck)
    return {
        "pelvis": (pelvis - np.array([0.0, 0.06, 0.0]), s1, 0.16),
        "spine1": (s1, s2, 0.16),
        "spine2": (s2, collar_top, 0.155),
        "head": (neck + 0.30 * (j["head"] - neck), head_top, 0.115),
        "upperarm_r": (j["r_shoulder"] + 0.08 * (j["r_elbow"] - j["r_shoulder"]), j["r_elbow"], 0.084),
        "forearm_r": (j["r_elbow"], r_fist, 0.070),
        "upperarm_l": (j["l_shoulder"] + 0.08 * (j["l_elbow"] - j["l_shoulder"]), j["l_elbow"], 0.084),
        "forearm_l": (j["l_elbow"], l_fist, 0.070),
        "thigh_r": (j["r_hip"], j["r_knee"], 0.092),
        "shin_r": (j["r_knee"], j["r_ankle"] + np.array([0.0, 0.03, 0.0]), 0.078),
        "foot_r": (j["r_ankle"] - np.array([0.0, 0.02, 0.03]), j["r_toe"], 0.068),
        "thigh_l": (j["l_hip"], j["l_knee"], 0.092),
        "shin_l": (j["l_knee"], j["l_ankle"] + np.array([0.0, 0.03, 0.0]), 0.078),
        "foot_l": (j["l_ankle"] - np.array([0.0, 0.02, 0.03]), j["l_toe"], 0.068),
    }


def compute_laplacian_skin_weights(
    V: np.ndarray,
    F: np.ndarray,
    joints: dict[str, np.ndarray],
    *,
    smooth_strength: float = 0.95,
    max_influences: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth topological heat-diffusion skin weights `(bone_ids_Nx4, bone_w_Nx4)` over 14 bones.

    Solves `(smooth_strength * L + diag(c)) W = diag(c) P` on the welded mesh edge graph using
    `scipy.sparse.linalg.spsolve`, then applies rigid head/helmet/horn isolation above the neck
    collar so skulls, horned helmets, and hoods stay 100% undistorted under extreme hunched poses,
    while flowing robes/capes blend smoothly along mesh topology.
    """
    n_v = len(V)
    segs = _vdtm_bone_segments(joints)
    n_b = len(VDTM_BONES)
    neck_y = float(joints["neck"][1])
    head_bi = VDTM_BONES.index("head")

    # Compute normalized distance from every vertex to each bone capsule
    neck_x = float(joints["neck"][0])
    neck_z = float(joints["neck"][2])
    sh_y = 0.5 * float(joints["r_shoulder"][1] + joints["l_shoulder"][1])
    in_head_col = (np.abs(V[:, 0] - neck_x) < 0.26) & (V[:, 2] > neck_z - 0.28)
    is_back_wing = (V[:, 1] > sh_y - 0.05) & ((V[:, 2] < neck_z - 0.16) | (np.abs(V[:, 0] - neck_x) > 0.34))

    dists = np.empty((n_v, n_b), dtype=np.float64)
    for bi, bname in enumerate(VDTM_BONES):
        a, b, rad = segs[bname]
        ab = b - a
        ab2 = max(float(np.dot(ab, ab)), 1e-8)
        t = np.clip(((V - a[None, :]) @ ab) / ab2, 0.0, 1.0)
        closest = a[None, :] + t[:, None] * ab[None, :]
        d = np.linalg.norm(V - closest, axis=1)
        # Clavicle bridge stops inside the shoulder joints (0.18..0.82) so spine2 covers upper
        # chest/pauldrons without swallowing the deltoid and upper bicep of unarmored arms.
        if bname == "spine2":
            sh_a = joints["r_shoulder"] + 0.18 * (joints["l_shoulder"] - joints["r_shoulder"])
            sh_b = joints["r_shoulder"] + 0.82 * (joints["l_shoulder"] - joints["r_shoulder"])
            sh_ab = sh_b - sh_a
            sh2 = max(float(np.dot(sh_ab, sh_ab)), 1e-8)
            st = np.clip(((V - sh_a[None, :]) @ sh_ab) / sh2, 0.0, 1.0)
            sc = sh_a[None, :] + st[:, None] * sh_ab[None, :]
            d_sh = np.linalg.norm(V - sc, axis=1) * 0.98
            d = np.minimum(d, np.where(V[:, 1] < neck_y + 0.02, d_sh, d_sh + 0.25))
        # Penalty keeps spine2/arms from grabbing cranium/hood/horns strictly inside the head column,
        # while keeping wide/back-mounted appendages (wings, quivers, cloaks) on spine2 instead of head/arms!
        if bname == "head":
            d = np.where(~in_head_col, d + 0.55, d)
        else:
            d = np.where(in_head_col & (V[:, 1] > neck_y + 0.07), d + 0.65 * (V[:, 1] - (neck_y + 0.07)), d)
            if bname in ("upperarm_r", "upperarm_l", "forearm_r", "forearm_l"):
                d = np.where(is_back_wing, d + 0.45, d)
        dists[:, bi] = d / max(rad, 0.04)

    min_d = dists.min(axis=1, keepdims=True)
    prior = np.exp(-4.2 * np.maximum(0.0, dists - min_d))
    prior /= np.maximum(prior.sum(axis=1, keepdims=True), 1e-8)

    # Build normalized symmetric graph Laplacian L over mesh edges (cap outlier long edges so slivers can't short-circuit!)
    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    edge_len = np.linalg.norm(V[e0] - V[e1], axis=1)
    edge_w = np.where(edge_len < 0.08, 1.0 / np.maximum(edge_len, 2e-3), 0.1 / np.maximum(edge_len, 2e-3))
    A = sparse.coo_matrix((edge_w, (e0, e1)), shape=(n_v, n_v)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sparse.diags(deg) - A

    # Strong confidence on skull/helmet/horns & limbs; softer at cloth hems & joints for smooth blending.
    # Guard isolated (deg == 0) vertices left by aggressive decimation so M stays SPD / non-singular.
    pos_deg = deg > 0.0
    mean_deg = max(float(np.mean(deg[pos_deg])) if np.any(pos_deg) else 1.0, 1e-4)
    deg_norm = np.where(pos_deg, deg / mean_deg, 1.0)
    c = (1.0 / np.maximum(min_d.ravel() ** 2 + 0.12, 0.12)) * deg_norm
    is_above_neck = in_head_col & (V[:, 1] > (neck_y + 0.045))
    c = np.where(is_above_neck & (np.argmin(dists, axis=1) == head_bi), c * 5.0, c)

    M = smooth_strength * L + sparse.diags(c)
    W = spsolve(M.tocsc(), prior * c[:, None])
    W = np.clip(W, 0.0, None)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)

    # Rigid Head / Helmet / Horn Isolation: any vertex inside the head/hood/horn envelope above the
    # 4.5cm neck articulation band ramps smoothly to 100% rigid `head` weight (zero cranium/jaw collapse!).
    dom = np.argmax(W, axis=1)
    head_zone = in_head_col & ((dom == head_bi) | ((V[:, 1] > neck_y + 0.055) & (W[:, head_bi] > 0.30)))
    t_rigid = np.clip((V[:, 1] - (neck_y + 0.015)) / 0.045, 0.0, 1.0)
    t_rigid = t_rigid * t_rigid * (3.0 - 2.0 * t_rigid)  # smoothstep
    blend_rigid = np.where(head_zone, t_rigid, 0.0)
    if np.any(blend_rigid > 1e-4):
        W_rigid = np.zeros_like(W)
        W_rigid[:, head_bi] = 1.0
        W = (1.0 - blend_rigid[:, None]) * W + blend_rigid[:, None] * W_rigid
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)

    # Keep top-K influences per vertex sorted descending (k=0 is always dominant bone for DQS hemisphere alignment).
    # Subtract a capped (K+1)-th weight (<= 0.07) before normalizing to eliminate small-tail rank-4/5 jump cliffs
    # without over-sharpening broad multi-bone shoulder/torso blends.
    k_eff = min(max_influences, n_b)
    sorted_idx = np.argsort(-W, axis=1)
    order = sorted_idx[:, :k_eff]
    top_w = np.take_along_axis(W, order, axis=1)
    if n_b > k_eff:
        w_next = np.minimum(W[np.arange(n_v), sorted_idx[:, k_eff]], 0.07)
        hinged = np.maximum(0.0, top_w - w_next[:, None])
        has_pos = hinged.sum(axis=1) > 1e-8
        top_w = np.where(has_pos[:, None], hinged, top_w)
    top_w = np.where(top_w > 0.01, top_w, 0.0)
    top_w /= np.maximum(top_w.sum(axis=1, keepdims=True), 1e-8)
    return order.astype(np.int32), top_w.astype(np.float32)


def _stabilized_foot_rot(
    rest_j: dict[str, np.ndarray],
    j_pose: dict[str, np.ndarray],
    R_shin: np.ndarray,
    R_hip: np.ndarray,
    side: str,
) -> np.ndarray:
    """Compute planted/level ankle rotation for `foot_r` / `foot_l` so feet never flip backward with the shin
    and rest-pose stance turnout straightens naturally toward the stride direction while walking."""
    ankle_live = j_pose[f"{side}_ankle"]
    ankle_rest = rest_j[f"{side}_ankle"]
    # Keep foot yaw aligned with character/leg facing (`R_hip`), and keep pitch near horizontal when planted!
    lift_m = max(0.0, float(ankle_live[1] - ankle_rest[1]))
    stride_m = float(np.hypot(ankle_live[0] - ankle_rest[0], ankle_live[2] - ankle_rest[2]))
    # Counter-rotate excessive outward stance toe-out (> 5 deg) during active locomotion to prevent duck-walking
    R_base = R_hip
    if f"{side}_toe" in rest_j and (stride_m > 0.015 or lift_m > 0.015):
        fv = rest_j[f"{side}_toe"] - ankle_rest
        turnout_deg = math.degrees(math.atan2(float(fv[0]), max(float(fv[2]), 1e-4)))
        excess = turnout_deg - 5.0 if turnout_deg > 5.0 else (turnout_deg + 5.0 if turnout_deg < -5.0 else 0.0)
        if abs(excess) > 0.5:
            motion_blend = min(1.0, max(stride_m / 0.08, lift_m / 0.05))
            corr_deg = float(np.clip(-0.70 * excess * motion_blend, -16.0, 16.0))
            R_base = R_hip @ _rot_y(corr_deg)
    # Blend only 0..25% of shin tilt when foot is lifted mid-stride; stay 100% level on ground contact
    tilt_alpha = min(0.25, lift_m / 0.28 * 0.25)
    return _slerp_rot(R_base, R_shin, tilt_alpha)


def _bone_transforms_from_pose(
    rest_j: dict[str, np.ndarray],
    j_pose: dict[str, np.ndarray],
    part_R: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigid `(R_bones_14x3x3, t_bones_14x3)` mapping rest 3D points -> posed 3D points.

    Distributes torso rotation smoothly across the 3 spine segments (`pelvis`, `spine1`, `spine2`),
    keeps `head` upright-stabilized & rigid on `neck`, and keeps `foot_r`/`foot_l` planted/level on the ground.
    """
    pelvis0 = 0.5 * (rest_j["r_hip"] + rest_j["l_hip"])
    pelvis1 = 0.5 * (j_pose["r_hip"] + j_pose["l_hip"])
    R_torso = part_R["torso"]

    hip_l1 = j_pose["l_hip"] - j_pose["r_hip"]
    hip_l1_h = np.array([hip_l1[0], 0.0, hip_l1[2]], dtype=np.float64)
    if np.linalg.norm(hip_l1_h) > 1e-4:
        hl = _norm(hip_l1_h)
        hf = _norm(np.cross(hl, np.array([0.0, 1.0, 0.0])))
        R_hip = np.column_stack([hl, np.array([0.0, 1.0, 0.0]), hf])
    else:
        R_hip = R_torso

    R_pelvis = _slerp_rot(R_hip, R_torso, 0.25)
    R_spine1 = _slerp_rot(R_hip, R_torso, 0.65)
    R_spine2 = R_torso

    # Gently damp extreme downward head pitch (> 30 deg face-down mocap) so the skull/face stays legible
    # from overhead/tactical cameras instead of staring straight into the floor!
    R_head_raw = part_R["head"]
    head_up = R_head_raw[:, 1]
    if head_up[1] < 0.86:
        # Blend gently toward upright yaw-matched head frame (preserves facing yaw & dramatic lean without collapsing face!)
        h_fwd = R_head_raw[:, 2]
        h_fwd_h = np.array([h_fwd[0], 0.0, h_fwd[2]], dtype=np.float64)
        if np.linalg.norm(h_fwd_h) > 1e-4:
            fz = _norm(h_fwd_h)
            fx = _norm(np.cross(np.array([0.0, 1.0, 0.0]), fz))
            R_head_upright = np.column_stack([fx, np.array([0.0, 1.0, 0.0]), fz])
            R_head = _slerp_rot(R_head_upright, R_head_raw, 0.55)
        else:
            R_head = R_head_raw
    else:
        R_head = R_head_raw

    s1_0 = pelvis0 + 0.34 * (rest_j["neck"] - pelvis0)
    s2_0 = pelvis0 + 0.68 * (rest_j["neck"] - pelvis0)
    s1_1 = pelvis1 + R_pelvis @ (s1_0 - pelvis0)
    s2_1 = s1_1 + R_spine1 @ (s2_0 - s1_0)
    neck_1 = s2_1 + R_spine2 @ (rest_j["neck"] - s2_0)
    neck_shift = j_pose["neck"] - neck_1
    s1_1 = s1_1 + 0.35 * neck_shift
    s2_1 = s2_1 + 0.75 * neck_shift

    R_foot_r = _stabilized_foot_rot(rest_j, j_pose, part_R["shin_r"], R_hip, "r")
    R_foot_l = _stabilized_foot_rot(rest_j, j_pose, part_R["shin_l"], R_hip, "l")

    rest_pivots = {
        "pelvis": pelvis0,
        "spine1": s1_0,
        "spine2": s2_0,
        "head": rest_j["neck"],
        "upperarm_r": rest_j["r_shoulder"],
        "forearm_r": rest_j["r_elbow"],
        "upperarm_l": rest_j["l_shoulder"],
        "forearm_l": rest_j["l_elbow"],
        "thigh_r": rest_j["r_hip"],
        "shin_r": rest_j["r_knee"],
        "foot_r": rest_j["r_ankle"],
        "thigh_l": rest_j["l_hip"],
        "shin_l": rest_j["l_knee"],
        "foot_l": rest_j["l_ankle"],
    }
    live_pivots = {
        "pelvis": pelvis1,
        "spine1": s1_1,
        "spine2": s2_1,
        "head": j_pose["neck"],
        "upperarm_r": j_pose["r_shoulder"],
        "forearm_r": j_pose["r_elbow"],
        "upperarm_l": j_pose["l_shoulder"],
        "forearm_l": j_pose["l_elbow"],
        "thigh_r": j_pose["r_hip"],
        "shin_r": j_pose["r_knee"],
        "foot_r": j_pose["r_ankle"],
        "thigh_l": j_pose["l_hip"],
        "shin_l": j_pose["l_knee"],
        "foot_l": j_pose["l_ankle"],
    }
    rots = {
        "pelvis": R_pelvis,
        "spine1": R_spine1,
        "spine2": R_spine2,
        "head": R_head,
        "upperarm_r": part_R["upperarm_r"],
        "forearm_r": part_R["forearm_r"],
        "upperarm_l": part_R["upperarm_l"],
        "forearm_l": part_R["forearm_l"],
        "thigh_r": part_R["thigh_r"],
        "shin_r": part_R["shin_r"],
        "foot_r": R_foot_r,
        "thigh_l": part_R["thigh_l"],
        "shin_l": part_R["shin_l"],
        "foot_l": R_foot_l,
    }

    R_arr = np.empty((len(VDTM_BONES), 3, 3), dtype=np.float64)
    t_arr = np.empty((len(VDTM_BONES), 3), dtype=np.float64)
    for i, b in enumerate(VDTM_BONES):
        R_b = rots[b]
        R_arr[i] = R_b
        t_arr[i] = live_pivots[b] - R_b @ rest_pivots[b]
    return R_arr, t_arr


def _pose_to_dual_quats(
    rest_joints: dict[str, np.ndarray],
    pose_state: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one 3D pose state into 14 bone dual quaternions `(qr_14x4, qd_14x4)`."""
    j_pose, part_R, _ = pose_state
    R_b, t_b = _bone_transforms_from_pose(rest_joints, j_pose, part_R)
    n_b = len(R_b)
    qr_b = np.empty((n_b, 4), dtype=np.float64)
    qd_b = np.empty((n_b, 4), dtype=np.float64)
    for i in range(n_b):
        q = _mat_to_quat(R_b[i])
        w, x, y, z = q
        tx, ty, tz = t_b[i]
        qr_b[i] = q
        qd_b[i] = np.array([
            0.5 * (-tx * x - ty * y - tz * z),
            0.5 * (tx * w + ty * z - tz * y),
            0.5 * (-tx * z + ty * w + tz * x),
            0.5 * (tx * y - ty * x + tz * w),
        ], dtype=np.float64)
    # Align every child bone's quaternion hemisphere to its parent along the skeleton hierarchy so
    # adjacent bones never flip sign across 180-degree overhead swings (eliminating DQS seam spikes).
    for bi, par in enumerate(VDTM_BONE_PARENTS):
        if par >= 0 and float(np.dot(qr_b[bi], qr_b[par])) < 0.0:
            qr_b[bi] = -qr_b[bi]
            qd_b[bi] = -qd_b[bi]
    return qr_b, qd_b


# --- Step 4: Bone-Local VDTM Renderer & Sprite-Sheet Baker -----------------------------------

def _smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_vertex_fallback_colors(
    V_rest: np.ndarray,
    N_rest: np.ndarray,
    F: np.ndarray,
    bone_ids: np.ndarray,
    view_dirs: np.ndarray,
    view_locs: np.ndarray,
    view_tgts: np.ndarray,
    view_rights: np.ndarray,
    view_ups: np.ndarray,
    view_orthos: np.ndarray,
    view_rgb_stack: np.ndarray,
    view_alpha_stack: np.ndarray,
    view_z_stack: np.ndarray,
    *,
    occ_bias: float = 0.045,
    diff_strength: float = 0.25,
    forward_face_rgb: np.ndarray | None = None,
    forward_face_calib: dict[str, Any] | None = None,
) -> np.ndarray:
    """Bake smooth per-vertex fallback RGB `(N, 3)` float32 in `[0, 255]` via bone-aware harmonic diffusion.

    Seen vertices accumulate unoccluded interior orbit paint weighted by `facing^2`; never-seen
    vertices (armpits, inner thighs, torso flanks behind arms) solve `L C = 0` smoothly across the
    mesh graph with cross-bone edges down-weighted so limb paint never bleeds onto torso flanks.
    """
    n_v = len(V_rest)
    if n_v == 0:
        return np.zeros((0, 3), dtype=np.float32)

    n_c, tex_h, tex_w = view_alpha_stack.shape
    depth_h, depth_w = view_z_stack.shape[1], view_z_stack.shape[2]

    loc_r = np.einsum("ci,ci->c", view_locs, view_rights)
    loc_u = np.einsum("ci,ci->c", view_locs, view_ups)
    tgt_d = np.einsum("ci,ci->c", view_tgts, view_dirs)

    u_norm = ((V_rest @ view_rights.T) - loc_r[None, :]) / view_orthos[None, :] + 0.5
    v_norm = 0.5 - ((V_rest @ view_ups.T) - loc_u[None, :]) / view_orthos[None, :]
    z_proj = (V_rest @ view_dirs.T) - tgt_d[None, :]
    facing = np.maximum(0.0, N_rest @ view_dirs.T)

    in_bounds = (u_norm >= 0.0) & (u_norm <= 1.0) & (v_norm >= 0.0) & (v_norm <= 1.0)
    c_grid = np.broadcast_to(np.arange(n_c, dtype=np.int32)[None, :], (n_v, n_c))

    du = np.clip(np.round(u_norm * (depth_w - 1)).astype(np.int32), 0, depth_w - 1)
    dv = np.clip(np.round(v_norm * (depth_h - 1)).astype(np.int32), 0, depth_h - 1)
    z_ref = view_z_stack[c_grid, dv, du]
    unoccluded = (z_ref <= -1e8) | (z_proj >= (z_ref - occ_bias))

    fx = np.clip(u_norm * (tex_w - 1), 0.0, tex_w - 1.001)
    fy = np.clip(v_norm * (tex_h - 1), 0.0, tex_h - 1.001)
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    dx = (fx - x0).astype(np.float32)
    dy = (fy - y0).astype(np.float32)

    a_hit = view_alpha_stack[c_grid, np.clip(np.round(fy).astype(np.int32), 0, tex_h - 1), np.clip(np.round(fx).astype(np.int32), 0, tex_w - 1)]
    clean_vis = in_bounds & unoccluded & (a_hit > 0.50)

    # Strong confidence for clean front-facing observations; gentler fallback for grazing visible faces.
    obs_w = np.where(
        clean_vis & (facing > 0.12),
        facing * facing,
        np.where(clean_vis & (facing > 0.02), 0.20 * facing * facing, 0.0),
    )

    # Bilinear RGB lookup only where weights are positive (fast & low memory)
    obs_rgb = np.zeros((n_v, 3), dtype=np.float64)
    w_sum = obs_w.sum(axis=1)
    vi, ci = np.nonzero(obs_w > 1e-6)
    if len(vi) > 0:
        xi, yi = x0[vi, ci], y0[vi, ci]
        dxi = dx[vi, ci][:, None]
        dyi = dy[vi, ci][:, None]
        c00 = view_rgb_stack[ci, yi, xi]
        c10 = view_rgb_stack[ci, yi, xi + 1]
        c01 = view_rgb_stack[ci, yi + 1, xi]
        c11 = view_rgb_stack[ci, yi + 1, xi + 1]
        rgb_s = (
            c00 * (1.0 - dxi) * (1.0 - dyi)
            + c10 * dxi * (1.0 - dyi)
            + c01 * (1.0 - dxi) * dyi
            + c11 * dxi * dyi
        )
        np.add.at(obs_rgb, vi, rgb_s * obs_w[vi, ci][:, None])

    seen = w_sum > 1e-4
    if not np.any(seen):
        return np.full((n_v, 3), 128.0, dtype=np.float32)

    obs_rgb[seen] /= w_sum[seen, None]

    # For vertices unseen by all 25°-overhead orbit views (e.g. underside of chin & upper throat),
    # sample the calibrated straight-on eye-level portrait (`face_cells/00_neutral.png`) when
    # present so the under-chin inherits real painted jaw-shadow/neck tones instead of a flat patch.
    if forward_face_rgb is not None and isinstance(forward_face_calib, dict):
        fc = np.asarray(forward_face_calib.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
        fo = float(forward_face_calib.get("ortho_scale", 0.0))
        if fo > 1e-4:
            fh_im, fw_im = forward_face_rgb.shape[:2]
            fu = (V_rest[:, 0] - fc[0]) / fo + 0.5
            fv = 0.5 - (V_rest[:, 1] - fc[1]) / fo
            # Cover chin, under-chin, and upper neck on the front side of the head
            in_face = (
                (~seen | (w_sum < 0.08))
                & (fu > 0.22) & (fu < 0.78)
                & (fv > 0.20) & (fv < 0.90)
                & (V_rest[:, 2] >= fc[2] - 0.02)
                & (N_rest[:, 2] > -0.25)
            )
            if np.any(in_face):
                fvi = np.nonzero(in_face)[0]
                px = np.clip(fu[fvi] * (fw_im - 1), 0.0, fw_im - 1.001)
                py = np.clip(fv[fvi] * (fh_im - 1), 0.0, fh_im - 1.001)
                ix0, iy0 = px.astype(np.int32), py.astype(np.int32)
                fx, fy = (px - ix0).astype(np.float64)[:, None], (py - iy0).astype(np.float64)[:, None]
                frgb = (
                    forward_face_rgb[iy0, ix0] * (1.0 - fx) * (1.0 - fy)
                    + forward_face_rgb[iy0, ix0 + 1] * fx * (1.0 - fy)
                    + forward_face_rgb[iy0 + 1, ix0] * (1.0 - fx) * fy
                    + forward_face_rgb[iy0 + 1, ix0 + 1] * fx * fy
                )
                # Keep only non-background portrait pixels (background is flat slate ~[56,62,72])
                bg_dist = np.abs(frgb - np.array([56.0, 62.0, 72.0])).max(axis=1)
                ok = bg_dist > 18.0
                if np.any(ok):
                    k_idx = fvi[ok]
                    # Blend gently into sparsely-seen vertices; anchor unseen under-chin vertices cleanly
                    w_face = np.where(~seen[k_idx], 0.45, 0.25)
                    obs_rgb[k_idx] = np.where(
                        seen[k_idx, None],
                        obs_rgb[k_idx] * (1.0 - w_face[:, None]) + frgb[ok] * w_face[:, None],
                        frgb[ok],
                    )
                    w_sum[k_idx] = np.maximum(w_sum[k_idx], w_face)
                    seen[k_idx] = True

    mean_rgb = obs_rgb[seen].mean(axis=0)
    obs_conf = np.where(seen, np.minimum(1.0, w_sum), 0.0)

    if len(F) == 0:
        out = obs_rgb.copy()
        out[~seen] = mean_rgb
        return out.clip(0.0, 255.0).astype(np.float32)

    # Bone-aware mesh Laplacian: down-weight edges crossing different dominant bones so arm paint
    # never leaks across an armpit or narrow gap onto torso flanks while keeping all components connected.
    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    edge_len = np.linalg.norm(V_rest[e0] - V_rest[e1], axis=1)
    dom_b = bone_ids[:, 0] if bone_ids.ndim == 2 else bone_ids
    same_bone = dom_b[e0] == dom_b[e1]
    edge_w = (1.0 / np.maximum(edge_len, 2e-3)) * np.where(same_bone, 1.0, 0.15)
    A = sparse.coo_matrix((edge_w, (e0, e1)), shape=(n_v, n_v)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sparse.diags(deg) - A

    pos_deg = deg > 0.0
    mean_deg = max(float(np.mean(deg[pos_deg])) if np.any(pos_deg) else 1.0, 1e-4)
    c_diag = obs_conf * (deg / mean_deg) * 6.0
    eps = 1e-5
    M = (diff_strength * L + sparse.diags(c_diag + eps)).tocsc()
    rhs = obs_rgb * c_diag[:, None] + eps * mean_rgb[None, :]
    solved = spsolve(M, rhs)
    return np.asarray(solved, dtype=np.float32).clip(0.0, 255.0)


def _carry_paint_outward(
    arr: np.ndarray,
    margin_px: float,
    depth: np.ndarray | None = None,
    region: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Carry a cutout's colour outward past its edge: `(rgb, covers)` for an RGBA float array.

    A proxy is a little larger than its paintings in places, so surface just outside a painting's
    figure needs paint from that painting. Its outermost ring is chroma-key residue and is
    replaced from just inside, and the painting is then continued past its outline by mirroring it
    about its own edge.

    `covers` is 0 except on the margin texels where that carried colour may stand in for paint,
    where it is how far out the texel lies, from just above 0 at the outline to 1 at the margin's
    edge. Those are the texels where the
    proxy's surface there is the same body part as the surface the colour came from (`region`,
    the proxy's part id from this view on the same grid, negative where it is absent) and within
    `PAINT_MARGIN_DEPTH_M` of it in depth (`depth`, likewise, very negative where absent). That is
    a part overshooting its own outline. Without the checks the edge of a head lends its hair and
    skin to the collar behind it. With no `depth` or `region`, nothing is marked."""
    from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter

    fg = arr[..., 3] > 200.0
    rgb = arr[..., :3].copy()
    covers = np.zeros(fg.shape, dtype=np.float32)
    if not fg.any() or fg.all():
        return rgb, covers
    # The cutout's outermost ring is chroma-key residue: paler or greener than the paint beside it.
    # At the figure's outline nobody sees it, but where the proxy is larger than the painting the
    # ring sits inside the figure as a pale line. It takes the colour of the paint just inside it.
    ring_px = max(1, int(round(margin_px / 12.0)))
    solid = binary_erosion(fg, iterations=ring_px)
    if not solid.any():
        solid = fg
    _, idx_solid = distance_transform_edt(~solid, return_indices=True)
    ring = fg & ~solid
    rgb[ring] = arr[idx_solid[0][ring], idx_solid[1][ring], :3]

    # Far enough in to be past the dark outline most paintings end on.
    inset = max(1, int(round(margin_px / 3.0)))
    core = binary_erosion(fg, iterations=inset)
    if not core.any():
        core = fg
    _, idx = distance_transform_edt(~core, return_indices=True)
    dist_fg = distance_transform_edt(~fg)
    margin = (~fg) & (dist_fg <= margin_px)
    rim = fg & ~core
    spill = rim & (rgb[..., 1] > np.maximum(rgb[..., 0], rgb[..., 2]))
    rgb[spill, 1] = np.maximum(rgb[spill, 0], rgb[spill, 2])
    # Past the outline, the painting is continued by mirroring it about its own edge: each margin
    # texel takes the paint as far inside the edge as it lies outside. That keeps the texels crisp
    # and the brushwork going, where a flat colour reads as a patch. Where the mirror image falls
    # off the paint (a part narrower than the margin), it takes a softened colour from inside.
    known = (core | margin).astype(np.float32)
    flat = rgb.copy()
    flat[margin] = arr[idx[0][margin], idx[1][margin], :3]
    sigma = max(1.5, margin_px / 4.0)
    weight = np.maximum(gaussian_filter(known, sigma), 1e-6)
    soft = np.stack([gaussian_filter(flat[..., c] * known, sigma) for c in range(3)], axis=-1) / weight[..., None]
    ys, xs = np.nonzero(margin)
    my = np.clip(2 * idx_solid[0][ys, xs] - ys, 0, fg.shape[0] - 1)
    mx = np.clip(2 * idx_solid[1][ys, xs] - xs, 0, fg.shape[1] - 1)
    mirrored = solid[my, mx]
    rgb[ys, xs] = np.where(mirrored[:, None], rgb[my, mx], soft[ys, xs])
    if depth is not None and region is not None:
        here = depth[margin]
        source = depth[idx[0][margin], idx[1][margin]]
        same_part = (region[margin] >= 0) & (region[margin] == region[idx[0][margin], idx[1][margin]])
        ok = same_part & (here > -1e8) & (source > -1e8) & (np.abs(here - source) <= PAINT_MARGIN_DEPTH_M)
        covers[margin] = np.where(ok, np.clip(dist_fg[margin] / max(margin_px, 1e-6), 1e-3, 1.0), 0.0)
    return rgb, covers


def _spread_occluders(zb: np.ndarray, part: np.ndarray, radius_px: int, skip: tuple[int, ...] = ()) -> np.ndarray:
    """A view's rest depth with every body part's depth spread outward over what lies behind it.

    A painting's arm never sits exactly where the proxy's arm does: the painted hand is a few
    centimetres off, and that much of it lands on the thigh behind, which the plain depth test
    calls visible. So, for the occlusion test only, each part's depth is carried `radius_px`
    past its outline wherever the surface there is another part at least `OCCLUDER_GAP_M` behind.
    That strip then counts as hidden in this view and takes its paint from a view that sees it
    clear of the limb. `zb` is depth toward the camera, `-1e9` where empty; `part` is -1 there.
    Parts in `skip` are not spread: a head's would take the neck under the chin away from the
    one painting that shows it whole."""
    from scipy.ndimage import maximum_filter

    out = zb.copy()
    if radius_px < 1:
        return out
    size = 2 * int(radius_px) + 1
    for k in np.unique(part[part >= 0]):
        if int(k) in skip:
            continue
        zk = maximum_filter(np.where(part == k, zb, -1e9), size=size)
        take = (part >= 0) & (part != k) & (zk > zb + OCCLUDER_GAP_M)
        out[take] = np.maximum(out[take], zk[take])
    return out


def _bake_fallback_volume_rgba(
    V_rest: np.ndarray,
    fallback_rgb: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    *,
    grid_n: int = 32,
) -> Image.Image:
    """Pack a `grid_n^3` 3D lookup volume of per-vertex fallback RGB into a 2D RGBA8 PNG (`8x4` Z-slices)."""
    from scipy.spatial import cKDTree

    n = int(grid_n)
    cols = 8
    rows = (n + cols - 1) // cols
    span = np.maximum(bbox_max - bbox_min, 1e-4)
    coords = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="xy")  # (ny, nx, nz)
    pts = np.stack([
        bbox_min[0] + gx * span[0],
        bbox_min[1] + gy * span[1],
        bbox_min[2] + gz * span[2],
    ], axis=-1).reshape((-1, 3))

    tree = cKDTree(V_rest.astype(np.float64, copy=False))
    _, nn = tree.query(pts, k=1)
    vol = fallback_rgb[nn].reshape((n, n, n, 3)).clip(0.0, 255.0).astype(np.uint8)

    img = np.zeros((rows * n, cols * n, 4), dtype=np.uint8)
    img[..., 3] = 255
    for iz in range(n):
        c = iz % cols
        r = iz // cols
        img[r * n : (r + 1) * n, c * n : (c + 1) * n, :3] = vol[:, :, iz, :]
    return Image.fromarray(img, "RGBA")


# View sharpness on the head bone (the body's is 10). At 800 the head is one painting except
# within about half a degree of the midpoint between two paintings; at 200 that cross-fade band was
# five degrees of every fifteen. Matches `HEAD_SHARPNESS` in `crates/rvdtm` and the web viewer.
HEAD_SHARPNESS = 800.0
# A pack marks the margin texels where a painting's carried-out edge colour may stand in for
# paint with an alpha (of 255) that rises from PAINT_MARGIN_ALPHA at the painting's outline to
# PAINT_MARGIN_ALPHA_FAR at the margin's outer edge, all below the 0.25 that counts as paint. Other
# margin texels are held at or below PAINT_MARGIN_ALPHA_OFF, under the shaders' cut at 4.
PAINT_MARGIN_ALPHA = 6.0
PAINT_MARGIN_ALPHA_FAR = 60.0
PAINT_MARGIN_ALPHA_OFF = 2.0
# How far past its outline a body part hides what is behind it, and how far behind that must be.
OCCLUDER_SPREAD_M = 0.035
OCCLUDER_GAP_M = 0.05
# How far apart in depth the proxy's surface and the surface an edge colour came from may be.
PAINT_MARGIN_DEPTH_M = 0.04
# Log-score cost of a painting's marked margin under the one-painting rule. At sharpness 800 a
# painting 15 degrees further round costs 27.7, so the nearest painting's margin beats a
# neighbour's real paint; a painting about as near, with real paint, still wins.
PAINT_MARGIN_PENALTY = -10.0


def solve_head_view_shift(
    cutout_rgba: Image.Image,
    view_part: np.ndarray,
    head_part: int,
    *,
    search_res: int = 512,
) -> dict[str, float]:
    """Find the sub-pixel `(dx, dy)` shift (in cutout pixels) aligning a cutout's painted head
    silhouette onto the 3D proxy's projected head silhouette (`view_part == head_part`).

    Excludes non-head body pixels (`view_part >= 0 & view_part != head_part`) from the ROI so
    shoulders, wings, or quadruped backs never perturb the head match.
    """
    from scipy.ndimage import binary_dilation

    H_im, W_im = cutout_rgba.height, cutout_rgba.width
    P_h, P_w = view_part.shape
    m3d_head_p = view_part == head_part
    if int(m3d_head_p.sum()) < 40:
        return {"dx": 0.0, "dy": 0.0, "iou_before": 0.0, "iou_after": 0.0, "applied": 0.0}

    m3d_body_p = (view_part >= 0) & (view_part != head_part)
    # Upsample masks + cutout alpha to `search_res` (~2px native precision -> <0.3px sub-pixel)
    S = int(min(max(search_res, P_h), max(H_im, W_im)))
    sc_full = float(H_im) / float(S)
    m3d_head = np.asarray(
        Image.fromarray((m3d_head_p.astype(np.uint8) * 255)).resize((S, S), Image.BILINEAR)
    ) > 127
    m3d_body = np.asarray(
        Image.fromarray((m3d_body_p.astype(np.uint8) * 255)).resize((S, S), Image.BILINEAR)
    ) > 127
    if int(m3d_head.sum()) < 40:
        return {"dx": 0.0, "dy": 0.0, "iou_before": 0.0, "iou_after": 0.0, "applied": 0.0}

    hys, hxs = np.nonzero(m3d_head)
    hy0, hy1 = int(hys.min()), int(hys.max()) + 1
    hx0, hx1 = int(hxs.min()), int(hxs.max()) + 1
    hh = max(8, hy1 - hy0)
    hw = max(8, hx1 - hx0)

    # Local ROI tightly framing the head + search halo, masking out non-head body pixels
    pad_y = int(round(hh * 0.42))
    pad_x = int(round(hw * 0.42))
    ry0 = max(0, hy0 - pad_y)
    ry1 = min(S, hy1 + int(round(hh * 0.10)))
    rx0 = max(0, hx0 - pad_x)
    rx1 = min(S, hx1 + pad_x)

    body_excl = binary_dilation(m3d_body, iterations=max(2, S // 256))
    eval_mask = ~body_excl[ry0:ry1, rx0:rx1]
    tgt = m3d_head[ry0:ry1, rx0:rx1] & eval_mask
    if int(tgt.sum()) < 40:
        return {"dx": 0.0, "dy": 0.0, "iou_before": 0.0, "iou_after": 0.0, "applied": 0.0}

    a_s = np.asarray(cutout_rgba.resize((S, S), Image.BILINEAR))[..., 3] > 20
    base_src = a_s[ry0:ry1, rx0:rx1] & eval_mask
    base_union = int(np.logical_or(tgt, base_src).sum())
    base_iou = float(np.logical_and(tgt, base_src).sum()) / max(base_union, 1)

    max_dy = max(4, int(round(hh * 0.26)))
    max_dx = max(3, int(round(hw * 0.18)))
    best_score = -1.0
    best_iou = base_iou
    best_d = (0, 0)
    grid = np.full((2 * max_dy + 1, 2 * max_dx + 1), -1.0, dtype=np.float64)

    for idy, dy in enumerate(range(-max_dy, max_dy + 1)):
        sy0, sy1 = ry0 - dy, ry1 - dy
        if sy0 < 0 or sy1 > S:
            continue
        for idx, dx in enumerate(range(-max_dx, max_dx + 1)):
            sx0, sx1 = rx0 - dx, rx1 - dx
            if sx0 < 0 or sx1 > S:
                continue
            src = a_s[sy0:sy1, sx0:sx1] & eval_mask
            inter = int(np.logical_and(tgt, src).sum())
            union = int(np.logical_or(tgt, src).sum())
            iou = float(inter) / max(union, 1)
            # Mild L2 preference for smaller shifts on flat plateaus
            score = iou - 1.5e-5 * (dx * dx + dy * dy)
            grid[idy, idx] = score
            if score > best_score:
                best_score = score
                best_iou = iou
                best_d = (dx, dy)

    bx, by = best_d
    iy, ix = by + max_dy, bx + max_dx
    sub_dx, sub_dy = float(bx), float(by)
    if 0 < ix < grid.shape[1] - 1 and grid[iy, ix - 1] >= 0.0 and grid[iy, ix + 1] >= 0.0:
        l, c, r = grid[iy, ix - 1], grid[iy, ix], grid[iy, ix + 1]
        denom = l - 2.0 * c + r
        if denom < -1e-9:
            sub_dx += float(np.clip(0.5 * (l - r) / denom, -0.5, 0.5))
    if 0 < iy < grid.shape[0] - 1 and grid[iy - 1, ix] >= 0.0 and grid[iy + 1, ix] >= 0.0:
        u, c, d = grid[iy - 1, ix], grid[iy, ix], grid[iy + 1, ix]
        denom = u - 2.0 * c + d
        if denom < -1e-9:
            sub_dy += float(np.clip(0.5 * (u - d) / denom, -0.5, 0.5))

    dx_full = sub_dx * sc_full
    dy_full = sub_dy * sc_full
    # Require a real silhouette improvement and non-trivial shift before warping
    applied = 1.0 if (best_iou > base_iou + 0.004 and math.hypot(dx_full, dy_full) >= 0.75) else 0.0
    if applied == 0.0:
        dx_full, dy_full, best_iou = 0.0, 0.0, base_iou
    return {
        "dx": round(dx_full, 3),
        "dy": round(dy_full, 3),
        "iou_before": round(base_iou, 4),
        "iou_after": round(best_iou, 4),
        "applied": applied,
    }


def register_cutout_head(
    cutout_rgba: Image.Image,
    view_part: np.ndarray,
    head_part: int,
    *,
    precomputed_shift: dict[str, float] | None = None,
) -> tuple[Image.Image, dict[str, float]]:
    """Apply a C1-smooth, diffeomorphic local warp shifting a cutout's painted head onto the 3D
    proxy head while keeping the torso, shoulders, arms, and feet 100% untouched.

    Inside the 3D head and surrounding hair (`d_head <= d_body`), the shift `(dx, dy)` is 100%
    rigid (zero facial distortion). Across the neck/collar (`d_body == 0, 0 < d_head < R_blend`),
    it decays smoothly to `(0, 0)` with `|grad(W * d)| < 0.7` so no folding can occur.
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates

    info = precomputed_shift if precomputed_shift is not None else solve_head_view_shift(cutout_rgba, view_part, head_part)
    dx_full = float(info.get("dx", 0.0))
    dy_full = float(info.get("dy", 0.0))
    if info.get("applied", 0.0) <= 0.0 or math.hypot(dx_full, dy_full) < 0.5:
        return cutout_rgba, info

    H_im, W_im = cutout_rgba.height, cutout_rgba.width
    P_h, P_w = view_part.shape
    sc = float(P_h) / float(H_im)

    m3d_head = view_part == head_part
    m3d_body = (view_part >= 0) & (view_part != head_part)
    if not np.any(m3d_head) or not np.any(m3d_body):
        return cutout_rgba, info

    hys = np.nonzero(m3d_head)[0]
    hh_p = max(6.0, float(int(hys.max()) - int(hys.min()) + 1))
    d_head = distance_transform_edt(~m3d_head).astype(np.float32)
    d_body = distance_transform_edt(~m3d_body).astype(np.float32)
    shift_p = math.hypot(dx_full * sc, dy_full * sc)
    # R_blend >= 2.2 * |shift| guarantees max |grad(W * shift)| <= 1.5 / 2.2 < 0.7 (strictly bijective)
    r_blend = max(2.2 * shift_p, 0.30 * hh_p, 4.0)
    t = np.clip((d_head - d_body) / float(r_blend), 0.0, 1.0)
    w_p = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)

    w_full = np.asarray(Image.fromarray(w_p, mode="F").resize((W_im, H_im), Image.BILINEAR), dtype=np.float32)
    active = w_full > 1e-4
    if not np.any(active):
        return cutout_rgba, info
    ays, axs = np.nonzero(active)
    # Only resample the active head+neck bounding box (leaves chest/arms/legs bit-exact!)
    by0 = max(0, int(ays.min()) - 2)
    by1 = min(H_im, int(ays.max()) + 3)
    bx0 = max(0, int(axs.min()) - 2)
    bx1 = min(W_im, int(axs.max()) + 3)

    arr = np.asarray(cutout_rgba, dtype=np.float32)
    out = arr.copy()
    w_sub = w_full[by0:by1, bx0:bx1]
    gy, gx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    src_y = gy - w_sub * np.float32(dy_full)
    src_x = gx - w_sub * np.float32(dx_full)
    coords = np.stack([src_y, src_x], axis=0)

    # Premultiplied alpha warp prevents dark fringe halos along hair edges
    a_norm = arr[..., 3] / 255.0
    pm_r = arr[..., 0] * a_norm
    pm_g = arr[..., 1] * a_norm
    pm_b = arr[..., 2] * a_norm
    wa = np.clip(map_coordinates(arr[..., 3], coords, order=1, mode="constant", cval=0.0), 0.0, 255.0)
    wr = map_coordinates(pm_r, coords, order=1, mode="constant", cval=0.0)
    wg = map_coordinates(pm_g, coords, order=1, mode="constant", cval=0.0)
    wb = map_coordinates(pm_b, coords, order=1, mode="constant", cval=0.0)
    denom = np.maximum(wa / 255.0, 1e-4)
    vis = wa > 0.5
    out[by0:by1, bx0:bx1, 0] = np.where(vis, np.clip(wr / denom, 0.0, 255.0), 0.0)
    out[by0:by1, bx0:bx1, 1] = np.where(vis, np.clip(wg / denom, 0.0, 255.0), 0.0)
    out[by0:by1, bx0:bx1, 2] = np.where(vis, np.clip(wb / denom, 0.0, 255.0), 0.0)
    out[by0:by1, bx0:bx1, 3] = wa

    return Image.fromarray(np.rint(out).clip(0, 255).astype(np.uint8), "RGBA"), info


class OrbitVDTMProxy:
    """Aligned & Laplacian-skinned proxy mesh paired with an unbaked 24-angle H3 orbit painting bank."""

    def __init__(
        self,
        bank_dir: Path,
        proxy_glb: Path,
        *,
        view_step: int = 1,
        tex_res: int = 512,
        depth_res: int = 256,
        cache_align: Path | None = None,
        cloth_config: Any = None,
        register_head: bool = True,
    ):
        self.bank_dir = bank_dir
        self.manifest = json.loads((bank_dir / "manifest.json").read_text())
        self.guide_dir = Path(self.manifest["guide_dir"])
        if not (self.guide_dir / "cameras.json").exists():
            # The manifest records where the guide was when the bank was cut. A character folder
            # that has been moved or cloned elsewhere still has its own guide beside its bank.
            self.guide_dir = bank_dir.parent / "guide"
        cam_doc = json.loads((self.guide_dir / "cameras.json").read_text())
        self.cam_by_f = {int(c["frame"]): c for c in cam_doc["cameras"]}
        self.rest_joints = {k: np.array(v, dtype=np.float64) for k, v in self.manifest["joints_m"].items()}
        self.pitch_deg = float(self.manifest["pitch_deg"])
        self.target = np.array(self.manifest["target"], dtype=np.float64)
        self.ortho_scale = float(self.manifest["ortho_scale"])
        from .orbit_vdtm_rig import get_rig, rig_id_for_proxy

        self.rig = get_rig(rig_id_for_proxy(self.manifest, proxy_glb))
        if hasattr(self.rig, "complete_joints"):
            # A bank drawn on an earlier mannequin of this rig may lack joints the rig now has.
            self.rest_joints = self.rig.complete_joints(self.rest_joints)

        # Check for canonical parametric proxy metadata (`parametric_parts.json` beside `proxy.glb`).
        # Parametric proxies are generated natively in canonical mannequin coordinates with exact
        # per-triangle semantic part tags (`0=body, 1=head, 2=hand_r, 3=hand_l`), canonical joints,
        # and analytic sockets — bypassing alignment drift, joint chasing, and wrist slicing!
        parts_path = proxy_glb.parent / "parametric_parts.json"
        self.parametric_parts: dict[str, Any] | None = (
            json.loads(parts_path.read_text()) if parts_path.is_file() else None
        )
        self.parametric_tri_part_ids: np.ndarray | None = None
        self.parametric_sockets: list[dict[str, Any]] | None = None
        self.parametric_sliders: dict[str, float] | None = None
        self.parametric_backend: str | None = (
            str(self.parametric_parts.get("backend") or "") if self.parametric_parts is not None else None
        )
        self.unified_body: bool = bool(
            self.parametric_parts is not None
            and (self.parametric_parts.get("unified_body") or self.parametric_backend == "rusty-human")
        )

        # Load or align proxy mesh
        if self.parametric_parts is not None:
            if cache_align is not None and cache_align.exists():
                dat = np.load(cache_align)
                self.V_rest = dat["verts"].astype(np.float64)
                self.F = dat["faces"].astype(np.int32)
                self.align_info = json.loads(cache_align.with_suffix(".json").read_text()) if cache_align.with_suffix(".json").exists() else {"mode": "parametric", "scale": 1.0}
            else:
                self.V_rest, self.F = load_glb_trimesh(proxy_glb, weld_tol=0.0)
                # Measure current multi-view silhouette IoU against the bank without moving the mesh
                from .parametric_proxy import rasterize_silhouette_mask
                ious = []
                for f_idx in self.manifest["facing_frames"].values():
                    cam_f = self.cam_by_f[int(f_idx)]
                    im_f = Image.open(bank_dir / "cutouts" / f"f{int(f_idx):02d}.png").convert("RGBA").resize((144, 144), Image.BILINEAR)
                    tgt_m = np.asarray(im_f, dtype=np.uint8)[..., 3] >= 128
                    prd_m = rasterize_silhouette_mask(self.V_rest, self.F, cam_f, 144)
                    inter = int(np.count_nonzero(prd_m & tgt_m))
                    union = int(np.count_nonzero(prd_m | tgt_m))
                    ious.append(inter / max(union, 1))
                mean_iou = round(float(np.mean(ious)), 4) if ious else 0.0
                self.align_info = {
                    "mode": "parametric",
                    "scale": 1.0,
                    "yaw_deg": 0.0,
                    "translation": [0.0, 0.0, 0.0],
                    "drift_mm": 0.0,
                    "mean_iou": mean_iou,
                }
                if cache_align is not None:
                    cache_align.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(cache_align, verts=self.V_rest.astype(np.float32), faces=self.F.astype(np.int32))
                    cache_align.with_suffix(".json").write_text(json.dumps(self.align_info, indent=2) + "\n")
            raw_pids = self.parametric_parts.get("tri_part_ids")
            if isinstance(raw_pids, list) and len(raw_pids) == len(self.F):
                self.parametric_tri_part_ids = np.asarray(raw_pids, dtype=np.int32)
            self.parametric_sockets = self.parametric_parts.get("sockets")
            self.parametric_sliders = self.parametric_parts.get("sliders")
        elif cache_align is not None and cache_align.exists():
            dat = np.load(cache_align)
            self.V_rest = dat["verts"].astype(np.float64)
            self.F = dat["faces"].astype(np.int32)
            self.align_info = json.loads(cache_align.with_suffix(".json").read_text()) if cache_align.with_suffix(".json").exists() else {}
        else:
            V_raw, F_raw = load_glb_trimesh(proxy_glb)
            self.V_rest, self.align_info = align_proxy_to_orbit(
                V_raw, F_raw, bank_dir, self.cam_by_f, self.manifest["facing_frames"],
                height_m=self.rig.align_height(self.rest_joints),
            )
            self.F = F_raw
            if cache_align is not None:
                cache_align.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache_align, verts=self.V_rest.astype(np.float32), faces=self.F.astype(np.int32))
                cache_align.with_suffix(".json").write_text(json.dumps(self.align_info, indent=2) + "\n")

        # Fit rest joints onto the actual aligned mesh anatomy (e.g., real neck, shoulders, wrists,
        # and boot tips) before skinning, and honor any explicit per-character `joints_override.json`.
        # Parametric proxies already sit on exact canonical joints — zero joint chasing!
        guide_joints = {k: v.copy() for k, v in self.rest_joints.items()}
        if self.parametric_parts is not None and isinstance(self.parametric_parts.get("joints"), dict):
            for k, v in self.parametric_parts["joints"].items():
                if k in self.rest_joints and isinstance(v, (list, tuple)) and len(v) == 3:
                    self.rest_joints[k] = np.array(v, dtype=np.float64)
        elif hasattr(self.rig, "fit_joints"):
            self.rest_joints = self.rig.fit_joints(self.V_rest, self.rest_joints)
        override_path = proxy_glb.parent / "joints_override.json"
        if override_path.is_file():
            ov = json.loads(override_path.read_text())
            ov_map = ov.get("joints", ov) if isinstance(ov, dict) else {}
            for k, v in ov_map.items():
                if k in self.rest_joints and isinstance(v, (list, tuple)) and len(v) == 3:
                    self.rest_joints[k] = np.array(v, dtype=np.float64)
        if cache_align is not None:
            fitted_doc = {
                "rig": self.rig.id,
                "joints": {k: [round(float(x), 4) for x in v] for k, v in self.rest_joints.items()},
                "deltas_cm": {
                    k: [round(float((self.rest_joints[k][i] - guide_joints[k][i]) * 100.0), 2) for i in range(3)]
                    for k in self.rest_joints if k in guide_joints
                },
            }
            (cache_align.parent / "fitted_joints.json").write_text(json.dumps(fitted_doc, indent=2) + "\n")

        self.N_rest = compute_vertex_normals(self.V_rest, self.F)
        base_bids, base_bw = self.rig.skin_weights(self.V_rest, self.F, self.rest_joints)

        # Tier 1-2 per-asset conservative cloth & hair masks + variable cloth bone chains (#11337)
        from .orbit_cloth import build_cloth_rig, load_cloth_config

        char_dir = bank_dir.parent.parent if bank_dir.parent.name == ORBIT_DIR else None
        cloth_pieces = (
            load_cloth_config(char_dir, cloth_config)
            if self.rig.id in ("humanoid", "winged_biped")
            else []
        )
        self.cloth_rig, self.bone_ids, self.bone_w = build_cloth_rig(
            self.V_rest,
            self.F,
            self.rest_joints,
            tuple(self.rig.bones),
            tuple(self.rig.parents),
            self.rig.rest_pivots(self.rest_joints),
            base_bids,
            base_bw,
            cloth_pieces,
        )
        self.bone_names: tuple[str, ...] = self.cloth_rig.bone_names
        self.bone_parents: tuple[int, ...] = self.cloth_rig.bone_parents
        self.rest_pivots: np.ndarray = self.cloth_rig.rest_pivots
        self.cloth_looseness: np.ndarray = self.cloth_rig.looseness
        self.cloth_masks: dict[str, np.ndarray] = self.cloth_rig.piece_masks

        # Bone-region triangle masks (`head` vs `body`) for modular shared-guide VDTM swaps.
        # Parametric proxies carry exact per-triangle semantic part labels (`0=body, 1=head, 2=hand_r, 3=hand_l`).
        if self.parametric_tri_part_ids is not None:
            pids = self.parametric_tri_part_ids
            self.head_tri_mask = (pids == 1)
            self.body_tri_mask = (pids != 1)
            # Keep hand vertices free of hip/thigh/torso bone bleed.
            # On watertight `unified_body` (rusty-human) meshes, preserve smooth forearm/upperarm weights
            # across the wrist rather than slamming a hard step that can pinch the wrist ring.
            b_to_i = {str(b): i for i, b in enumerate(self.bone_names)}
            for part_code, fore_name, upper_name in ((2, "forearm_r", "upperarm_r"), (3, "forearm_l", "upperarm_l")):
                if fore_name in b_to_i:
                    h_tris = self.F[pids == part_code]
                    if len(h_tris) > 0:
                        h_vids = np.unique(h_tris)
                        fi = b_to_i[fore_name]
                        if self.unified_body and upper_name in b_to_i:
                            ui = b_to_i[upper_name]
                            bids_h = self.bone_ids[h_vids]
                            bw_h = self.bone_w[h_vids]
                            keep = (bids_h == fi) | (bids_h == ui)
                            bw_h = np.where(keep, bw_h, 0.0)
                            s = bw_h.sum(axis=1, keepdims=True)
                            zero_m = (s[:, 0] <= 1e-6)
                            if np.any(zero_m):
                                bids_h[zero_m] = 0
                                bids_h[zero_m, 0] = fi
                                bw_h[zero_m] = 0.0
                                bw_h[zero_m, 0] = 1.0
                                s[zero_m] = 1.0
                            self.bone_ids[h_vids] = bids_h
                            self.bone_w[h_vids] = bw_h / s
                        else:
                            self.bone_ids[h_vids] = 0
                            self.bone_ids[h_vids, 0] = fi
                            self.bone_w[h_vids] = 0.0
                            self.bone_w[h_vids, 0] = 1.0
        else:
            self.head_tri_mask, self.body_tri_mask = self.rig.head_split(self.V_rest, self.F, self.bone_ids, self.rest_joints)

        # Load unbaked H3 orbit cutouts (default all 24 sampled angles, scaled to `tex_res` for fast crisp sampling)
        sample_fs = self.manifest["sample_frames"][::max(1, view_step)]
        self.view_frames: list[int] = [int(f) for f in sample_fs]
        self.view_cams: list[dict[str, Any]] = [self.cam_by_f[f] for f in self.view_frames]
        self.view_dirs = np.stack([np.asarray(c["v_to_cam"], dtype=np.float64) for c in self.view_cams], axis=0)
        self.view_locs = np.stack([np.asarray(c["location"], dtype=np.float64) for c in self.view_cams], axis=0)
        self.view_tgts = np.stack([np.asarray(c["target"], dtype=np.float64) for c in self.view_cams], axis=0)
        self.view_rights = np.stack([np.asarray(c["right"], dtype=np.float64) for c in self.view_cams], axis=0)
        self.view_ups = np.stack([np.asarray(c["up"], dtype=np.float64) for c in self.view_cams], axis=0)
        self.view_orthos = np.array([float(c["ortho_scale"]) for c in self.view_cams], dtype=np.float64)

        self.tex_res = int(tex_res)
        self.depth_res = int(depth_res)
        self.view_rgba: list[np.ndarray] = []
        self.view_zbuf: list[np.ndarray] = []
        # The same depth with each part's spread over what is behind it; what occlusion is tested against.
        self.view_zocc: list[np.ndarray] = []
        self.view_rgb_filled: list[np.ndarray] = []
        margin_covers: list[np.ndarray] = []
        # The proxy's body part under each depth texel of each view, -1 where there is none.
        self.view_part: list[np.ndarray] = []
        tri_part = self._vertex_parts()[self.F[:, 0]]
        head_part = next(i for i, members in enumerate(self.rig.regions.values()) if self.rig.head_bone in members)
        self.head_part: int = head_part
        self.head_shifts: list[dict[str, float]] = []

        from scipy.ndimage import distance_transform_edt

        for f, cam in zip(self.view_frames, self.view_cams):
            im = Image.open(bank_dir / "cutouts" / f"f{f:02d}.png").convert("RGBA")
            # Precompute rest-pose depth map & body-part map first so per-view head registration
            # can lock any drifting orbit head straight onto the rigid 3D proxy head silhouette.
            zb, tri, _ = rasterize_gbuffer(self.V_rest, self.F, cam, self.depth_res, cull_backface=True)
            self.view_zbuf.append(zb)
            part = np.where(tri >= 0, tri_part[np.maximum(tri, 0)], -1).astype(np.int16)
            self.view_part.append(part)
            if register_head:
                im, shift_info = register_cutout_head(im, part, head_part)
            else:
                shift_info = {"dx": 0.0, "dy": 0.0, "iou_before": 0.0, "iou_after": 0.0, "applied": 0.0}
            self.head_shifts.append(shift_info)
            if im.width != self.tex_res:
                im = im.resize((self.tex_res, self.tex_res), Image.LANCZOS)
            arr = np.asarray(im, dtype=np.float32)
            self.view_rgba.append(arr)
            # Inpaint interior opaque paint into edge margin so grazing proxy contours pull clean armor/bone color
            spread_px = int(round(OCCLUDER_SPREAD_M / float(cam["ortho_scale"]) * self.depth_res))
            self.view_zocc.append(_spread_occluders(zb, part, spread_px, skip=(head_part,)))
            to_depth = np.clip(np.round(np.linspace(0, self.depth_res - 1, self.tex_res)).astype(np.int32), 0, self.depth_res - 1)
            grid = np.ix_(to_depth, to_depth)
            filled, covers = _carry_paint_outward(arr, 10.0, zb[grid], part[grid])
            self.view_rgb_filled.append(filled)
            margin_covers.append(covers > 0.0)

        self.view_rgb_stack = np.stack(self.view_rgb_filled, axis=0)  # (C, H, W, 3)
        self.view_alpha_stack = np.stack([a[..., 3] / 255.0 for a in self.view_rgba], axis=0)  # (C, H, W)
        self.view_z_stack = np.stack(self.view_zocc, axis=0)  # (C, D, D)
        # Where a painting's carried-out edge colour may stand in for paint (C, H, W).
        self.view_margin_stack = np.stack(margin_covers, axis=0)
        # If a calibrated straight-on neutral portrait exists (`face_cells/00_neutral.png` + `face_calib.json`),
        # feed it into the fallback solver so unseen under-chin / upper-throat vertices sample real eye-level
        # skin & jaw-shadow paint instead of falling back to a flat diffused patch.
        fwd_face_rgb: np.ndarray | None = None
        fwd_face_calib: dict[str, Any] | None = None
        vdir_local = proxy_glb.parent
        neu_face_p = vdir_local / "face_cells" / "00_neutral.png"
        calib_face_p = vdir_local / "face_calib.json"
        if neu_face_p.is_file() and calib_face_p.is_file():
            try:
                fwd_face_rgb = np.asarray(Image.open(neu_face_p).convert("RGB"), dtype=np.float64)
                fwd_face_calib = json.loads(calib_face_p.read_text())
            except Exception:
                fwd_face_rgb, fwd_face_calib = None, None

        self.fallback_rgb = compute_vertex_fallback_colors(
            self.V_rest,
            self.N_rest,
            self.F,
            self.bone_ids,
            self.view_dirs,
            self.view_locs,
            self.view_tgts,
            self.view_rights,
            self.view_ups,
            self.view_orthos,
            self.view_rgb_stack,
            self.view_alpha_stack,
            self.view_z_stack,
            forward_face_rgb=fwd_face_rgb,
            forward_face_calib=fwd_face_calib,
        )

    def bone_dual_quats(
        self,
        pose_state: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute hierarchy-aligned bone dual quaternions `(qr, qd)` including any active cloth chains."""
        if not self.cloth_rig.has_cloth:
            return self.rig.bone_dual_quats(self.rest_joints, pose_state)
        from .orbit_cloth import extend_bone_transforms_with_cloth
        from .orbit_vdtm_rig import rigid_to_dual_quats

        j_pose, part_R, _ = pose_state
        R_body, t_body = _bone_transforms_from_pose(self.rest_joints, j_pose, part_R)
        R_all, t_all = extend_bone_transforms_with_cloth(R_body, t_body, self.cloth_rig)
        return rigid_to_dual_quats(R_all, t_all, self.bone_parents)

    def clip_bone_dual_quats(
        self,
        pose_list: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]],
        *,
        looping: bool = True,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Evaluate a full clip of bone dual quaternions with damped cloth follow-through."""
        if not self.cloth_rig.has_cloth:
            return [self.rig.bone_dual_quats(self.rest_joints, ps) for ps in pose_list]
        from .orbit_cloth import extend_bone_transforms_with_cloth, smooth_cloth_clip_transforms
        from .orbit_vdtm_rig import rigid_to_dual_quats

        R_seq = []
        t_seq = []
        for ps in pose_list:
            R_body, t_body = _bone_transforms_from_pose(self.rest_joints, ps[0], ps[1])
            R_all, t_all = extend_bone_transforms_with_cloth(R_body, t_body, self.cloth_rig)
            R_seq.append(R_all)
            t_seq.append(t_all)
        R_arr = np.stack(R_seq, axis=0)
        t_arr = np.stack(t_seq, axis=0)
        R_arr, t_arr = smooth_cloth_clip_transforms(R_arr, t_arr, self.cloth_rig, looping=looping)
        return [rigid_to_dual_quats(R_arr[i], t_arr[i], self.bone_parents) for i in range(len(pose_list))]

    def skin_pose(
        self,
        pose_state: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply volume-preserving variable-bone Dual Quaternion Skinning (DQS) -> `(V_live_Nx3, R_vert_Nx3x3)`."""
        qr_b, qd_b = self.bone_dual_quats(pose_state)

        # Blend hierarchy-aligned dual quaternions smoothly across the mesh (no discontinuous per-vertex sign flip)
        qr_sum = np.zeros((len(self.V_rest), 4), dtype=np.float64)
        qd_sum = np.zeros((len(self.V_rest), 4), dtype=np.float64)
        for k in range(self.bone_ids.shape[1]):
            bi = self.bone_ids[:, k]
            w = self.bone_w[:, k : k + 1].astype(np.float64)
            qr_sum += w * qr_b[bi]
            qd_sum += w * qd_b[bi]

        qlen = np.maximum(np.linalg.norm(qr_sum, axis=1, keepdims=True), 1e-12)
        qr = qr_sum / qlen
        qd = qd_sum / qlen

        # Apply rigid unit dual quaternion: p' = R(qr) p + 2 * (w*a - dw*r + r x a)
        qw = qr[:, 0:1]
        qv = qr[:, 1:4]
        dw = qd[:, 0:1]
        dv = qd[:, 1:4]
        V_rot = self.V_rest + 2.0 * np.cross(qv, np.cross(qv, self.V_rest) + qw * self.V_rest)
        t_v = 2.0 * (qw * dv - dw * qv + np.cross(qv, dv))
        V_live = V_rot + t_v
        R_vert = _quats_to_mats(qr)
        return V_live, R_vert

    def _shade_vdtm_pixels(
        self,
        fg_ys: np.ndarray,
        fg_xs: np.ndarray,
        t_hit: np.ndarray,
        bary: np.ndarray,
        F_sub: np.ndarray,
        R_vert: np.ndarray,
        v_to_cam: np.ndarray,
        sharpness: float,
        head_sharpness: float = HEAD_SHARPNESS,
        lock_body: bool = False,
    ) -> np.ndarray:
        """Evaluate Bone-Local VDTM RGB `(P, 3)` float32 for hit fragments `(fg_ys, fg_xs)`.

        The body blends its two best paintings. The head takes the one painting nearest the camera
        (`head_sharpness`, 0 to shade it like the body), as the GPU shaders do; `lock_body` gives
        the whole figure that rule."""
        w0 = bary[fg_ys, fg_xs, 0:1].astype(np.float64)
        w1 = bary[fg_ys, fg_xs, 1:2].astype(np.float64)
        w2 = bary[fg_ys, fg_xs, 2:3].astype(np.float64)
        i0, i1, i2 = F_sub[t_hit, 0], F_sub[t_hit, 1], F_sub[t_hit, 2]

        p_rest = w0 * self.V_rest[i0] + w1 * self.V_rest[i1] + w2 * self.V_rest[i2]
        n_rest = w0 * self.N_rest[i0] + w1 * self.N_rest[i1] + w2 * self.N_rest[i2]
        n_rest /= np.maximum(np.linalg.norm(n_rest, axis=1, keepdims=True), 1e-8)

        d_v = np.einsum("nji,j->ni", R_vert, v_to_cam)
        d_local = w0 * d_v[i0] + w1 * d_v[i1] + w2 * d_v[i2]
        d_local /= np.maximum(np.linalg.norm(d_local, axis=1, keepdims=True), 1e-8)

        align = np.maximum(0.0, d_local @ self.view_dirs.T)
        facing = np.maximum(0.0, n_rest @ self.view_dirs.T)

        loc_r = np.einsum("ci,ci->c", self.view_locs, self.view_rights)
        loc_u = np.einsum("ci,ci->c", self.view_locs, self.view_ups)
        tgt_d = np.einsum("ci,ci->c", self.view_tgts, self.view_dirs)

        u_norm = ((p_rest @ self.view_rights.T) - loc_r[None, :]) / self.view_orthos[None, :] + 0.5
        v_norm = 0.5 - ((p_rest @ self.view_ups.T) - loc_u[None, :]) / self.view_orthos[None, :]
        z_proj = (p_rest @ self.view_dirs.T) - tgt_d[None, :]

        n_p = len(fg_ys)
        n_c = len(self.view_frames)
        c_grid = np.broadcast_to(np.arange(n_c, dtype=np.int32)[None, :], (n_p, n_c))

        du = np.clip(np.round(u_norm * (self.depth_res - 1)).astype(np.int32), 0, self.depth_res - 1)
        dv = np.clip(np.round(v_norm * (self.depth_res - 1)).astype(np.int32), 0, self.depth_res - 1)
        z_ref = self.view_z_stack[c_grid, dv, du]
        unoccluded = z_proj >= (z_ref - 0.045)

        tu = np.clip(np.round(u_norm * (self.tex_res - 1)).astype(np.int32), 0, self.tex_res - 1)
        tv = np.clip(np.round(v_norm * (self.tex_res - 1)).astype(np.int32), 0, self.tex_res - 1)
        a_hit = self.view_alpha_stack[c_grid, tv, tu]
        in_paint = a_hit > 0.25

        vis_mult = np.where(unoccluded & in_paint, 1.0, np.where(in_paint, 1e-4, 1e-6))
        score = (align ** sharpness) * ((facing + 0.08) ** 1.2) * vis_mult

        top2 = np.argpartition(-score, kth=min(2, n_c - 1), axis=1)[:, :2]
        s0 = np.take_along_axis(score, top2[:, 0:1], axis=1).ravel()
        s1 = np.take_along_axis(score, top2[:, 1:2], axis=1).ravel()
        swap = s1 > s0
        c1 = np.where(swap, top2[:, 1], top2[:, 0])
        c2 = np.where(swap, top2[:, 0], top2[:, 1])
        sc1 = np.where(swap, s1, s0)
        sc2 = np.where(swap, s0, s1)

        w_sum = np.maximum(sc1 + sc2, 1e-12)
        w1_c = sc1 / w_sum
        w1_c = np.where(w1_c > 0.80, 1.0, w1_c).astype(np.float32)
        w2_c = (1.0 - w1_c).astype(np.float32)

        p_idx = np.arange(n_p, dtype=np.int32)

        def sample_bilinear(c_arr: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
            pi = p_idx if idx is None else idx
            fx = np.clip(u_norm[pi, c_arr] * (self.tex_res - 1), 0.0, self.tex_res - 1.001)
            fy = np.clip(v_norm[pi, c_arr] * (self.tex_res - 1), 0.0, self.tex_res - 1.001)
            x0_i = fx.astype(np.int32)
            y0_i = fy.astype(np.int32)
            dx = (fx - x0_i)[:, None].astype(np.float32)
            dy = (fy - y0_i)[:, None].astype(np.float32)
            c00 = self.view_rgb_stack[c_arr, y0_i, x0_i]
            c10 = self.view_rgb_stack[c_arr, y0_i, x0_i + 1]
            c01 = self.view_rgb_stack[c_arr, y0_i + 1, x0_i]
            c11 = self.view_rgb_stack[c_arr, y0_i + 1, x0_i + 1]
            return (
                c00 * (1.0 - dx) * (1.0 - dy)
                + c10 * dx * (1.0 - dy)
                + c01 * (1.0 - dx) * dy
                + c11 * dx * dy
            )

        vdtm_rgb = sample_bilinear(c1) * w1_c[:, None] + sample_bilinear(c2) * w2_c[:, None]

        # A face cannot take a mix of paintings: they disagree on its small features, and a mix
        # ghosts them; ranking by the surface's own facing also lets each cheek choose a different
        # painting. So the head ranks paintings by camera alignment alone, the same for every
        # pixel, and takes the nearest whole, fading to the next only within about half a degree
        # of the midpoint between two. Log scores, so the high sharpness cannot underflow.
        if head_sharpness > 0.0:
            head_w = self._head_vertex_weight()
            hw = (w0[:, 0] * head_w[i0] + w1[:, 0] * head_w[i1] + w2[:, 0] * head_w[i2])
            head_mask = np.ones(len(hw), dtype=np.float32) if lock_body else _smoothstep_np(0.25, 0.75, hw).astype(np.float32)
            h_idx = np.nonzero(head_mask > 0.0)[0]
            if len(h_idx) > 0:
                # A painting that cannot show a pixel (hidden there, or outside its figure) must lose
                # to any that can, however far round: the penalty outweighs the sharpness term.
                # One exception: just past its own outline, on the same part, a painting's edge colour
                # has been carried outward. Taking that beats handing a sliver of surface to the edge
                # of a neighbouring painting, which is what left stair-steps along the shoulders.
                in_margin = self.view_margin_stack[c_grid[h_idx], tv[h_idx], tu[h_idx]] & ~in_paint[h_idx] & unoccluded[h_idx]
                cannot_show = np.where(
                    unoccluded[h_idx] & in_paint[h_idx], 0.0,
                    np.where(in_margin, PAINT_MARGIN_PENALTY, np.where(in_paint[h_idx], -1.0e4, -2.0e4)),
                )
                h_log = head_sharpness * np.log(np.maximum(align[h_idx], 1e-4)) + cannot_show
                h_top = np.argpartition(-h_log, kth=min(2, n_c - 1), axis=1)[:, :2]
                l_a = np.take_along_axis(h_log, h_top[:, 0:1], axis=1).ravel()
                l_b = np.take_along_axis(h_log, h_top[:, 1:2], axis=1).ravel()
                h_swap = l_b > l_a
                hc1 = np.where(h_swap, h_top[:, 1], h_top[:, 0])
                hc2 = np.where(h_swap, h_top[:, 0], h_top[:, 1])
                hw1 = 1.0 / (1.0 + np.exp(-np.abs(l_a - l_b)))
                hw1 = (hw1 + (1.0 - hw1) * _smoothstep_np(0.72, 0.94, hw1)).astype(np.float32)
                head_rgb = sample_bilinear(hc1, h_idx) * hw1[:, None] + sample_bilinear(hc2, h_idx) * (1.0 - hw1)[:, None]
                hm = head_mask[h_idx, None]
                vdtm_rgb[h_idx] = vdtm_rgb[h_idx] * (1.0 - hm) + head_rgb * hm

        # Two-stage soft fallback (#11335):
        # 1) Foreshortened limbs (align -> 0) glide smoothly into top-2 unoccluded normal-aligned paintings.
        # 2) Truly unseen surfaces (armpits, inner thighs, flanks) glide into baked per-vertex fallback RGB.
        valid_mask = unoccluded & in_paint
        best_valid = np.where(valid_mask, align * _smoothstep_np(0.0, 0.12, facing), 0.0).max(axis=1)
        view_trust = _smoothstep_np(0.10, 0.35, best_valid).astype(np.float32)
        fb_idx = np.nonzero(view_trust < 0.999)[0]
        if len(fb_idx) == 0:
            return vdtm_rgb

        vm_s = valid_mask[fb_idx]
        fac_s = facing[fb_idx]
        best_n_facing = np.where(vm_s, fac_s, 0.0).max(axis=1)
        surf_trust = _smoothstep_np(0.02, 0.16, best_n_facing).astype(np.float32)

        n_score = np.where(vm_s, (fac_s + 0.05) ** 4.0, 0.0)
        ntop2 = np.argpartition(-n_score, kth=min(2, n_c - 1), axis=1)[:, :2]
        ns0 = np.take_along_axis(n_score, ntop2[:, 0:1], axis=1).ravel()
        ns1 = np.take_along_axis(n_score, ntop2[:, 1:2], axis=1).ravel()
        nswap = ns1 > ns0
        nc1 = np.where(nswap, ntop2[:, 1], ntop2[:, 0])
        nc2 = np.where(nswap, ntop2[:, 0], ntop2[:, 1])
        nsc1 = np.where(nswap, ns1, ns0)
        nsc2 = np.where(nswap, ns0, ns1)
        nw1 = (nsc1 / np.maximum(nsc1 + nsc2, 1e-12)).astype(np.float32)
        normal_rgb = (
            sample_bilinear(nc1, fb_idx) * nw1[:, None]
            + sample_bilinear(nc2, fb_idx) * (1.0 - nw1)[:, None]
        )

        fb_rgb = (
            w0[fb_idx] * self.fallback_rgb[i0[fb_idx]]
            + w1[fb_idx] * self.fallback_rgb[i1[fb_idx]]
            + w2[fb_idx] * self.fallback_rgb[i2[fb_idx]]
        ).astype(np.float32)
        base_unseen = fb_rgb * (1.0 - surf_trust)[:, None] + normal_rgb * surf_trust[:, None]
        vt_s = view_trust[fb_idx, None]
        vdtm_rgb[fb_idx] = base_unseen * (1.0 - vt_s) + vdtm_rgb[fb_idx] * vt_s
        return vdtm_rgb

    def _vertex_parts(self) -> np.ndarray:
        """Each vertex's body part (an index into the rig's regions) from its strongest bone, `(N,)`.
        A bone the rig does not list, such as a cloth bone, takes its nearest listed ancestor's part."""
        names = list(self.bone_names)
        part_of = {b: i for i, members in enumerate(self.rig.regions.values()) for b in members}
        bone_part = np.zeros(len(names), dtype=np.int16)
        for bi, name in enumerate(names):
            walk = bi
            while names[walk] not in part_of and self.bone_parents[walk] >= 0:
                walk = self.bone_parents[walk]
            bone_part[bi] = part_of.get(names[walk], 0)
        return bone_part[self.bone_ids[:, 0]]

    def _head_vertex_weight(self) -> np.ndarray:
        """Each vertex's weight on the head bone, `(N,)` float64; the GPU's `head_weight`."""
        cached = getattr(self, "_head_w_cache", None)
        if cached is None or len(cached) != len(self.V_rest):
            head = list(self.bone_names).index(self.rig.head_bone)
            cached = np.where(self.bone_ids == head, self.bone_w, 0.0).sum(axis=1).astype(np.float64)
            self._head_w_cache = cached
        return cached

    def render_vdtm_frame(
        self,
        pose_state: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]],
        *,
        cam_az_deg: float = 0.0,
        pitch_deg: float | None = None,
        size: int = 320,
        ortho_pad: float = 1.18,
        weapon: tuple[Image.Image, tuple[float, float]] | None = None,
        head_proxy: OrbitVDTMProxy | None = None,
        sharpness: float = 10.0,
    ) -> tuple[Image.Image, tuple[float, float]]:
        """Render one crisp Bone-Local VDTM frame at `(cam_az_deg, pitch_deg)` with optional modular
        `head_proxy` swap and Z-buffered 3D `weapon`."""
        use_pitch = self.pitch_deg if pitch_deg is None else float(pitch_deg)
        cam = make_ortho_camera(cam_az_deg, use_pitch, self.target, self.ortho_scale * ortho_pad)
        v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)

        V_live, R_vert = self.skin_pose(pose_state)
        F_body = self.F[self.body_tri_mask] if head_proxy is not None else self.F
        zbuf, tri_id, bary = rasterize_gbuffer(V_live, F_body, cam, size, cull_backface=True)

        fg_ys, fg_xs = np.nonzero(tri_id >= 0)
        canvas_pm = np.zeros((size, size, 4), dtype=np.float32)

        if len(fg_ys) > 0:
            rgb = self._shade_vdtm_pixels(fg_ys, fg_xs, tri_id[fg_ys, fg_xs], bary, F_body, R_vert, v_to_cam, sharpness)
            canvas_pm[fg_ys, fg_xs, :3] = rgb
            canvas_pm[fg_ys, fg_xs, 3] = 255.0

        # Optional modular head/helmet proxy composited directly against the exact same 3D Z-buffer!
        if head_proxy is not None:
            V_head, R_head = head_proxy.skin_pose(pose_state)
            F_head = head_proxy.F[head_proxy.head_tri_mask]
            zbuf_h, tri_h, bary_h = rasterize_gbuffer(V_head, F_head, cam, size, cull_backface=True)
            win = (tri_h >= 0) & (zbuf_h >= (zbuf - 0.005))
            hy, hx = np.nonzero(win)
            if len(hy) > 0:
                rgb_h = head_proxy._shade_vdtm_pixels(hy, hx, tri_h[hy, hx], bary_h, F_head, R_head, v_to_cam, sharpness)
                canvas_pm[hy, hx, :3] = rgb_h
                canvas_pm[hy, hx, 3] = 255.0
                zbuf[hy, hx] = np.maximum(zbuf[hy, hx], zbuf_h[hy, hx])

        # Depth-aware 3D weapon compositing against the exact proxy mesh Z-buffer!
        if weapon is not None and self.rig.weapon_socket(pose_state) is not None:
            from .orbit_bake import _warp_weapon_pm

            sword_3d = pose_state[2]
            w_canvas = np.zeros((size, size, 4), dtype=np.float32)
            w_canvas = _warp_weapon_pm(w_canvas, weapon[0], weapon[1], sword_3d, cam, size)
            # Compute linear blade depth per pixel along grip -> tip ray for true Z-buffer occlusion
            grip = sword_3d["grip"]
            tip = grip + sword_3d["dir"] * sword_3d["len"]
            gx, gy, gz = project_point(grip, cam, size)
            tx, ty, tz = project_point(tip, cam, size)
            wy, wx = np.nonzero(w_canvas[..., 3] > 4.0)
            if len(wy) > 0:
                vx, vy_d = tx - gx, ty - gy
                v2 = max(vx * vx + vy_d * vy_d, 1e-4)
                t_b = np.clip(((wx - gx) * vx + (wy - gy) * vy_d) / v2, -0.25, 1.15)
                wz = gz + t_b * (tz - gz)
                # Slight bias near hilt so weapon cleanly seats in the fist
                w_front = wz >= (zbuf[wy, wx] - 0.035)
                # Behind mesh: draw weapon only where mesh is transparent
                w_behind = (~w_front) & (canvas_pm[wy, wx, 3] < 128.0)
                draw_m = w_front | w_behind
                if np.any(draw_m):
                    dy_m, dx_m = wy[draw_m], wx[draw_m]
                    src_pm = w_canvas[dy_m, dx_m]
                    sa = src_pm[:, 3:4] / 255.0
                    canvas_pm[dy_m, dx_m] = src_pm + canvas_pm[dy_m, dx_m] * (1.0 - sa)

        a = canvas_pm[..., 3:4]
        safe_a = np.where(a > 1e-3, a, 1.0)
        rgb_out = np.where(a > 1e-3, canvas_pm[..., :3] * (255.0 / safe_a), 0.0)
        out = np.concatenate([rgb_out, a], axis=-1).clip(0, 255).astype(np.uint8)

        fx, fy, _ = project_point(self.rig.ground_anchor(self.rest_joints), cam, size)
        return Image.fromarray(out, "RGBA"), (fx, fy)


def bake_vdtm_sheet(
    char_dir: Path,
    *,
    proxy_glb: Path | None = None,
    outfit_dir: Path | None = None,
    head_dir: Path | None = None,
    clip: str = "walk",
    facing: str = "all8",
    height: int = 160,
    pitch_deg: float | None = None,
    frames_count: int | None = None,
    fps: int | None = None,
    bank_dir: Path | None = None,
    weapon_path: Path | None = None,
    weapon_hand: str = "l",
    mocap_path: Path | None = None,
    mocap_clip: str | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Bake an 8-direction sprite sheet using 14-bone DQS Bone-Local VDTM (with optional modular
    `outfit_dir` body swap and `head_dir` head/helmet swap on shared-guide proxies)."""
    body_root = outfit_dir or char_dir
    b_dir = bank_dir if outfit_dir is None and bank_dir is not None else (body_root / ORBIT_DIR / "bank")
    vdir = body_root / ORBIT_DIR / VDTM_DIR
    p_glb = proxy_glb if outfit_dir is None and proxy_glb is not None else (vdir / "proxy.glb")
    if not p_glb.exists():
        raise FileNotFoundError(f"VDTM proxy mesh not found at {p_glb}; run `puppet-studio orbit vdtm-proxy` first.")

    proxy = OrbitVDTMProxy(b_dir, p_glb, cache_align=vdir / "aligned_mesh.npz")
    head_proxy: OrbitVDTMProxy | None = None
    eff_head_dir = head_dir or (char_dir if outfit_dir is not None else None)
    if eff_head_dir is not None and eff_head_dir.resolve() != body_root.resolve():
        h_vdir = eff_head_dir / ORBIT_DIR / VDTM_DIR
        h_glb = h_vdir / "proxy.glb"
        if not h_glb.exists():
            raise FileNotFoundError(f"Modular head VDTM proxy not found at {h_glb}; run `orbit vdtm-proxy` on {eff_head_dir}.")
        head_proxy = OrbitVDTMProxy(eff_head_dir / ORBIT_DIR / "bank", h_glb, cache_align=h_vdir / "aligned_mesh.npz")
    weapon = load_weapon_sprite(weapon_path) if weapon_path is not None else None
    rig = proxy.rig
    if mocap_path is None and clip not in rig.clips:
        raise ValueError(f"Unknown clip {clip!r} for the {rig.id} rig; expected one of {tuple(rig.clips)} or pass --mocap")
    if mocap_path is not None and rig.id == "quadruped":
        raise ValueError("Mocap retargeting is humanoid only; the quadruped rig plays its built-in clips.")

    mocap_poses = None
    if mocap_path is not None:
        from .orbit_mocap import load_mocap_clip

        mocap_poses, mfps, rmc = load_mocap_clip(
            mocap_path, proxy.rest_joints, clip_name=mocap_clip,
            frames_count=frames_count, fps=fps or 16, weapon_hand=weapon_hand,
        )
        n_frames = len(mocap_poses)
        use_fps = fps or mfps
        clip_label = clip if clip and clip != "walk" else rmc.lower().replace(" ", "_")
    else:
        cdef = rig.clips[clip]
        n_frames = frames_count or int(cdef["frames"])
        use_fps = fps or int(cdef["fps"])
        clip_label = clip

    if facing == "all8":
        facings_list = list(zip(FACING_NAMES, FACING_YAWS))
    elif facing in FACING_NAMES:
        i = FACING_NAMES.index(facing)
        facings_list = [(FACING_NAMES[i], FACING_YAWS[i])]
    else:
        raise ValueError(f"facing must be 'all8' or one of {FACING_NAMES}, not {facing!r}")

    render_sz = max(320, int(round(height * 2.0)))
    t0 = time.monotonic()
    raw_frames: list[tuple[str, int, Image.Image, tuple[float, float]]] = []
    for fname, az in facings_list:
        for fi in range(n_frames):
            if mocap_poses is not None:
                pstate = mocap_poses[fi]
            else:
                pstate = rig.sample_pose(proxy.rest_joints, clip, fi / float(n_frames), weapon_hand=weapon_hand)
            im, anc = proxy.render_vdtm_frame(
                pstate, cam_az_deg=az, pitch_deg=pitch_deg, size=render_sz, weapon=weapon, head_proxy=head_proxy,
            )
            raw_frames.append((fname, fi, im, anc))
    render_s = round(time.monotonic() - t0, 2)

    # Tight union bbox & pack uniform grid
    x0, y0, x1, y1 = render_sz, render_sz, 0, 0
    for _, _, im, _ in raw_frames:
        a = np.asarray(im)[..., 3] > 8
        if not np.any(a):
            continue
        ys, xs = np.nonzero(a)
        x0, y0 = min(x0, int(xs.min())), min(y0, int(ys.min()))
        x1, y1 = max(x1, int(xs.max()) + 1), max(y1, int(ys.max()) + 1)
    pad = 4
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(render_sz, x1 + pad), min(render_sz, y1 + pad)
    uw, uh = max(1, x1 - x0), max(1, y1 - y0)
    scale = height / float(uh)
    fw = max(1, int(round(uw * scale)))
    fh = height

    target_dir = out_dir or (char_dir / "baked" / f"vdtm_{clip_label}_{facing}")
    if target_dir.exists():
        shutil.rmtree(target_dir)
    (target_dir / "frames").mkdir(parents=True)

    cols = n_frames if facing == "all8" else min(8, len(raw_frames))
    rows = math.ceil(len(raw_frames) / cols)
    sheet = Image.new("RGBA", (cols * fw, rows * fh), (0, 0, 0, 0))
    m_frames: list[dict[str, Any]] = []
    per_facing_frames: dict[str, list[tuple[int, Image.Image, float, float]]] = {}
    is_loop = bool(rig.clips.get(clip, {}).get("loop", True)) if mocap_poses is None else False
    for idx, (fname, fi, im, (fx, fy)) in enumerate(raw_frames):
        crop = im.crop((x0, y0, x1, y1)).resize((fw, fh), Image.LANCZOS)
        crop.save(target_dir / "frames" / f"f_{idx:04d}.png")
        col, row = idx % cols, idx // cols
        sheet.alpha_composite(crop, (col * fw, row * fh))
        ax_n = round(max(0.0, min(1.0, ((fx - x0) * scale) / fw)), 5)
        ay_n = round(max(0.0, min(1.0, ((fy - y0) * scale) / fh)), 5)
        m_frames.append({
            "image": "sheet.png",
            "frame": {"x": col * fw, "y": row * fh, "w": fw, "h": fh},
            "spriteSourceSize": {"x": 0, "y": 0, "w": fw, "h": fh},
            "sourceSize": {"w": fw, "h": fh},
            "anchor": {"x": ax_n, "y": ay_n},
            "empty": False,
        })
        per_facing_frames.setdefault(fname, []).append((fi, crop, ax_n, ay_n))
    sheet.save(target_dir / "sheet.png")
    (target_dir / "sheet-manifest.json").write_text(json.dumps({
        "spec": "puppet-orbit-vdtm/1",
        "clip": clip_label,
        "facing": facing,
        "fps": use_fps,
        "loop": is_loop,
        "pitch_deg": proxy.pitch_deg if pitch_deg is None else float(pitch_deg),
        "frame_size": [fw, fh],
        "align": proxy.align_info,
        "render_seconds": render_s,
        "frames": m_frames,
    }, indent=2) + "\n")

    per_facing_dirs: list[str] = []
    if facing == "all8" and out_dir is None:
        for fname, items in per_facing_frames.items():
            fdir = char_dir / "baked" / f"vdtm_{clip_label}_{fname}"
            if fdir.exists():
                shutil.rmtree(fdir)
            fdir.mkdir(parents=True)
            f_cols = min(8, len(items))
            f_rows = math.ceil(len(items) / f_cols)
            f_sheet = Image.new("RGBA", (f_cols * fw, f_rows * fh), (0, 0, 0, 0))
            f_frames: list[dict[str, Any]] = []
            for j, (_, cropped, ax_n, ay_n) in enumerate(items):
                c, r = j % f_cols, j // f_cols
                f_sheet.alpha_composite(cropped, (c * fw, r * fh))
                f_frames.append({
                    "image": "sheet.png",
                    "frame": {"x": c * fw, "y": r * fh, "w": fw, "h": fh},
                    "spriteSourceSize": {"x": 0, "y": 0, "w": fw, "h": fh},
                    "sourceSize": {"w": fw, "h": fh},
                    "anchor": {"x": ax_n, "y": ay_n},
                    "empty": False,
                })
            f_sheet.save(fdir / "sheet.png")
            (fdir / "sheet-manifest.json").write_text(json.dumps({
                "spec": "puppet-orbit-vdtm/1",
                "clip": f"vdtm_{clip_label}_{fname}",
                "fps": use_fps,
                "loop": is_loop,
                "frame_size": [fw, fh],
                "frames": f_frames,
            }, indent=2) + "\n")
            per_facing_dirs.append(str(fdir))

    return {
        "status": "ok",
        "out_dir": str(target_dir),
        "sheet": str(target_dir / "sheet.png"),
        "frame_size": [fw, fh],
        "frame_count": len(raw_frames),
        "align_iou": proxy.align_info.get("mean_iou"),
        "render_seconds": render_s,
        "per_facing_dirs": per_facing_dirs,
    }


# --- Step 5: Compact Binary `.rvdtm` Runtime Exporter & GPU Baker (#11312) -------------------

def _quantize_weights_u8(weights: np.ndarray) -> np.ndarray:
    """Quantize `(N, 4)` float skin weights summing to 1.0 into `uint8` summing strictly to 255."""
    scaled = np.clip(weights, 0.0, 1.0) * 255.0
    base = np.floor(scaled).astype(np.int32)
    rem = 255 - base.sum(axis=1)
    frac = scaled - base
    order = np.argsort(-frac, axis=1)
    out = base.copy()
    n = len(weights)
    for k in range(4):
        need = rem > k
        if np.any(need):
            rows = np.nonzero(need)[0]
            cols = order[rows, k]
            out[rows, cols] += 1
    return np.clip(out, 0, 255).astype(np.uint8)


def _choose_vram_tex_dims(
    u_span: float,
    v_span: float,
    num_views: int,
    geom_bytes: int,
    *,
    max_tex_dim: int = 256,
    max_vram_bytes: int = int(4.65 * 1024 * 1024),
) -> tuple[int, int, int, int]:
    """Pick multiples-of-8 `(tex_w, tex_h, depth_w, depth_h)` preserving aspect ratio under VRAM cap."""
    aspect = max(0.35, min(2.0, u_span / max(v_span, 1e-4)))
    if aspect <= 1.0:
        th = max(32, (max_tex_dim // 8) * 8)
        tw = max(32, int(round(th * aspect / 8.0)) * 8)
    else:
        tw = max(32, (max_tex_dim // 8) * 8)
        th = max(32, int(round(tw / aspect / 8.0)) * 8)

    def _vram(w: int, h: int) -> tuple[int, int, int]:
        dw = max(32, ((w // 2 + 7) // 8) * 8)
        dh = max(32, ((h // 2 + 7) // 8) * 8)
        total = geom_bytes + 2576 + num_views * (w * h * 4 + dw * dh * 2)
        return total, dw, dh

    total, dw, dh = _vram(tw, th)
    while total > max_vram_bytes and (tw > 48 or th > 48):
        if th >= tw and th > 48:
            th -= 8
            tw = max(32, int(round(th * aspect / 8.0)) * 8)
        elif tw > 48:
            tw -= 8
            th = max(32, int(round(tw / aspect / 8.0)) * 8)
        else:
            break
        total, dw, dh = _vram(tw, th)
    return tw, th, dw, dh


def export_rvdtm(
    char_dir: Path,
    out_path: Path | None = None,
    *,
    proxy_glb: Path | None = None,
    bank_dir: Path | None = None,
    clips: list[str] | tuple[str, ...] = ("idle", "walk", "attack", "recoil"),
    mocaps: list[tuple[str, Path, str | None, str | None]] | None = None,
    weapon_hand: str = "l",
    view_step: int = 1,
    max_tex_dim: int = 256,
    max_vram_mb: float = 4.65,
    z_min: float = -1.5,
    z_max: float = 1.5,
    include_face: bool = True,
    cloth: Any = None,
) -> dict[str, Any]:
    """Pack a variable-bone VDTM proxy, tight-cropped calibrated H3 views (<5 MB VRAM), modular
    body/collar/head triangle slices, 3D weapon sockets, and skeletal clips into `.rvdtm` v1."""
    from scipy.ndimage import distance_transform_edt

    t0 = time.monotonic()
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    vdir = char_dir / ORBIT_DIR / VDTM_DIR
    p_glb = proxy_glb or (vdir / "proxy.glb")
    if not p_glb.exists():
        raise FileNotFoundError(f"VDTM proxy mesh not found at {p_glb}; run `puppet-studio orbit vdtm-proxy` first.")

    # Scale rest-pose depth & fallback sampling resolution with `max_tex_dim` so HD exports (512px+)
    # don't nearest-neighbor upsample a coarse 256px full-frame depth map.
    use_tex_res = max(256, min(512, int(max_tex_dim)))
    use_depth_res = max(256, min(768, int(max_tex_dim)))
    proxy = OrbitVDTMProxy(
        b_dir, p_glb, view_step=view_step, tex_res=use_tex_res, depth_res=use_depth_res,
        cache_align=vdir / "aligned_mesh.npz",
        cloth_config=cloth,
    )
    rig = proxy.rig
    n_v = len(proxy.V_rest)
    if n_v > 65535:
        raise ValueError(f"Proxy mesh has {n_v} vertices (> 65535 u16 index limit); remesh with --tris <= 20000.")

    # Partition triangles into contiguous slices:
    #   [0..body_core_end)               body core (excluding hands)
    #   [hand_r_start..hand_r_end)       baked right hand (`hand_r`)
    #   [hand_l_start..hand_l_end)       baked left hand (`hand_l`)  [== body_only_indices]
    #   [body_only_indices..collar_end)  collar overlap
    #   [collar_end..index_count)        head
    # `0..body_only_indices` remains identical for legacy Full/BodyOnly/HeadOnly callers.
    from .hand_parts import (
        compute_wrist_anchors,
        pack_hand_parts_binary,
        sample_skin_palette,
        slice_mesh_at_wrist_planes,
        split_hand_triangles,
    )

    if proxy.parametric_tri_part_ids is not None:
        # Parametric humanoid proxy: exact per-triangle part partitions (`0=body, 1=head, 2=hand_r, 3=hand_l`).
        # ZERO wrist slicing, ZERO sawtooth seams, ZERO hand-detection heuristics!
        V_pack = proxy.V_rest
        N_pack = proxy.N_rest
        F_pack = proxy.F
        bids_pack = proxy.bone_ids
        bw_pack = proxy.bone_w
        fb_pack = proxy.fallback_rgb
        pids = proxy.parametric_tri_part_ids
        if proxy.unified_body:
            # Rusty Human unified figure: keep head and native MPFB hands seamlessly in the body mesh
            # (no head decapitation split, no external primitive hand replacements).
            body_core_m = np.ones(len(F_pack), dtype=bool)
            head_only_m = np.zeros(len(F_pack), dtype=bool)
            hand_r_m = np.zeros(len(F_pack), dtype=bool)
            hand_l_m = np.zeros(len(F_pack), dtype=bool)
            collar_m = np.zeros(len(F_pack), dtype=bool)
            hand_bones = {}
        else:
            body_core_m = (pids == 0)
            head_only_m = (pids == 1)
            hand_r_m = (pids == 2)
            hand_l_m = (pids == 3)
            collar_m = np.zeros(len(F_pack), dtype=bool)
            b_map = {str(b): i for i, b in enumerate(proxy.bone_names)}
            hand_bones = (
                {"bone_r": b_map["forearm_r"], "bone_l": b_map["forearm_l"]}
                if ("forearm_r" in b_map and "forearm_l" in b_map)
                else {}
            )
        n_v = len(V_pack)
    else:
        # Planar-clip triangles straddling each wrist cut plane so the wrist boundary is a razor-clean
        # circular loop (zero jagged sawtooth skin triangles) while keeping Baked Open 100% seamless.
        V_pack, N_pack, F_pack, bids_pack, bw_pack, fb_pack, body_tm, head_tm = slice_mesh_at_wrist_planes(
            proxy.V_rest,
            proxy.N_rest,
            proxy.F,
            proxy.bone_ids,
            proxy.bone_w,
            proxy.fallback_rgb,
            proxy.body_tri_mask,
            proxy.head_tri_mask,
            proxy.rest_joints,
            proxy.bone_names,
        )
        n_v = len(V_pack)

        body_only_m = body_tm & (~head_tm)
        collar_m = body_tm & head_tm
        head_only_m = (~body_tm) & head_tm
        hand_r_all, hand_l_all, hand_bones = split_hand_triangles(
            V_pack, F_pack, bids_pack, bw_pack, proxy.rest_joints, proxy.bone_names,
        )
        hand_r_m = body_only_m & hand_r_all
        hand_l_m = body_only_m & hand_l_all
        body_core_m = body_only_m & (~hand_r_m) & (~hand_l_m)

    F_sorted = np.concatenate(
        [F_pack[body_core_m], F_pack[hand_r_m], F_pack[hand_l_m], F_pack[collar_m], F_pack[head_only_m]],
        axis=0,
    ).astype("<u2")
    body_core_end = int(body_core_m.sum()) * 3
    hand_r_count = int(hand_r_m.sum()) * 3
    hand_l_count = int(hand_l_m.sum()) * 3
    body_only_indices = body_core_end + hand_r_count + hand_l_count
    collar_end_index = body_only_indices + int(collar_m.sum()) * 3
    index_count = int(len(F_sorted)) * 3

    # Pack 32-byte GPU vertices: pos_rest(3f), norm_rest(3f), bone_ids(4B), bone_weights(4B)
    w_u8 = _quantize_weights_u8(bw_pack)
    b_u8 = np.clip(bids_pack, 0, 255).astype(np.uint8)
    vtx_dtype = np.dtype([
        ("pos", "<f4", (3,)),
        ("norm", "<f4", (3,)),
        ("bids", "u1", (4,)),
        ("bw", "u1", (4,)),
    ])
    vtx_arr = np.empty(n_v, dtype=vtx_dtype)
    vtx_arr["pos"] = V_pack.astype(np.float32)
    vtx_arr["norm"] = N_pack.astype(np.float32)
    vtx_arr["bids"] = b_u8
    vtx_arr["bw"] = w_u8
    vtx_bytes = vtx_arr.tobytes()
    idx_bytes = F_sorted.tobytes()

    # Compute union tight UV bounding box across all calibrated cutouts (+3% margin),
    # applying each view's solved 3D-head silhouette registration before cropping & margin fill.
    full_ims: list[Image.Image] = []
    u_min, v_min, u_max, v_max = 1.0, 1.0, 0.0, 0.0
    for ci, f in enumerate(proxy.view_frames):
        im = Image.open(b_dir / "cutouts" / f"f{f:02d}.png").convert("RGBA")
        if ci < len(proxy.head_shifts):
            im, _ = register_cutout_head(im, proxy.view_part[ci], proxy.head_part, precomputed_shift=proxy.head_shifts[ci])
        full_ims.append(im)
        a = np.asarray(im)[..., 3] > 16
        if np.any(a):
            ys, xs = np.nonzero(a)
            u_min = min(u_min, float(xs.min()) / im.width)
            v_min = min(v_min, float(ys.min()) / im.height)
            u_max = max(u_max, float(xs.max() + 1) / im.width)
            v_max = max(v_max, float(ys.max() + 1) / im.height)
    if u_max <= u_min or v_max <= v_min:
        u_min, v_min, u_max, v_max = 0.0, 0.0, 1.0, 1.0
    margin = 0.03
    u_min = max(0.0, u_min - margin)
    v_min = max(0.0, v_min - margin)
    u_max = min(1.0, u_max + margin)
    v_max = min(1.0, v_max + margin)

    n_views = len(proxy.view_frames)
    tex_w, tex_h, depth_w, depth_h = _choose_vram_tex_dims(
        u_max - u_min,
        v_max - v_min,
        n_views,
        len(vtx_bytes) + len(idx_bytes),
        max_tex_dim=max_tex_dim,
        max_vram_bytes=int(max_vram_mb * 1024 * 1024),
    )

    blob = bytearray()

    def _append_chunk(data: bytes) -> dict[str, int]:
        while len(blob) % 4 != 0:
            blob.append(0)
        off = len(blob)
        blob.extend(data)
        return {"offset": off, "length": len(data)}

    vertices_chunk = _append_chunk(vtx_bytes)
    indices_chunk = _append_chunk(idx_bytes)
    fb_rgba = np.full((n_v, 4), 255, dtype=np.uint8)
    fb_rgba[:, :3] = np.clip(np.round(fb_pack), 0, 255).astype(np.uint8)
    fallback_rgb_bytes = fb_rgba.tobytes()
    fallback_rgb_chunk = _append_chunk(fallback_rgb_bytes)

    view_color_chunks: list[dict[str, int]] = []
    view_depth_chunks: list[dict[str, int]] = []
    views_meta: list[dict[str, Any]] = []
    z_span = max(z_max - z_min, 1e-4)

    for ci, (f, cam, full_im) in enumerate(zip(proxy.view_frames, proxy.view_cams, full_ims)):
        # Crop + resize color cutout, inpaint interior RGB into 10px edge margin while preserving true alpha
        cx0 = int(round(u_min * full_im.width))
        cy0 = int(round(v_min * full_im.height))
        cx1 = max(cx0 + 1, int(round(u_max * full_im.width)))
        cy1 = max(cy0 + 1, int(round(v_max * full_im.height)))
        cropped = full_im.crop((cx0, cy0, cx1, cy1)).resize((tex_w, tex_h), Image.LANCZOS)
        arr = np.asarray(cropped, dtype=np.float32)
        # Rest-pose depth buffer cropped to the exact same UV box
        zb = proxy.view_zbuf[ci]
        dz_h, dz_w = zb.shape
        dx0 = int(round(u_min * dz_w))
        dy0 = int(round(v_min * dz_h))
        dx1 = max(dx0 + 1, int(round(u_max * dz_w)))
        dy1 = max(dy0 + 1, int(round(v_max * dz_h)))
        zb_crop = zb[dy0:dy1, dx0:dx1]

        # The margin is 10 px at the original 256 px pack and keeps that width on the figure at
        # larger sizes. Where its colour may stand in for paint it carries a faint alpha; alpha in
        # the rest of the margin is held below that, and everywhere else stays true.
        ys_t = np.clip(np.round(np.linspace(0, zb_crop.shape[0] - 1, tex_h)).astype(np.int32), 0, zb_crop.shape[0] - 1)
        xs_t = np.clip(np.round(np.linspace(0, zb_crop.shape[1] - 1, tex_w)).astype(np.int32), 0, zb_crop.shape[1] - 1)
        out_rgba = arr.copy()
        part_crop = proxy.view_part[ci][dy0:dy1, dx0:dx1]
        out_rgba[..., :3], covers = _carry_paint_outward(
            arr, max(10.0, 10.0 * tex_h / 256.0), zb_crop[np.ix_(ys_t, xs_t)], part_crop[np.ix_(ys_t, xs_t)],
        )
        marked = covers > 0.0
        faint = (arr[..., 3] < 0.25 * 255.0) & ~marked
        out_rgba[faint, 3] = np.minimum(out_rgba[faint, 3], PAINT_MARGIN_ALPHA_OFF)
        # The mark also says how far out the texel is, so a shader can cut overshoot from the outside in.
        out_rgba[marked, 3] = PAINT_MARGIN_ALPHA + (PAINT_MARGIN_ALPHA_FAR - PAINT_MARGIN_ALPHA) * covers[marked]
        buf_c = io.BytesIO()
        Image.fromarray(out_rgba.clip(0, 255).astype(np.uint8), "RGBA").save(buf_c, format="PNG", optimize=True)
        view_color_chunks.append(_append_chunk(buf_c.getvalue()))

        # Encode the occlusion depth (each part spread over what is behind it) as lossless 16-bit PNG (0 = background)
        zb_crop = proxy.view_zocc[ci][dy0:dy1, dx0:dx1]
        ys_d = np.clip(np.round(np.linspace(0, zb_crop.shape[0] - 1, depth_h)).astype(np.int32), 0, zb_crop.shape[0] - 1)
        xs_d = np.clip(np.round(np.linspace(0, zb_crop.shape[1] - 1, depth_w)).astype(np.int32), 0, zb_crop.shape[1] - 1)
        zb_rs = zb_crop[np.ix_(ys_d, xs_d)]
        valid = zb_rs > -1e8
        norm_z = np.clip((zb_rs - z_min) / z_span, 0.0, 1.0)
        z_u16 = np.where(valid, np.maximum(1, np.round(norm_z * 65535.0).astype(np.int32)), 0).astype(np.uint16)
        buf_d = io.BytesIO()
        Image.fromarray(z_u16).save(buf_d, format="PNG")
        view_depth_chunks.append(_append_chunk(buf_d.getvalue()))

        views_meta.append({
            "frame": int(f),
            "yaw_deg": float(cam.get("azimuth_deg", 0.0)),
            "location": [float(x) for x in cam["location"]],
            "target": [float(x) for x in cam["target"]],
            "right": [float(x) for x in cam["right"]],
            "up": [float(x) for x in cam["up"]],
            "v_to_cam": [float(x) for x in cam["v_to_cam"]],
            "ortho_scale": float(cam["ortho_scale"]),
            "uv_min": [round(cx0 / full_im.width, 6), round(cy0 / full_im.height, 6)],
            "uv_max": [round(cx1 / full_im.width, 6), round(cy1 / full_im.height, 6)],
        })

    # Pack embedded 3D skeletal clips (procedural + optional retargeted glTF mocaps)
    clips_meta: list[dict[str, Any]] = []

    def _pack_clip_frames(
        cname: str,
        fps_val: float,
        looping: bool,
        pose_list: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]],
    ) -> None:
        rows: list[np.ndarray] = []
        has_weapon = all(rig.weapon_socket(ps) is not None for ps in pose_list)
        dq_frames = proxy.clip_bone_dual_quats(pose_list, looping=looping)
        for pstate, (qr_b, qd_b) in zip(pose_list, dq_frames):
            dq_flat = np.concatenate([qr_b, qd_b], axis=1).astype("<f4").ravel()
            if not has_weapon:
                rows.append(dq_flat)
                continue
            sw = rig.weapon_socket(pstate)
            side_v = sw.get("side")
            if side_v is None:
                side_v = _norm(np.cross(sw["dir"], sw["flat"]))
            sock_flat = np.array([
                sw["grip"][0], sw["grip"][1], sw["grip"][2],
                sw["dir"][0], sw["dir"][1], sw["dir"][2],
                side_v[0], side_v[1], side_v[2],
                sw["flat"][0], sw["flat"][1], sw["flat"][2],
                float(sw["len"]),
            ], dtype="<f4")
            rows.append(np.concatenate([dq_flat, sock_flat]))
        raw_c = np.concatenate(rows).tobytes() if rows else b""
        clips_meta.append({
            "name": cname,
            "fps": float(fps_val),
            "looping": bool(looping),
            "frame_count": len(pose_list),
            "has_weapon": has_weapon,
            "chunk": _append_chunk(raw_c),
        })

    for cname in clips:
        if cname not in rig.clips:
            raise ValueError(f"Unknown built-in clip {cname!r} for the {rig.id} rig; expected one of {tuple(rig.clips)}")
        cdef = rig.clips[cname]
        nf = int(cdef["frames"])
        cfps = float(cdef["fps"])
        cloop = bool(cdef.get("loop", True))
        poses = [rig.sample_pose(proxy.rest_joints, cname, fi / float(nf), weapon_hand=weapon_hand) for fi in range(nf)]
        _pack_clip_frames(cname, cfps, cloop, poses)

    if mocaps and rig.id == "quadruped":
        raise ValueError("Mocap retargeting is humanoid only; the quadruped rig plays its built-in clips.")
    if mocaps:
        from .orbit_mocap import load_mocap_clip

        for mname, mpath, mclip, mhand in mocaps:
            mposes, mfps, _ = load_mocap_clip(
                mpath, proxy.rest_joints, clip_name=mclip, frames_count=24, fps=16,
                weapon_hand=mhand or weapon_hand,
            )
            _pack_clip_frames(mname, float(mfps), False, mposes)

    # Canonical 3D attachment sockets (analytic exact sockets for parametric proxies!)
    rj = proxy.rest_joints
    sockets = (
        list(proxy.parametric_sockets)
        if proxy.parametric_sockets
        else rig.sockets(rj)
    )

    # Optionally embed calibrated straight-on animated face fusion atlas (`orbit/vdtm/face_atlas.png` + `face_calib.json`)
    face_meta: dict[str, Any] | None = None
    face_vram_bytes = 0
    face_png_path = vdir / "face_atlas.png"
    face_calib_path = vdir / "face_calib.json"
    if include_face and face_png_path.exists() and face_calib_path.exists():
        f_calib = json.loads(face_calib_path.read_text())
        f_im = Image.open(face_png_path).convert("RGBA")
        f_buf = io.BytesIO()
        f_im.save(f_buf, format="PNG", optimize=True)
        f_chunk = _append_chunk(f_buf.getvalue())
        face_meta = {
            "center": [float(x) for x in f_calib["center"]],
            "ortho_scale": float(f_calib["ortho_scale"]),
            "split_v": float(f_calib.get("split_v", 0.47)),
            "grid": [int(x) for x in f_calib.get("grid", [4, 2])],
            "cell_names": [str(x) for x in f_calib.get("cell_names", [c[0] for c in FACE_CELLS])],
            "width": int(f_im.width),
            "height": int(f_im.height),
            "chunk": f_chunk,
        }
        face_vram_bytes = int(f_im.width) * int(f_im.height) * 4

    # Pack modular hand-slot metadata, auto-sampled skin tint, and reusable sculpted hand parts
    # (`fist` & `open`) into `blob` so the Studio WebGL2 viewer can toggle hand poses live at 0 ms.
    hand_slots_meta: dict[str, Any] | None = None
    if hand_bones and (hand_r_count > 0 or hand_l_count > 0):
        # Sample the painting's true 3-stop skin gradient across front + 3/4 + side calibrated cutouts
        sample_idxs = sorted({i for i in (0, len(full_ims) // 8, len(full_ims) // 4, (3 * len(full_ims)) // 4, (7 * len(full_ims)) // 8) if 0 <= i < len(full_ims)})
        v_rgbs = [np.asarray(full_ims[i].convert("RGB"), dtype=np.float32) for i in sample_idxs]
        v_alphas = [(np.asarray(full_ims[i])[..., 3] / 255.0) for i in sample_idxs]
        v_cams = [views_meta[i] for i in sample_idxs]
        skin_palette = sample_skin_palette(
            V_pack, fb_pack, bids_pack, bw_pack, rj, proxy.bone_names,
            view_rgbs=v_rgbs, view_alphas=v_alphas, view_cams=v_cams,
        )
        skin_tint = skin_palette["mid"]
        m_path = char_dir / ORBIT_DIR / "guide" / "mannequin.json"
        m_doc = json.loads(m_path.read_text()) if m_path.is_file() else {}
        h_turn = float(m_doc.get("hand_turn_deg", 0.0))
        h_m = float(V_pack[:, 1].max() - V_pack[:, 1].min()) if len(V_pack) else 1.72
        if proxy.parametric_tri_part_ids is not None:
            # Analytic exact wrist anchors matching parametric_humanoid.mjs mountHandAtWrist()!
            h_sc = float((proxy.parametric_sliders or {}).get("hand_scale", 1.0))
            wrist_anchors = {}
            for s in ("r", "l"):
                el = np.asarray(rj[f"{s}_elbow"], dtype=np.float64)
                wr = np.asarray(rj[f"{s}_wrist"], dtype=np.float64)
                fa = wr - el
                fa = fa / max(float(np.linalg.norm(fa)), 1e-8)
                wrist_anchors[s] = {
                    "center": wr - (0.014 * h_sc) * fa,
                    "rx": 0.036 * h_sc,
                    "rz": 0.029 * h_sc,
                    "hand_width": 0.102 * h_sc,
                    "hand_len": 0.162 * h_sc,
                }
        else:
            wrist_anchors = compute_wrist_anchors(
                V_pack, F_pack, body_core_m, hand_r_m, hand_l_m, rj, hand_turn_deg=h_turn,
            )
        parts_bin, parts_meta = pack_hand_parts_binary(
            [
                ("fist", "r", hand_bones["bone_r"]),
                ("fist", "l", hand_bones["bone_l"]),
                ("open", "r", hand_bones["bone_r"]),
                ("open", "l", hand_bones["bone_l"]),
            ],
            rest_joints=rj,
            height_m=h_m,
            hand_turn_deg=h_turn,
            anchors=wrist_anchors,
        )
        hand_parts_chunk = _append_chunk(parts_bin)
        anchors_ser = {
            s: {
                "center": [round(float(x), 5) for x in a["center"]],
                "rx": round(float(a["rx"]), 5),
                "rz": round(float(a["rz"]), 5),
                "hand_len": round(float(a.get("hand_len", 0.165)), 5),
                "hand_width": round(float(a.get("hand_width", 0.105)), 5),
            }
            for s, a in wrist_anchors.items()
        }
        hand_slots_meta = {
            "body_core_end": body_core_end,
            "hand_r_start": body_core_end,
            "hand_r_count": hand_r_count,
            "hand_l_start": body_core_end + hand_r_count,
            "hand_l_count": hand_l_count,
            "bone_r": int(hand_bones["bone_r"]),
            "bone_l": int(hand_bones["bone_l"]),
            "skin_tint": skin_tint,
            "skin_palette": skin_palette,
            "wrist_anchors": anchors_ser,
            "hand_turn_deg": round(h_turn, 2),
            "parts_format": "bin28-v1",
            "parts_meta": parts_meta,
            "parts_chunk": hand_parts_chunk,
        }

    header: dict[str, Any] = {
        "version": 1,
        "name": char_dir.name,
        "unified_body": bool(proxy.unified_body),
        "default_trim": 0.0 if proxy.unified_body else 1.0,
        "target": [float(x) for x in proxy.target],
        "ortho_scale": float(proxy.ortho_scale),
        "pitch_deg": float(proxy.pitch_deg),
        "z_min": float(z_min),
        "z_max": float(z_max),
        "bone_names": list(proxy.bone_names),
        "bone_parents": [int(x) for x in proxy.bone_parents],
        "bone_rest_pivots": [[round(float(c), 6) for c in p] for p in proxy.rest_pivots],
        "rest_joints": {k: [float(x) for x in v] for k, v in rj.items()},
        "vertex_count": n_v,
        "index_count": index_count,
        "body_only_indices": body_only_indices,
        "collar_end_index": collar_end_index,
        "tex_width": tex_w,
        "tex_height": tex_h,
        "depth_width": depth_w,
        "depth_height": depth_h,
        "views": views_meta,
        "sockets": sockets,
        "clips": clips_meta,
        "vertices_chunk": vertices_chunk,
        "indices_chunk": indices_chunk,
        "fallback_rgb_chunk": fallback_rgb_chunk,
        "view_color_chunks": view_color_chunks,
        "view_depth_chunks": view_depth_chunks,
    }
    if face_meta is not None:
        header["face"] = face_meta
    if hand_slots_meta is not None:
        header["hand_slots"] = hand_slots_meta
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    dst = out_path or (char_dir / "build" / "vdtm.rvdtm")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as fh:
        fh.write(RVDTM_MAGIC)
        fh.write(struct.pack("<II", len(header_bytes), len(blob)))
        fh.write(header_bytes)
        fh.write(blob)

    disk_bytes = dst.stat().st_size
    vram_bytes = (
        len(vtx_bytes)
        + len(fallback_rgb_bytes)
        + len(idx_bytes)
        + 2608
        + n_views * (tex_w * tex_h * 4 + depth_w * depth_h * 2)
        + face_vram_bytes
    )
    out_rep: dict[str, Any] = {
        "status": "ok",
        "rvdtm": str(dst),
        "name": char_dir.name,
        "disk_bytes": disk_bytes,
        "disk_mb": round(disk_bytes / (1024 * 1024), 3),
        "vram_bytes": vram_bytes,
        "vram_mb": round(vram_bytes / (1024 * 1024), 3),
        "vertices": n_v,
        "triangles": index_count // 3,
        "bones": len(proxy.bone_names),
        "cloth": [p["type"] for p in proxy.cloth_rig.pieces],
        "views": n_views,
        "tex_size": [tex_w, tex_h],
        "depth_size": [depth_w, depth_h],
        "clips": [c["name"] for c in clips_meta],
        "has_face": face_meta is not None,
        "seconds": round(time.monotonic() - t0, 2),
    }
    if face_meta is not None:
        out_rep["face_size"] = [face_meta["width"], face_meta["height"]]
    return out_rep


def bake_rvdtm_gpu(
    rvdtm_path: Path,
    *,
    clip: str = "walk",
    facing: str = "all8",
    out_dir: Path,
    head_rvdtm: Path | None = None,
    weapon_path: Path | None = None,
    pitch_deg: float | None = None,
    height: int = 160,
    frames_count: int | None = None,
    per_facing_root: Path | None = None,
) -> dict[str, Any]:
    """Bake an offline sprite sheet directly from a `.rvdtm` binary using `puppet-studio-core` on GPU."""
    cmd = [
        "vdtm-bake", str(rvdtm_path),
        "--clip", clip,
        "--facing", facing,
        "--out-dir", str(out_dir),
        "--height", str(height),
    ]
    if head_rvdtm is not None:
        cmd.extend(["--head", str(head_rvdtm)])
    if weapon_path is not None:
        cmd.extend([
            "--weapon", str(weapon_path),
            "--weapon-grip-u", "0.5",
            "--weapon-grip-v", "0.81",
        ])
    if pitch_deg is not None:
        cmd.extend(["--pitch", f"{pitch_deg:.3f}"])
    if frames_count is not None:
        cmd.extend(["--frames", str(frames_count)])
    if per_facing_root is not None:
        cmd.extend(["--per-facing-root", str(per_facing_root)])
    stdout, _ = _run_core(cmd)
    return json.loads(stdout)


# --- Step 5: Engine-Native VDTM Bundle Exporter (.rvdtm -> .vdtm.glb + atlases + .vdtm.json) -

VDTM_BONE_PARENTS: tuple[int, ...] = (
    -1,  # 0: pelvis (root)
    0,   # 1: spine1
    1,   # 2: spine2
    2,   # 3: head
    2,   # 4: upperarm_r
    4,   # 5: forearm_r
    2,   # 6: upperarm_l
    6,   # 7: forearm_l
    0,   # 8: thigh_r
    8,   # 9: shin_r
    9,   # 10: foot_r
    0,   # 11: thigh_l
    11,  # 12: shin_l
    12,  # 13: foot_l
)


def _oct_encode_normals(normals: np.ndarray) -> np.ndarray:
    """Encode unit 3D normals `(N, 3)` into octahedral `[0, 1]^2` UV coordinates `(N, 2)` float32."""
    n = normals.astype(np.float64, copy=False)
    denom = np.maximum(np.abs(n[:, 0]) + np.abs(n[:, 1]) + np.abs(n[:, 2]), 1e-8)
    p = n[:, :2] / denom[:, None]
    neg = n[:, 2] < 0.0
    sx = np.where(p[:, 0] >= 0.0, 1.0, -1.0)
    sy = np.where(p[:, 1] >= 0.0, 1.0, -1.0)
    px = np.where(neg, (1.0 - np.abs(p[:, 1])) * sx, p[:, 0])
    py = np.where(neg, (1.0 - np.abs(p[:, 0])) * sy, p[:, 1])
    return np.stack([px * 0.5 + 0.5, py * 0.5 + 0.5], axis=-1).astype(np.float32)


def _rvdtm_rest_pivots(rest_joints: dict[str, list[float] | np.ndarray]) -> np.ndarray:
    """Return canonical 14-bone rest pivot positions `(14, 3)` matching `_bone_transforms_from_pose`."""
    rj = {k: np.asarray(v, dtype=np.float64) for k, v in rest_joints.items()}
    pelvis0 = 0.5 * (rj["r_hip"] + rj["l_hip"])
    s1_0 = pelvis0 + 0.34 * (rj["neck"] - pelvis0)
    s2_0 = pelvis0 + 0.68 * (rj["neck"] - pelvis0)
    pivots = {
        "pelvis": pelvis0,
        "spine1": s1_0,
        "spine2": s2_0,
        "head": rj["neck"],
        "upperarm_r": rj["r_shoulder"],
        "forearm_r": rj["r_elbow"],
        "upperarm_l": rj["l_shoulder"],
        "forearm_l": rj["l_elbow"],
        "thigh_r": rj["r_hip"],
        "shin_r": rj["r_knee"],
        "foot_r": rj["r_ankle"],
        "thigh_l": rj["l_hip"],
        "shin_l": rj["l_knee"],
        "foot_l": rj["l_ankle"],
    }
    return np.stack([pivots[b] for b in VDTM_BONES], axis=0)


def _load_rvdtm_binary(rvdtm_path: Path) -> tuple[dict[str, Any], bytes]:
    """Read header JSON and binary blob from a `.rvdtm` v1 file."""
    raw = rvdtm_path.read_bytes()
    if len(raw) < 16 or raw[:8] != RVDTM_MAGIC:
        raise ValueError(f"{rvdtm_path}: invalid .rvdtm v1 magic")
    hlen, blen = struct.unpack_from("<II", raw, 8)
    if 16 + hlen + blen > len(raw):
        raise ValueError(f"{rvdtm_path}: truncated .rvdtm payload")
    hdr = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    blob = raw[16 + hlen : 16 + hlen + blen]
    return hdr, blob


def _build_vdtm_glb(
    V_rest: np.ndarray,
    N_rest: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    indices_body: np.ndarray,
    indices_head: np.ndarray,
    rest_pivots: np.ndarray,
    bbox_min: np.ndarray,
    bbox_span: float,
    clips_data: list[tuple[str, float, bool, np.ndarray, np.ndarray]],
    bones: tuple[str, ...] = VDTM_BONES,
    parents: tuple[int, ...] = VDTM_BONE_PARENTS,
    *,
    indices_hand_r: np.ndarray | None = None,
    indices_hand_l: np.ndarray | None = None,
    extra_parts: list[dict[str, Any]] | None = None,
) -> tuple[bytes, dict[str, int]]:
    """Assemble a spec-compliant glTF 2.0 `.glb` for Engine GPU skinning + Bone-Local VDTM shading.

    Encodes:
    - `POSITION`: `V_rest` (metres, Y-up, +Z front)
    - `NORMAL`: unit `N_rest`
    - `TEXCOORD_0`: octahedral-encoded `N_rest` in `[0, 1]^2`
    - `COLOR_0`: normalized `(V_rest - bbox_min) / bbox_span` for VDTM slots; warm gouache AO shade for extra parts
    - `JOINTS_0`: `VEC4` uint8 canonical bone indices
    - `WEIGHTS_0`: `VEC4` float32 normalized weights summing to 1.0
    - Named material slots: `body`, `head`, optional `hand_r`, `hand_l`, and optional `extra_parts` (`fist_r`, `fist_l`, ...)
    - Hierarchical skeleton (`pelvis` root) with `inverseBindMatrices` and all clip TRS tracks
    """
    n_b = len(bones)

    pos_list = [V_rest.astype("<f4")]
    norm_len = np.maximum(np.linalg.norm(N_rest, axis=1, keepdims=True), 1e-8)
    norm_unit0 = (N_rest / norm_len).astype("<f4")
    norm_list = [norm_unit0]
    uv_list = [_oct_encode_normals(norm_unit0).astype("<f4")]

    col0 = np.ones((len(V_rest), 4), dtype="<f4")
    col0[:, :3] = np.clip((V_rest - bbox_min[None, :]) / max(bbox_span, 1e-6), 0.0, 1.0).astype("<f4")
    col_list = [col0]

    j_list = [np.clip(bone_ids, 0, n_b - 1).astype(np.uint8)]
    w0 = bone_weights.astype("<f4")
    w0_sum = np.sum(w0, axis=1, keepdims=True)
    w0 = np.where(w0_sum > 1e-6, w0 / np.maximum(w0_sum, 1e-6), np.array([[1.0, 0.0, 0.0, 0.0]], dtype="<f4"))
    w_list = [w0]

    extra_prims: list[tuple[str, np.ndarray, list[float]]] = []
    v_offset = len(V_rest)
    for part in extra_parts or []:
        pv = np.asarray(part["V"], dtype="<f4")
        pn = np.asarray(part["N"], dtype="<f4")
        pf = np.asarray(part["F"], dtype=np.int32).reshape(-1)
        ps = np.asarray(part["shade"], dtype="<f4")
        if len(pv) == 0 or len(pf) == 0:
            continue
        pn_len = np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-8)
        pn_u = (pn / pn_len).astype("<f4")
        pos_list.append(pv)
        norm_list.append(pn_u)
        uv_list.append(_oct_encode_normals(pn_u).astype("<f4"))
        pcol = np.ones((len(pv), 4), dtype="<f4")
        if ps.ndim == 2 and ps.shape[1] >= 3:
            pcol[:, :3] = np.clip(ps[:, :3], 0.25, 1.35).astype("<f4")
        else:
            pcol[:, :3] = np.clip(ps.reshape(-1)[:, None], 0.45, 1.15).astype("<f4")
        col_list.append(pcol)
        pj = np.zeros((len(pv), 4), dtype=np.uint8)
        pj[:, 0] = int(np.clip(int(part["bone"]), 0, n_b - 1))
        pw = np.zeros((len(pv), 4), dtype="<f4")
        pw[:, 0] = 1.0
        j_list.append(pj)
        w_list.append(pw)
        extra_prims.append((
            str(part["name"]),
            (pf + v_offset).astype("<u2"),
            [float(c) for c in part.get("base_color", [0.76, 0.55, 0.43, 1.0])],
        ))
        v_offset += len(pv)

    pos_f32 = np.concatenate(pos_list, axis=0)
    norm_unit = np.concatenate(norm_list, axis=0)
    oct_uv = np.concatenate(uv_list, axis=0)
    col_all = np.concatenate(col_list, axis=0)
    j_u8 = np.concatenate(j_list, axis=0)
    w_f32 = np.concatenate(w_list, axis=0)
    if len(pos_f32) > 65535:
        raise ValueError(f"Combined VDTM mesh has {len(pos_f32)} vertices (> 65535 u16 index limit)")

    buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def add_view(data: bytes, target: int | None = None) -> int:
        while len(buf) % 4 != 0:
            buf.append(0)
        off = len(buf)
        buf.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def add_accessor(
        arr: np.ndarray,
        comp_type: int,
        acc_type: str,
        *,
        target: int | None = None,
        with_minmax: bool = False,
    ) -> int:
        bv_idx = add_view(np.ascontiguousarray(arr).tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            if arr.ndim == 1:
                acc["min"] = [float(np.min(arr))]
                acc["max"] = [float(np.max(arr))]
            else:
                acc["min"] = [float(x) for x in np.min(arr, axis=0)]
                acc["max"] = [float(x) for x in np.max(arr, axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    acc_pos = add_accessor(pos_f32, 5126, "VEC3", target=34962, with_minmax=True)
    acc_norm = add_accessor(norm_unit, 5126, "VEC3", target=34962)
    acc_uv = add_accessor(oct_uv, 5126, "VEC2", target=34962)
    acc_col = add_accessor(col_all, 5126, "VEC4", target=34962)
    acc_j = add_accessor(j_u8, 5121, "VEC4", target=34962)
    acc_w = add_accessor(w_f32, 5126, "VEC4", target=34962)

    attrs = {
        "POSITION": acc_pos,
        "NORMAL": acc_norm,
        "TEXCOORD_0": acc_uv,
        "COLOR_0": acc_col,
        "JOINTS_0": acc_j,
        "WEIGHTS_0": acc_w,
    }

    materials: list[dict[str, Any]] = []
    primitives: list[dict[str, Any]] = []
    slot_map: dict[str, int] = {}

    def add_slot(slot_name: str, idx_arr: np.ndarray, base_color: list[float] | None = None, roughness: float = 1.0) -> None:
        if len(idx_arr) == 0:
            return
        mat_idx = len(materials)
        materials.append({
            "name": slot_name,
            "pbrMetallicRoughness": {
                "baseColorFactor": base_color or [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": float(roughness),
            },
        })
        acc_i = add_accessor(idx_arr.astype("<u2"), 5123, "SCALAR", target=34963)
        primitives.append({"attributes": attrs, "indices": acc_i, "material": mat_idx})
        slot_map[slot_name] = mat_idx

    add_slot("body", indices_body)
    add_slot("head", indices_head)
    if indices_hand_r is not None:
        add_slot("hand_r", indices_hand_r)
    if indices_hand_l is not None:
        add_slot("hand_l", indices_hand_l)
    for pname, p_idx, p_col in extra_prims:
        add_slot(pname, p_idx, base_color=p_col, roughness=0.92)
    if not primitives:
        raise ValueError("VDTM mesh has zero triangles")

    # Nodes: 0 = skinned mesh, 1..14 = hierarchical 14-bone skeleton (pelvis root = node 1)
    children_of: dict[int, list[int]] = {i: [] for i in range(n_b)}
    for bi, par in enumerate(parents):
        if par >= 0:
            children_of[par].append(1 + bi)

    nodes: list[dict[str, Any]] = [
        {"name": "vdtm_mesh", "mesh": 0, "skin": 0},
    ]
    for bi, bname in enumerate(bones):
        par = parents[bi]
        t_rest = rest_pivots[bi] if par < 0 else (rest_pivots[bi] - rest_pivots[par])
        node: dict[str, Any] = {
            "name": bname,
            "translation": [float(t_rest[0]), float(t_rest[1]), float(t_rest[2])],
            "rotation": [0.0, 0.0, 0.0, 1.0],
        }
        if children_of[bi]:
            node["children"] = children_of[bi]
        nodes.append(node)

    # Inverse bind matrices: column-major Translate(-P_i) per bone
    ibms = np.zeros((n_b, 16), dtype="<f4")
    for bi in range(n_b):
        p = rest_pivots[bi]
        ibms[bi] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            -float(p[0]), -float(p[1]), -float(p[2]), 1.0,
        ]
    acc_ibm = add_accessor(ibms, 5126, "MAT4")

    # Animations: convert per-frame world bone (R_b, t_b) into hierarchical local (t_loc, q_loc)
    animations: list[dict[str, Any]] = []
    for cname, fps, looping, R_frames, t_frames in clips_data:
        nf = R_frames.shape[0]
        if nf == 0:
            continue
        # Live pivot world positions: P_live[f, i] = R_b[f, i] @ P_rest[i] + t_b[f, i]
        P_live = np.einsum("fbij,bj->fbi", R_frames, rest_pivots) + t_frames
        frame_indices = list(range(nf))
        if looping and nf >= 2:
            frame_indices.append(0)
        n_keys = len(frame_indices)
        times = (np.arange(n_keys, dtype="<f4") / float(max(fps, 1e-3))).astype("<f4")
        acc_time = add_accessor(times, 5126, "SCALAR", with_minmax=True)

        samplers: list[dict[str, Any]] = []
        channels: list[dict[str, Any]] = []
        for bi in range(n_b):
            par = parents[bi]
            t_keys = np.empty((n_keys, 3), dtype="<f4")
            q_keys = np.empty((n_keys, 4), dtype="<f4")
            prev_q: np.ndarray | None = None
            for ki, fi in enumerate(frame_indices):
                if par < 0:
                    R_loc = R_frames[fi, bi]
                    t_loc = P_live[fi, bi]
                else:
                    R_par = R_frames[fi, par]
                    R_loc = R_par.T @ R_frames[fi, bi]
                    t_loc = R_par.T @ (P_live[fi, bi] - P_live[fi, par])
                q_wxyz = _mat_to_quat(R_loc)
                # glTF quaternion order is [x, y, z, w]
                q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
                if prev_q is not None and float(np.dot(prev_q, q_xyzw)) < 0.0:
                    q_xyzw = -q_xyzw
                prev_q = q_xyzw
                t_keys[ki] = t_loc.astype("<f4")
                q_keys[ki] = q_xyzw.astype("<f4")

            acc_t = add_accessor(t_keys, 5126, "VEC3")
            acc_q = add_accessor(q_keys, 5126, "VEC4")
            s_t = len(samplers)
            samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_t})
            channels.append({"sampler": s_t, "target": {"node": 1 + bi, "path": "translation"}})
            s_q = len(samplers)
            samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_q})
            channels.append({"sampler": s_q, "target": {"node": 1 + bi, "path": "rotation"}})

        animations.append({"name": cname, "channels": channels, "samplers": samplers})

    while len(buf) % 4 != 0:
        buf.append(0)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "puppet-studio rvdtm-engine-v1"},
        "scene": 0,
        "scenes": [{"name": "vdtm_scene", "nodes": [0, 1]}],
        "nodes": nodes,
        "materials": materials,
        "meshes": [{"name": "vdtm_mesh", "primitives": primitives}],
        "skins": [
            {
                "name": "vdtm_rig",
                "skeleton": 1,
                "joints": [1 + i for i in range(n_b)],
                "inverseBindMatrices": acc_ibm,
            }
        ],
        "animations": animations,
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(buf)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    chunk0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk1 = struct.pack("<II", len(buf), 0x004E4942) + bytes(buf)
    return header + chunk0 + chunk1, slot_map


def export_rvdtm_engine(
    source: Path,
    out_dir: Path,
    *,
    name: str | None = None,
    sharpness: float = 10.0,
    wardrobe: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Convert a `.rvdtm` binary (or character folder containing `build/vdtm.rvdtm`) into
    Engine-native live GPU Bone-Local VDTM assets for `Rusty.Engine` / `RustyTales.Game`:

    - `<name>.vdtm.glb`       (GPU-skinned 14-bone glTF 2.0 mesh with `body`+`head` slots & clips)
    - `<name>.vdtm_color.png` (`6x4` tiled RGBA8 atlas of tight-cropped calibrated orbit cutouts)
    - `<name>.vdtm_depth.png` (`6x4` tiled RGB8 atlas encoding 16-bit rest-pose depth in R:hi, G:lo)
    - `<name>.vdtm.json`      (calibrated shader uniforms, bounds, slots, clips, optional wardrobe map)
    """
    t0 = time.monotonic()
    rvdtm_path = source / "build" / "vdtm.rvdtm" if source.is_dir() else source
    if not rvdtm_path.exists():
        raise FileNotFoundError(f"VDTM binary not found at {rvdtm_path}; run `vdtm-export` first.")

    hdr, blob = _load_rvdtm_binary(rvdtm_path)
    asset_name = name or (source.name if source.is_dir() else rvdtm_path.stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Decode vertices (32 bytes/vert) & sorted u16 triangle slices
    vc = hdr["vertices_chunk"]
    vtx_dtype = np.dtype([
        ("pos", "<f4", (3,)),
        ("norm", "<f4", (3,)),
        ("bids", "u1", (4,)),
        ("bw", "u1", (4,)),
    ])
    vtx = np.frombuffer(blob, dtype=vtx_dtype, count=int(hdr["vertex_count"]), offset=int(vc["offset"]))
    V_rest = vtx["pos"].astype(np.float64)
    N_rest = vtx["norm"].astype(np.float64)
    bone_ids = vtx["bids"].astype(np.uint8)
    bone_weights = vtx["bw"].astype(np.float64) / 255.0

    fallback_rgb: np.ndarray | None = None
    fb_ref = hdr.get("fallback_rgb_chunk")
    if isinstance(fb_ref, dict) and int(fb_ref.get("length", 0)) == int(hdr["vertex_count"]) * 4:
        fb_raw = np.frombuffer(blob, dtype=np.uint8, count=int(hdr["vertex_count"]) * 4, offset=int(fb_ref["offset"]))
        fallback_rgb = fb_raw.reshape((-1, 4))[:, :3].astype(np.float32)

    ic = hdr["indices_chunk"]
    indices = np.frombuffer(blob, dtype="<u2", count=int(hdr["index_count"]), offset=int(ic["offset"]))
    collar_end = int(hdr["collar_end_index"])
    indices_body = indices[:collar_end]
    indices_head = indices[collar_end:]

    bbox_min = V_rest.min(axis=0)
    bbox_max = V_rest.max(axis=0)
    bbox_span = float(max(np.max(bbox_max - bbox_min), 1e-4))
    floor_y = float(bbox_min[1])
    height_m = float(max(bbox_max[1] - bbox_min[1], 1e-4))

    from .orbit_vdtm_rig import rig_for_bones

    raw_bone_names = tuple(hdr.get("bone_names") or VDTM_BONES)
    rig = rig_for_bones(raw_bone_names)
    if hdr.get("bone_parents") and len(hdr["bone_parents"]) == len(raw_bone_names):
        bone_parents = tuple(int(x) for x in hdr["bone_parents"])
    else:
        bone_parents = tuple(rig.parents)
    if hdr.get("bone_rest_pivots") and len(hdr["bone_rest_pivots"]) == len(raw_bone_names):
        rest_pivots = np.asarray(hdr["bone_rest_pivots"], dtype=np.float64)
    else:
        rest_pivots = rig.rest_pivots(hdr["rest_joints"])
    n_b = len(raw_bone_names)

    # Decode clips: each frame stores n_b*8 dual-quat floats + optional 13 socket floats
    clips_data: list[tuple[str, float, bool, np.ndarray, np.ndarray]] = []
    clip_names: list[str] = []
    for cmeta in hdr.get("clips", []):
        cname = str(cmeta["name"])
        fps = float(cmeta["fps"])
        looping = bool(cmeta.get("looping", True))
        nf = int(cmeta["frame_count"])
        has_weapon = bool(cmeta.get("has_weapon", False))
        stride_f = n_b * 8 + (13 if has_weapon else 0)
        cc = cmeta["chunk"]
        raw_f = np.frombuffer(blob, dtype="<f4", count=nf * stride_f, offset=int(cc["offset"])).reshape((nf, stride_f))
        dq = raw_f[:, : n_b * 8].reshape((nf, n_b, 8)).astype(np.float64)
        qr = dq[:, :, 0:4]
        qd = dq[:, :, 4:8]
        # Convert unit dual quaternions -> exact rigid (R_b, t_b)
        R_frames = _quats_to_mats(qr.reshape((-1, 4))).reshape((nf, n_b, 3, 3))
        w = qr[:, :, 0:1]
        qv = qr[:, :, 1:4]
        dw = qd[:, :, 0:1]
        dv = qd[:, :, 1:4]
        t_frames = 2.0 * (w * dv - dw * qv + np.cross(qv, dv))
        clips_data.append((cname, fps, looping, R_frames, t_frames))
        clip_names.append(cname)

    # Partition body indices into body_core + optional hand_r / hand_l slots, and attach
    # skin-tinted sculpted `fist_r`/`fist_l` (+ `open_r`/`open_l`) parts bound to `forearm_r`/`forearm_l`.
    from .hand_parts import (
        bake_hand_vertex_gradient,
        build_hand_mesh,
        compute_wrist_anchors,
        sample_skin_palette,
        split_hand_triangles,
    )

    indices_body_core = indices_body
    indices_hand_r: np.ndarray | None = None
    indices_hand_l: np.ndarray | None = None
    extra_parts: list[dict[str, Any]] = []
    skin_tint: list[float] | None = None
    skin_palette: dict[str, list[float]] | None = None
    wrist_anchors: dict[str, dict[str, Any]] = {}

    rj_hdr = hdr.get("rest_joints") or {}
    hs = hdr.get("hand_slots")
    bone_r: int | None = None
    bone_l: int | None = None
    h_turn = 0.0
    if isinstance(hs, dict) and (int(hs.get("hand_r_count", 0)) > 0 or int(hs.get("hand_l_count", 0)) > 0):
        bc_end = int(hs["body_core_end"])
        hr_s, hr_n = int(hs["hand_r_start"]), int(hs["hand_r_count"])
        hl_s, hl_n = int(hs["hand_l_start"]), int(hs["hand_l_count"])
        bo_end = int(hdr.get("body_only_indices", collar_end))
        indices_body_core = np.concatenate([indices[:bc_end], indices[bo_end:collar_end]])
        indices_hand_r = indices[hr_s : hr_s + hr_n]
        indices_hand_l = indices[hl_s : hl_s + hl_n]
        bone_r = int(hs["bone_r"])
        bone_l = int(hs["bone_l"])
        skin_tint = [float(c) for c in hs.get("skin_tint", [0.62, 0.41, 0.32])]
        if isinstance(hs.get("skin_palette"), dict):
            skin_palette = hs["skin_palette"]
        if isinstance(hs.get("wrist_anchors"), dict):
            wrist_anchors = {
                s: {
                    "center": np.asarray(a["center"], dtype=np.float64),
                    "rx": float(a["rx"]),
                    "rz": float(a["rz"]),
                    "hand_len": float(a.get("hand_len", 0.165)),
                    "hand_width": float(a.get("hand_width", 0.105)),
                }
                for s, a in hs["wrist_anchors"].items()
            }
        h_turn = float(hs.get("hand_turn_deg", 0.0))
    elif all(k in rj_hdr for k in ("r_elbow", "r_wrist", "l_elbow", "l_wrist")):
        bo_end = int(hdr.get("body_only_indices", collar_end))
        F_bo = indices[:bo_end].reshape((-1, 3))
        hr_m, hl_m, h_bones = split_hand_triangles(V_rest, F_bo, bone_ids, bone_weights, rj_hdr, raw_bone_names)
        if h_bones and (bool(hr_m.any()) or bool(hl_m.any())):
            bc_m = (~hr_m) & (~hl_m)
            indices_body_core = np.concatenate([F_bo[bc_m].reshape(-1), indices[bo_end:collar_end]])
            indices_hand_r = F_bo[hr_m].reshape(-1)
            indices_hand_l = F_bo[hl_m].reshape(-1)
            bone_r = int(h_bones["bone_r"])
            bone_l = int(h_bones["bone_l"])
            skin_palette = sample_skin_palette(V_rest, fallback_rgb, bone_ids, bone_weights, rj_hdr, raw_bone_names)
            skin_tint = skin_palette["mid"]
            wrist_anchors = compute_wrist_anchors(V_rest, F_bo, bc_m, hr_m, hl_m, rj_hdr, hand_turn_deg=h_turn)

    if bone_r is not None and bone_l is not None and all(k in rj_hdr for k in ("r_elbow", "r_wrist", "l_elbow", "l_wrist")):
        skin_rgba = [*(skin_tint or [0.62, 0.41, 0.32]), 1.0]
        for kind in ("fist", "open"):
            for side, bi in (("r", bone_r), ("l", bone_l)):
                pv, pn, pf, prgb, _ = build_hand_mesh(
                    kind,
                    elbow=np.asarray(rj_hdr[f"{side}_elbow"], dtype=np.float64),
                    wrist=np.asarray(rj_hdr[f"{side}_wrist"], dtype=np.float64),
                    side=side,
                    height_m=height_m,
                    hand_turn_deg=h_turn,
                    anchor=wrist_anchors.get(side),
                )
                extra_parts.append({
                    "name": f"{kind}_{side}",
                    "bone": bi,
                    "V": pv,
                    "N": pn,
                    "F": pf,
                    "shade": bake_hand_vertex_gradient(pn, prgb, skin_palette),
                    "base_color": skin_rgba,
                })

    glb_bytes, slot_map = _build_vdtm_glb(
        V_rest, N_rest, bone_ids, bone_weights, indices_body_core, indices_head,
        rest_pivots, bbox_min, bbox_span, clips_data,
        bones=raw_bone_names, parents=bone_parents,
        indices_hand_r=indices_hand_r,
        indices_hand_l=indices_hand_l,
        extra_parts=extra_parts,
    )
    glb_name = f"{asset_name}.vdtm.glb"
    glb_path = out_dir / glb_name
    glb_path.write_bytes(glb_bytes)

    # Pack calibrated view color + 16-bit depth PNGs into 2D tiled atlases (`6x4` for 24 views)
    views = hdr["views"]
    n_views = len(views)
    cols = 6 if n_views == 24 else max(1, int(math.ceil(math.sqrt(n_views))))
    rows = max(1, int(math.ceil(n_views / cols)))
    tex_w = int(hdr["tex_width"])
    tex_h = int(hdr["tex_height"])
    depth_w = int(hdr["depth_width"])
    depth_h = int(hdr["depth_height"])

    color_atlas = Image.new("RGBA", (cols * tex_w, rows * tex_h), (0, 0, 0, 0))
    depth_atlas = Image.new("RGBA", (cols * depth_w, rows * depth_h), (0, 0, 0, 255))

    for ci in range(n_views):
        col = ci % cols
        row = ci // cols
        c_ref = hdr["view_color_chunks"][ci]
        c_im = Image.open(io.BytesIO(blob[c_ref["offset"] : c_ref["offset"] + c_ref["length"]])).convert("RGBA")
        if c_im.size != (tex_w, tex_h):
            c_im = c_im.resize((tex_w, tex_h), Image.LANCZOS)
        color_atlas.paste(c_im, (col * tex_w, row * tex_h))

        d_ref = hdr["view_depth_chunks"][ci]
        d_im = Image.open(io.BytesIO(blob[d_ref["offset"] : d_ref["offset"] + d_ref["length"]]))
        z16 = np.asarray(d_im, dtype=np.uint16)
        if z16.shape != (depth_h, depth_w):
            d_im = d_im.resize((depth_w, depth_h), Image.NEAREST)
            z16 = np.asarray(d_im, dtype=np.uint16)
        rgba = np.zeros((depth_h, depth_w, 4), dtype=np.uint8)
        rgba[:, :, 0] = (z16 >> 8).astype(np.uint8)
        rgba[:, :, 1] = (z16 & 0xFF).astype(np.uint8)
        rgba[:, :, 3] = 255
        depth_atlas.paste(Image.fromarray(rgba, "RGBA"), (col * depth_w, row * depth_h))

    color_name = f"{asset_name}.vdtm_color.png"
    depth_name = f"{asset_name}.vdtm_depth.png"
    color_path = out_dir / color_name
    depth_path = out_dir / depth_name
    color_atlas.save(color_path, format="PNG", optimize=True)
    depth_atlas.save(depth_path, format="PNG", optimize=True)

    fallback_name: str | None = None
    fallback_bytes_disk = 0
    fallback_bytes_vram = 0
    if fallback_rgb is not None and len(fallback_rgb) == len(V_rest) and len(V_rest) > 0:
        fb_vol_im = _bake_fallback_volume_rgba(V_rest, fallback_rgb, bbox_min, bbox_max, grid_n=32)
        fallback_name = f"{asset_name}.vdtm_fallback.png"
        fb_path = out_dir / fallback_name
        fb_vol_im.save(fb_path, format="PNG", optimize=True)
        fallback_bytes_disk = fb_path.stat().st_size
        fallback_bytes_vram = fb_vol_im.width * fb_vol_im.height * 4

    yaw0_deg = float(views[0]["yaw_deg"]) if n_views > 0 else 0.0
    yaw_step_deg = float(views[1]["yaw_deg"] - views[0]["yaw_deg"]) if n_views > 1 else (-360.0 / max(n_views, 1))
    uv_min = [float(views[0]["uv_min"][0]), float(views[0]["uv_min"][1])] if n_views > 0 else [0.0, 0.0]
    uv_max = [float(views[0]["uv_max"][0]), float(views[0]["uv_max"][1])] if n_views > 0 else [1.0, 1.0]

    meta: dict[str, Any] = {
        "format": "rvdtm-engine-v1",
        "mesh": glb_name,
        "color": color_name,
        "depth": depth_name,
        "height_m": round(height_m, 6),
        "floor_y": round(floor_y, 6),
        "views": n_views,
        "grid": [cols, rows],
        "yaw0_deg": round(yaw0_deg, 4),
        "yaw_step_deg": round(yaw_step_deg, 4),
        "pitch_deg": round(float(hdr["pitch_deg"]), 4),
        "target": [round(float(x), 6) for x in hdr["target"]],
        "ortho_scale": round(float(hdr["ortho_scale"]), 6),
        "uv_min": [round(uv_min[0], 6), round(uv_min[1], 6)],
        "uv_max": [round(uv_max[0], 6), round(uv_max[1], 6)],
        "z_min": round(float(hdr["z_min"]), 6),
        "z_max": round(float(hdr["z_max"]), 6),
        "bbox_min": [round(float(x), 6) for x in bbox_min],
        "bbox_max": [round(float(x), 6) for x in bbox_max],
        "bbox_span": round(bbox_span, 6),
        "sharpness": round(float(sharpness), 4),
        "clips": clip_names,
        "slots": {
            "body": slot_map.get("body", 0),
            "head": slot_map.get("head", slot_map.get("body", 0)),
            **{k: v for k, v in slot_map.items() if k not in ("body", "head")},
        },
    }
    if skin_tint is not None:
        meta["skin_tint"] = [round(float(c), 4) for c in skin_tint]
    if skin_palette is not None:
        meta["skin_palette"] = skin_palette
    if fallback_name is not None:
        meta["fallback"] = fallback_name
    if isinstance(hdr.get("rest_joints"), dict) and "neck" in hdr["rest_joints"]:
        meta["neck_pos"] = [round(float(x), 6) for x in hdr["rest_joints"]["neck"]]
    if isinstance(hdr.get("sockets"), list) and hdr["sockets"]:
        bones_list = list(hdr.get("bones") or VDTM_BONES)
        sock_out: list[dict[str, Any]] = []
        for s in hdr["sockets"]:
            bi = int(s.get("bone_index", 0))
            sock_out.append({
                "name": str(s["name"]),
                "bone_index": bi,
                "bone": bones_list[bi] if 0 <= bi < len(bones_list) else "",
                "rest_pos": [round(float(x), 6) for x in s["rest_pos"]],
                "rest_dir": [round(float(x), 6) for x in s.get("rest_dir", [0.0, 1.0, 0.0])],
            })
        meta["sockets"] = sock_out
    if wardrobe:
        meta["wardrobe"] = wardrobe

    face_bytes_disk = 0
    face_bytes_vram = 0
    face_hdr = hdr.get("face")
    if isinstance(face_hdr, dict) and "chunk" in face_hdr:
        fc = face_hdr["chunk"]
        face_png_bytes = blob[int(fc["offset"]) : int(fc["offset"]) + int(fc["length"])]
        face_name = f"{asset_name}.vdtm_face.png"
        face_path = out_dir / face_name
        face_path.write_bytes(face_png_bytes)
        face_bytes_disk = len(face_png_bytes)
        face_bytes_vram = int(face_hdr["width"]) * int(face_hdr["height"]) * 4
        meta["face"] = {
            "atlas": face_name,
            "center": [round(float(x), 6) for x in face_hdr["center"]],
            "ortho_scale": round(float(face_hdr["ortho_scale"]), 6),
            "split_v": round(float(face_hdr.get("split_v", 0.47)), 6),
            "grid": [int(x) for x in face_hdr.get("grid", [4, 2])],
            "cell_names": list(face_hdr.get("cell_names", [])),
        }

    json_name = f"{asset_name}.vdtm"
    json_path = out_dir / json_name
    json_path.write_text(json.dumps(meta, indent=2) + "\n")

    disk_bytes = (
        glb_path.stat().st_size
        + color_path.stat().st_size
        + depth_path.stat().st_size
        + json_path.stat().st_size
        + fallback_bytes_disk
        + face_bytes_disk
    )
    vram_bytes = (
        len(V_rest) * 48
        + len(indices) * 2
        + (cols * tex_w) * (rows * tex_h) * 4
        + (cols * depth_w) * (rows * depth_h) * 4
        + fallback_bytes_vram
        + face_bytes_vram
    )
    rep: dict[str, Any] = {
        "status": "ok",
        "name": asset_name,
        "descriptor": str(json_path),
        "mesh": str(glb_path),
        "color": str(color_path),
        "depth": str(depth_path),
        "disk_bytes": disk_bytes,
        "disk_mb": round(disk_bytes / (1024 * 1024), 3),
        "vram_mb": round(vram_bytes / (1024 * 1024), 3),
        "vertices": len(V_rest),
        "body_tris": len(indices_body) // 3,
        "head_tris": len(indices_head) // 3,
        "views": n_views,
        "grid": [cols, rows],
        "color_atlas_size": [cols * tex_w, rows * tex_h],
        "depth_atlas_size": [cols * depth_w, rows * depth_h],
        "clips": clip_names,
        "seconds": round(time.monotonic() - t0, 2),
    }
    if "face" in meta:
        rep["face"] = str(out_dir / meta["face"]["atlas"])
    return rep


# --- Straight-On Animated Face Fusion (`puppet-studio orbit vdtm-face`) -------------------------

# Canonical 4x2 combinatorial expression & viseme sheet.
# Eyes/brows above `split_v` and mouth visemes below `split_v` mix freely across a pixel-identical nose bridge.
FACE_CELLS: tuple[tuple[str, str, str], ...] = (
    ("neutral", "none", ""),
    (
        "blink",
        "eyes",
        "Edit only her eyes: close both eyes gently in a relaxed natural blink with smooth closed eyelids "
        "and dark curved eyelashes, keeping eyebrows calm and natural.",
    ),
    (
        "talk_ah",
        "mouth",
        "Edit only the mouth: open the mouth naturally into a clear mid-speech 'AH' vowel shape, "
        "showing a glimpse of upper teeth and dark open mouth interior while speaking.",
    ),
    (
        "talk_oh",
        "mouth",
        "Edit only the mouth: shape the lips into a neat rounded pursed 'OH / OO' speaking vowel "
        "with a small oval dark opening in the center of the lips.",
    ),
    (
        "talk_ee",
        "mouth",
        "Edit only the mouth: part the lips slightly wide into a crisp speaking 'EE / IH' vowel shape, "
        "showing a clean narrow line of upper and lower teeth while speaking.",
    ),
    (
        "smile",
        "both",
        "Give a warm confident friendly expression: gentle happy slightly crinkled eyes with softly "
        "lifted eyebrows, and a warm genuine smile.",
    ),
    (
        "angry",
        "both",
        "Give a fierce determined angry battle expression: sharply furrowed lowered eyebrows knitted "
        "together, intense narrowed eyes glaring forward, and a tense grimacing frown with clenched teeth slightly visible.",
    ),
    (
        "surprised",
        "both",
        "Give an alert surprised expression: eyebrows raised high, eyes opened wide with clear bright "
        "sclera around the irises, and the mouth open in a small startled 'O' gasp.",
    ),
)


DEFAULT_FACE_PIXEL_LORA = "k2-pixel128.safetensors"

# Concise per-cell expression cues used during the Krea 2 Turbo pixel/style harmonization pass
# so per-cell img2img preserves open mouths, clenched teeth, closed blinks, and wide surprised eyes.
FACE_STYLE_CUES: dict[str, str] = {
    "neutral": "calm neutral expression with closed lips and steady eyes",
    "blink": "relaxed natural blink with gently closed eyelids and closed lips",
    "talk_ah": "speaking with open mouth showing upper teeth",
    "talk_oh": "speaking with rounded pursed lips and small oval open mouth",
    "talk_ee": "speaking with parted lips showing upper and lower teeth",
    "smile": "warm friendly smile with gently crinkled eyes",
    "angry": "fierce angry expression with furrowed eyebrows and clenched teeth frown",
    "surprised": "shocked surprised expression with raised eyebrows, wide open eyes, and open mouth gasp",
}


def _stylize_face_cells_krea2(
    cells_dir: Path,
    comfy_host: str,
    *,
    seed: int = 7100,
    denoise: float = 0.20,
    style_strength: float = 0.50,
    pixel_lora: str | None = DEFAULT_FACE_PIXEL_LORA,
    pixel_strength: float = 0.45,
    steps: int = 8,
) -> list[np.ndarray]:
    """Run a fast per-cell 512x512 Krea 2 Turbo img2img pass (house gouache style LoRA + optional
    pixel-art LoRA) over the 8 Qwen face cells so they share the retro painterly/pixel texel look
    of the surrounding VDTM body/hair while preserving every expression shape."""
    from . import comfy
    from .poselock_ref import KREA_CLIP, KREA_UNET, KREA_VAE, STYLE_LORA

    styled_dir = cells_dir / "styled"
    styled_dir.mkdir(parents=True, exist_ok=True)
    use_pixel = bool(pixel_lora and pixel_lora.lower() != "none" and pixel_strength > 0.0)
    use_style = style_strength > 0.0
    styled_cells: list[np.ndarray] = []

    for idx, (cname, _, _) in enumerate(FACE_CELLS):
        src_path = cells_dir / f"{idx:02d}_{cname}.png"
        if not src_path.exists():
            raise FileNotFoundError(f"Missing raw face cell {src_path} for style pass.")
        out_path = styled_dir / f"{idx:02d}_{cname}.png"
        uploaded = comfy.upload(comfy_host, src_path)
        cue = FACE_STYLE_CUES.get(cname, "expressive portrait")
        pixel_phrase = "retro fantasy RPG pixel art character portrait, subtle pixel art clusters, " if use_pixel else "retro fantasy RPG character portrait, "
        prompt = (
            f"rd_gouache, {pixel_phrase}{cue}, chunky painterly gouache brushwork, "
            "warm earthy palette, exact same face and expression"
        )
        g: dict[str, Any] = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": KREA_UNET, "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": KREA_CLIP, "type": "krea2", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": KREA_VAE}},
        }
        model_ref: list[Any] = ["1", 0]
        if use_style:
            g["4"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": model_ref, "lora_name": STYLE_LORA, "strength_model": float(style_strength)},
            }
            model_ref = ["4", 0]
        if use_pixel:
            g["5"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": model_ref, "lora_name": str(pixel_lora), "strength_model": float(pixel_strength)},
            }
            model_ref = ["5", 0]
        g.update({
            "6": {"class_type": "LoadImage", "inputs": {"image": uploaded}},
            "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["3", 0]}},
            "8": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
            "9": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["8", 0]}},
            "10": {
                "class_type": "KSampler",
                "inputs": {
                    "model": model_ref,
                    "positive": ["8", 0],
                    "negative": ["9", 0],
                    "latent_image": ["7", 0],
                    # Fixed seed across all 8 cells keeps pixel/brush grain locked across visemes.
                    "seed": int(seed),
                    "steps": int(steps),
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": float(denoise),
                },
            },
            "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
            "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": f"vdtm_face_style_{idx:02d}_{cname}"}},
        })
        comfy.run(comfy_host, g, out_path, timeout_s=90)
        styled_cells.append(np.asarray(Image.open(out_path).convert("RGB"), dtype=np.uint8))

    return styled_cells


def _measure_face_feature_bounds(cells_rgb: list[np.ndarray]) -> dict[str, float] | None:
    """Measure empirical eye & mouth UV extents from expression-vs-neutral pixel diffs."""
    if len(cells_rgb) < 2:
        return None
    neu = cells_rgb[0].astype(np.float32)
    h, w = neu.shape[:2]
    eye_diff = np.zeros((h, w), dtype=np.float32)
    mouth_diff = np.zeros((h, w), dtype=np.float32)
    for idx, cell in enumerate(cells_rgb[1:], start=1):
        d = np.abs(cell.astype(np.float32) - neu).mean(axis=2)
        mask_kind = FACE_CELLS[idx][1] if idx < len(FACE_CELLS) else "both"
        if mask_kind == "eyes":
            eye_diff = np.maximum(eye_diff, d)
        elif mask_kind == "mouth":
            mouth_diff = np.maximum(mouth_diff, d)
        else:
            # Split combined cells (smile, angry, surprised) around mid-nose (~0.47)
            mid = int(round(0.47 * h))
            eye_diff[:mid] = np.maximum(eye_diff[:mid], d[:mid])
            mouth_diff[mid:] = np.maximum(mouth_diff[mid:], d[mid:])

    # Ignore fringe noise outside the central portrait area
    ey_m = eye_diff > 15.0
    ey_m[: int(0.15 * h), :] = False
    ey_m[int(0.52 * h) :, :] = False
    ey_m[:, : int(0.25 * w)] = False
    ey_m[:, int(0.75 * w) :] = False

    mo_m = mouth_diff > 16.0
    mo_m[: int(0.44 * h), :] = False
    mo_m[int(0.80 * h) :, :] = False
    mo_m[:, : int(0.30 * w)] = False
    mo_m[:, int(0.70 * w) :] = False

    if not np.any(ey_m) or not np.any(mo_m):
        return None
    ey, ex = np.nonzero(ey_m)
    my, mx = np.nonzero(mo_m)
    eye_v0, eye_v1 = float(ey.min()) / h, float(ey.max()) / h
    eye_u0, eye_u1 = float(ex.min()) / w, float(ex.max()) / w
    mouth_v0, mouth_v1 = float(my.min()) / h, float(my.max()) / h
    mouth_u0, mouth_u1 = float(mx.min()) / w, float(mx.max()) / w
    split_v = float(np.clip(0.5 * (eye_v1 + mouth_v0), 0.44, 0.54))
    return {
        "eye_v0": eye_v0,
        "eye_v1": eye_v1,
        "eye_u0": eye_u0,
        "eye_u1": eye_u1,
        "mouth_v0": mouth_v0,
        "mouth_v1": mouth_v1,
        "mouth_u0": mouth_u0,
        "mouth_u1": mouth_u1,
        "split_v": split_v,
    }


def _interior_face_alpha(
    res: int,
    *,
    feather_sigma: float = 14.0,
    bounds: dict[str, float] | None = None,
) -> np.ndarray:
    """Smooth interior-face oval alpha strictly inside painted jaw/ear/hairline ink contours,
    automatically expanding vertically/horizontally when expression cells extend past defaults
    so open mouths (`talk_ah`, `talk_oh`, `surprised`) and raised brows are never clipped."""
    from PIL import ImageDraw
    from scipy.ndimage import gaussian_filter

    v_top = 0.215
    v_bot = 0.606
    u_half = 0.142
    if bounds is not None:
        v_top = min(v_top, max(0.165, bounds["eye_v0"] - 0.055))
        v_bot = max(v_bot, min(0.745, bounds["mouth_v1"] + 0.058))
        req_u = max(0.5 - bounds["eye_u0"], bounds["eye_u1"] - 0.5, 0.5 - bounds["mouth_u0"], bounds["mouth_u1"] - 0.5)
        u_half = max(u_half, min(0.185, req_u + 0.012))

    # Build symmetric face oval scaled smoothly from [v_top .. v_bot] and width 2*u_half
    span_v = v_bot - v_top
    def _oval(vt: float, vb: float, uh: float) -> list[tuple[float, float]]:
        sv = vb - vt
        # Normalized face-shield profile (narrower toward chin, widest at temples/cheeks)
        prof = [
            (0.000, 0.000),
            (0.648, 0.059),
            (0.915, 0.212),
            (1.000, 0.409),
            (0.880, 0.614),
            (0.648, 0.811),
            (0.352, 0.954),
            (0.000, 1.000),
        ]
        pts = [(0.5 + xu * uh, vt + yv * sv) for xu, yv in prof]
        pts += [(0.5 - xu * uh, vt + yv * sv) for xu, yv in reversed(prof[1:-1])]
        return pts

    poly_uv = _oval(v_top, v_bot, u_half)
    mask_im = Image.new("L", (res, res), 0)
    ImageDraw.Draw(mask_im).polygon([(u * res, v * res) for u, v in poly_uv], fill=255)
    sigma_scaled = feather_sigma * (res / 512.0)
    alpha_f = gaussian_filter(np.asarray(mask_im, dtype=np.float32) / 255.0, sigma=sigma_scaled)
    alpha_f = np.clip(alpha_f * 1.32, 0.0, 1.0)

    clip_poly = _oval(max(0.145, v_top - 0.030), min(0.780, v_bot + 0.026), min(0.210, u_half + 0.024))
    clip_im = Image.new("L", (res, res), 0)
    ImageDraw.Draw(clip_im).polygon([(u * res, v * res) for u, v in clip_poly], fill=255)
    clip_f = gaussian_filter(np.asarray(clip_im, dtype=np.float32) / 255.0, sigma=3.5 * (res / 512.0))
    return np.clip(alpha_f * clip_f, 0.0, 1.0)


def _laplacian_energy(rgb: np.ndarray) -> float:
    """High-frequency brushstroke/edge energy inside the central face crop."""
    from scipy.ndimage import laplace

    h, w = rgb.shape[:2]
    crop = rgb[int(0.24 * h) : int(0.60 * h), int(0.35 * w) : int(0.65 * w), :].mean(axis=2)
    return float(np.std(laplace(crop.astype(np.float32))))


def _skin_stats(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median RGB and dark-floor percentile of cheek/forehead skin & dark strokes."""
    h, w = arr.shape[:2]
    p1 = arr[int(0.42 * h) : int(0.48 * h), int(0.38 * w) : int(0.45 * w)].reshape(-1, 3)
    p2 = arr[int(0.42 * h) : int(0.48 * h), int(0.55 * w) : int(0.62 * w)].reshape(-1, 3)
    p3 = arr[int(0.22 * h) : int(0.27 * h), int(0.42 * w) : int(0.58 * w)].reshape(-1, 3)
    skin = np.concatenate([p1, p2, p3], axis=0)
    face_box = arr[int(0.24 * h) : int(0.60 * h), int(0.35 * w) : int(0.65 * w)].reshape(-1, 3)
    dark_floor = np.percentile(face_box, 4, axis=0)
    return np.median(skin, axis=0), dark_floor


def _harmonize_face_cells(
    cells_rgb: list[np.ndarray],
    raw_vdtm_head: np.ndarray,
    *,
    skin_match: float = 0.80,
    detail_match: float = 0.55,
    feather_sigma: float = 14.0,
    feat_bounds: dict[str, float] | None = None,
    skip_blur: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Harmonize generated face cells in skin tone, black-floor contrast, and brush sharpness
    to the surrounding VDTM head painting so straight-on fusion avoids pasted-on dissonance."""
    from scipy.ndimage import gaussian_filter

    res = cells_rgb[0].shape[0]
    raw_resized = np.asarray(
        Image.fromarray(raw_vdtm_head.astype(np.uint8), "RGB").resize((res, res), Image.LANCZOS),
        dtype=np.float32,
    )
    neu = cells_rgb[0].astype(np.float32)

    raw_skin, raw_dark = _skin_stats(raw_resized)
    neu_skin, neu_dark = _skin_stats(neu)
    raw_gain = np.clip(raw_skin / np.maximum(neu_skin, 1.0), 0.80, 1.22)
    gain = 1.0 + float(np.clip(skin_match, 0.0, 1.0)) * (raw_gain - 1.0)

    # Measure high-frequency edge sharpness ratio between VDTM head and generated portrait.
    # When portrait ink is noticeably sharper than the surrounding VDTM head (and not already
    # stylized by the pixel/gouache pass), apply gentle proportional micro-softening.
    e_raw = _laplacian_energy(raw_resized)
    e_neu = max(_laplacian_energy(neu), 1e-4)
    sharp_ratio = e_neu / max(e_raw, 1e-4)
    dm = float(np.clip(detail_match, 0.0, 1.0))
    blur_sigma = 0.0
    if not skip_blur and dm > 0.01 and sharp_ratio > 1.15:
        # Smooth, bounded softening: ~0.9-1.6 px at 512px (proportionally scaled to `res`)
        blur_sigma = min(2.1, 0.55 * math.log2(sharp_ratio) * dm * 1.45) * (res / 512.0)

    # Gently lift pure-black vector lines toward the VDTM head's warm ink floor
    dark_lift = np.maximum(0.0, raw_dark - neu_dark) * (0.55 * dm)
    # Subtle painterly contrast blending (keeps eyes/lips crisp while easing harsh cheek-to-ink contrast)
    contrast_keep = 1.0 - 0.14 * dm

    if feat_bounds is None:
        feat_bounds = _measure_face_feature_bounds(cells_rgb)
    alpha_f = _interior_face_alpha(res, feather_sigma=feather_sigma, bounds=feat_bounds)
    alpha_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)

    cols, rows = 4, 2
    atlas = np.zeros((res * rows, res * cols, 4), dtype=np.uint8)
    for i, rgb_u8 in enumerate(cells_rgb):
        arr = rgb_u8.astype(np.float32)
        if blur_sigma > 0.12:
            # Blend softened brush layer while retaining a subtle crispness core in eyes/mouth
            soft = np.stack([gaussian_filter(arr[..., c], sigma=blur_sigma) for c in range(3)], axis=-1)
            arr = arr * (1.0 - 0.78 * dm) + soft * (0.78 * dm)
        arr = arr * gain[None, None, :]
        arr = neu_skin[None, None, :] * gain[None, None, :] + (arr - neu_skin[None, None, :] * gain[None, None, :]) * contrast_keep
        arr = arr + dark_lift[None, None, :] * np.clip(1.0 - arr / 110.0, 0.0, 1.0)

        col, row = i % cols, i // cols
        atlas[row * res : (row + 1) * res, col * res : (col + 1) * res, :3] = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        atlas[row * res : (row + 1) * res, col * res : (col + 1) * res, 3] = alpha_u8

    stats = {
        "raw_skin_rgb": [round(float(x), 1) for x in raw_skin],
        "neutral_skin_rgb": [round(float(x), 1) for x in neu_skin],
        "skin_gain": [round(float(x), 3) for x in gain],
        "laplacian_ratio": round(float(sharp_ratio), 3),
        "blur_sigma_px": round(float(blur_sigma), 3),
        "detail_match": round(dm, 3),
        "skin_match": round(float(skin_match), 3),
    }
    return atlas, stats


def _fit_face_registration_3d(
    V_rest: np.ndarray,
    N_rest: np.ndarray,
    cells_512: list[np.ndarray],
    base_center: list[float],
    base_ortho: float,
) -> tuple[list[float], float, float] | None:
    """Anchor `(center_x, center_y, ortho_scale)` directly to the 3D proxy head's nose tip and
    lower jaw/chin bend so the painted nose sits on the 3D nose and the jawline follows the 3D bend."""
    bounds = _measure_face_feature_bounds(cells_512)
    if bounds is None or len(V_rest) < 64:
        return None

    ymax = float(V_rest[:, 1].max())
    h_fig = max(0.2, ymax - float(V_rest[:, 1].min()))
    # 1. Symmetric 3D nose tip centroid (top-Z cluster on front head midline)
    front_mid = (
        (V_rest[:, 1] > ymax - 0.18 * h_fig)
        & (np.abs(V_rest[:, 0] - float(base_center[0])) < 0.032)
        & (V_rest[:, 2] > float(base_center[2]) + 0.02)
    )
    if int(front_mid.sum()) < 8:
        return None
    fh = V_rest[front_mid]
    top_k = np.argsort(fh[:, 2])[-min(10, len(fh)) :]
    nose_3d = fh[top_k].mean(axis=0)

    # Refine nose X gently with bilateral front jaw midline so a slightly off-center remesh
    # vertex on the nose tip never skews left/right symmetry.
    jaw_band = (
        (V_rest[:, 1] < nose_3d[1] - 0.025)
        & (V_rest[:, 1] > nose_3d[1] - 0.085)
        & (V_rest[:, 2] > nose_3d[2] - 0.045)
        & (N_rest[:, 1] < -0.25)
    )
    if int(jaw_band.sum()) >= 8:
        jx = V_rest[jaw_band, 0]
        jaw_mid_x = 0.5 * (float(np.percentile(jx, 5)) + float(np.percentile(jx, 95)))
        nose_x = 0.55 * float(nose_3d[0]) + 0.45 * jaw_mid_x
    else:
        nose_x = float(nose_3d[0])

    # 2. Front chin bend (lowest forward-of-neck point where normal turns downward)
    chin_zone = (
        (V_rest[:, 1] < nose_3d[1] - 0.030)
        & (V_rest[:, 1] > nose_3d[1] - 0.090)
        & (np.abs(V_rest[:, 0] - nose_x) < 0.024)
        & (V_rest[:, 2] > nose_3d[2] - 0.036)
    )
    if int(chin_zone.sum()) < 4:
        return None
    cz_v = V_rest[chin_zone]
    cz_n = N_rest[chin_zone]
    bend_m = (cz_n[:, 1] < -0.25) & (cz_n[:, 1] > -0.82)
    chin_bend_3d = cz_v[bend_m][np.argmin(cz_v[bend_m][:, 1])] if np.any(bend_m) else cz_v[np.argmin(cz_v[:, 1])]
    dy_3d = float(nose_3d[1] - chin_bend_3d[1])
    if dy_3d < 0.035 or dy_3d > 0.12:
        return None

    # 3. 2D painted face landmarks using pure blink-cell eye centroid + pure talk-cell mouth centroid
    #    (immune to brow/hair fringe pixels in angry/surprised cells).
    neu = cells_512[0].astype(np.float32)
    h_im, w_im = neu.shape[:2]
    eye_d = np.abs(cells_512[1].astype(np.float32) - neu).mean(axis=2) if len(cells_512) > 1 else np.zeros((h_im, w_im), dtype=np.float32)
    eye_d[: int(0.22 * h_im), :] = 0.0
    eye_d[int(0.50 * h_im) :, :] = 0.0
    eye_d[:, : int(0.28 * w_im)] = 0.0
    eye_d[:, int(0.72 * w_im) :] = 0.0
    ey, ex = np.nonzero(eye_d > 14.0)

    mouth_d = np.zeros((h_im, w_im), dtype=np.float32)
    for mi in (2, 3, 4):
        if mi < len(cells_512):
            mouth_d = np.maximum(mouth_d, np.abs(cells_512[mi].astype(np.float32) - neu).mean(axis=2))
    mouth_d[: int(0.48 * h_im), :] = 0.0
    mouth_d[int(0.72 * h_im) :, :] = 0.0
    mouth_d[:, : int(0.32 * w_im)] = 0.0
    mouth_d[:, int(0.68 * w_im) :] = 0.0
    my, mx = np.nonzero(mouth_d > 16.0)

    if len(ey) < 16 or len(my) < 16:
        return None
    u_eye_mid = float(ex.mean()) / float(w_im)
    u_mouth_mid = float(mx.mean()) / float(w_im)
    u_nose_2d = 0.5 * (u_eye_mid + u_mouth_mid)
    v_eye_2d = float(ey.mean()) / float(h_im)
    v_mouth_2d = float(my.mean()) / float(h_im)
    v_nose_2d = v_eye_2d + 0.54 * (v_mouth_2d - v_eye_2d)

    lum = neu.mean(axis=2)
    u0 = max(0, int((u_nose_2d - 0.04) * w_im))
    u1 = min(w_im, int((u_nose_2d + 0.04) * w_im))
    pv0 = max(0, int((v_mouth_2d + 0.06) * h_im))
    pv1 = min(h_im, int(min(0.84, v_mouth_2d + 0.22) * h_im))
    if pv1 - pv0 < 10 or u1 <= u0:
        return None
    strip = lum[pv0:pv1, u0:u1].mean(axis=1)
    v_chin_2d = (pv0 + int(np.argmax(strip[:-4] - strip[4:])) + 2) / float(h_im)
    dv_2d = v_chin_2d - v_nose_2d
    if dv_2d < 0.12 or dv_2d > 0.36:
        return None

    ortho_fit = float(np.clip(dy_3d / dv_2d, base_ortho * 0.80, base_ortho * 1.18))
    cx_fit = nose_x - (u_nose_2d - 0.5) * ortho_fit
    cy_fit = float(nose_3d[1]) + (v_nose_2d - 0.5) * ortho_fit
    cz_fit = float(base_center[2])
    return [cx_fit, cy_fit, cz_fit], ortho_fit, 1.0


def _fit_face_registration(
    raw_head: np.ndarray,
    neutral_head: np.ndarray,
    base_center: list[float],
    base_ortho: float,
) -> tuple[list[float], float, float]:
    """Sub-pixel 3-parameter `(center_x, center_y, ortho_scale)` registration maximizing normalized
    cross-correlation between the generated neutral face features and the raw frontal VDTM head."""
    res = 128
    r_lum = np.asarray(Image.fromarray(raw_head.astype(np.uint8), "RGB").resize((res, res), Image.LANCZOS), dtype=np.float32).mean(axis=2)
    n_im = Image.fromarray(neutral_head.astype(np.uint8), "RGB")

    # Compare inside the eyes-to-mouth core (`u=[0.36..0.64]`, `v=[0.31..0.60]`, excluding forehead/hairline)
    # using Sobel-like vertical edge energy so dark eye/mouth horizontals lock tightly without skin bias.
    y0, y1, x0, x1 = int(0.31 * res), int(0.60 * res), int(0.36 * res), int(0.64 * res)
    r_gy = np.abs(np.diff(r_lum, axis=0, prepend=r_lum[:1, :]))
    ref = r_gy[y0:y1, x0:x1]
    ref = ref - ref.mean()
    ref_n = float(np.linalg.norm(ref)) + 1e-6

    best_score = -1e9
    best_scale = 1.0
    best_dx_uv = 0.0
    best_dy_uv = 0.0
    for sc in np.linspace(0.92, 1.28, 13):
        nw = max(8, int(round(res * sc)))
        s_lum = np.asarray(n_im.resize((nw, nw), Image.LANCZOS), dtype=np.float32).mean(axis=2)
        s_gy = np.abs(np.diff(s_lum, axis=0, prepend=s_lum[:1, :]))
        for dy_px in range(-8, 9):
            oy = (nw - res) // 2 + dy_px
            if oy + y0 < 0 or oy + y1 > nw:
                continue
            for dx_px in range(-6, 7):
                ox = (nw - res) // 2 + dx_px
                if ox + x0 < 0 or ox + x1 > nw:
                    continue
                cand = s_gy[oy + y0 : oy + y1, ox + x0 : ox + x1]
                cand = cand - cand.mean()
                score = float((ref * cand).sum()) / (ref_n * (float(np.linalg.norm(cand)) + 1e-6))
                if score > best_score:
                    best_score = score
                    best_scale = float(sc)
                    best_dx_uv = float(dx_px) / float(res)
                    best_dy_uv = float(dy_px) / float(res)

    fitted_ortho = base_ortho * best_scale
    fitted_center = [
        float(base_center[0] - best_dx_uv * base_ortho),
        float(base_center[1] + best_dy_uv * base_ortho),
        float(base_center[2]),
    ]
    return fitted_center, float(fitted_ortho), float(best_score)


def _find_qwen_edit_tool() -> Path:
    import os

    from .wardrobe import REPO_ROOT

    root = Path(os.environ.get("ASSET_PIPELINE", REPO_ROOT.parent / "asset-pipeline"))
    tool = root / "tools/texture-edit/qwen_edit.py"
    if not tool.exists():
        raise FileNotFoundError(
            f"Qwen edit tool not found at {tool}; set ASSET_PIPELINE to your asset-pipeline checkout."
        )
    return tool


def generate_vdtm_face(
    char_dir: Path,
    *,
    comfy_host: str | None = None,
    proxy_glb: Path | None = None,
    bank_dir: Path | None = None,
    cell_res: int = 128,
    detail_match: float = 0.55,
    skin_match: float = 0.80,
    feather_sigma: float = 14.0,
    seed: int = 7100,
    steps: int = 24,
    style_pass: bool = True,
    restylize: bool = False,
    style_denoise: float = 0.20,
    style_strength: float = 0.50,
    pixel_lora: str | None = DEFAULT_FACE_PIXEL_LORA,
    pixel_strength: float = 0.45,
    style_steps: int = 8,
    rebuild_atlas: bool = False,
    auto_register: bool = True,
) -> dict[str, Any]:
    """Generate (or re-harmonize) a calibrated 4x2 straight-on animated face/viseme fusion atlas
    for a Bone-Local VDTM character (`orbit/vdtm/face_atlas.png` + `face_calib.json`).

    By default runs a fast per-cell Krea 2 Turbo gouache + pixel-art harmonization pass over the
    512px Qwen cells and packs at `cell_res=128` (`512x256` atlas, 1:1 texel match with the 768px
    VDTM head). Registration & eye/mouth bounds are always measured on the raw un-styled Qwen cells.
    When `rebuild_atlas=True`, skips Qwen generation and reuses cached `face_cells/styled/` unless
    `restylize=True` (or cached styled cells are missing and `comfy_host` is provided).
    """
    import os
    from PIL import ImageDraw, ImageFilter

    t0 = time.monotonic()
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    vdir = char_dir / ORBIT_DIR / VDTM_DIR
    p_glb = proxy_glb or (vdir / "proxy.glb")
    if not p_glb.exists():
        raise FileNotFoundError(f"VDTM proxy mesh not found at {p_glb}; run `orbit vdtm-proxy` first.")

    cells_dir = vdir / "face_cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    raw_head_path = vdir / "face_raw_ortho.png"
    calib_path = vdir / "face_calib.json"
    atlas_path = vdir / "face_atlas.png"
    contact_path = vdir / "face_expressions_contact.png"

    # 1. Render calibrated straight-on orthographic head base (512x512) from full-res orbit cutouts
    gen_res = 512
    base_center: list[float]
    base_ortho: float
    if rebuild_atlas and raw_head_path.exists() and calib_path.exists():
        prev = json.loads(calib_path.read_text())
        base_center = list(prev.get("raw_center", prev["center"]))
        base_ortho = float(prev.get("raw_ortho_scale", prev["ortho_scale"]))
        raw_head_rgb = np.asarray(Image.open(raw_head_path).convert("RGB"), dtype=np.uint8)
    else:
        proxy = OrbitVDTMProxy(
            b_dir, p_glb, view_step=1, tex_res=1088, depth_res=512,
            cache_align=vdir / "aligned_mesh.npz",
        )
        head_vids = np.unique(proxy.F[proxy.head_tri_mask])
        hv = proxy.V_rest[head_vids]
        hmin, hmax = hv.min(0), hv.max(0)
        cx = 0.5 * (float(hmin[0]) + float(hmax[0]))
        cy = 0.5 * (float(hmin[1]) + float(hmax[1])) + 0.005
        cz = 0.5 * (float(hmin[2]) + float(hmax[2]))
        span = max(float(hmax[0] - hmin[0]), float(hmax[1] - hmin[1])) * 1.28
        base_center = [cx, cy, cz]
        base_ortho = span

        head_cam = make_ortho_camera(0.0, 0.0, base_center, base_ortho)
        _, t_hit, bary = rasterize_gbuffer(proxy.V_rest, proxy.F, head_cam, gen_res, cull_backface=True)
        ys, xs = np.nonzero(t_hit >= 0)
        R_id = np.broadcast_to(np.eye(3, dtype=np.float64), (len(proxy.V_rest), 3, 3)).copy()
        rgb = proxy._shade_vdtm_pixels(ys, xs, t_hit[ys, xs], bary, proxy.F, R_id, head_cam["v_to_cam"], sharpness=12.0)
        raw_head_rgb = np.full((gen_res, gen_res, 3), [56, 62, 72], dtype=np.uint8)
        raw_head_rgb[ys, xs] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        Image.fromarray(raw_head_rgb, "RGB").save(raw_head_path)

    split_v = 0.470

    # 2. Generate neutral + 7 masked expression/viseme cells via Qwen-Image-2.1 (unless --rebuild-atlas)
    if not rebuild_atlas:
        if not comfy_host:
            raise ValueError("vdtm-face requires --comfy HOST:PORT (or PUPPET_STUDIO_COMFY) unless --rebuild-atlas is set.")
        qwen_tool = _find_qwen_edit_tool()
        comfy_url = comfy_host if comfy_host.startswith("http") else f"http://{comfy_host}"
        q_env = {**os.environ, "COMFY_URL": comfy_url}

        refs: list[Path] = [raw_head_path]
        mv_front = vdir / "mv_front.png"
        if mv_front.exists():
            mvf = Image.open(mv_front).convert("RGBA")
            bg = Image.new("RGB", mvf.size, (56, 62, 72))
            bg.paste(mvf, mask=mvf.split()[3])
            mw, mh = bg.size
            ref_mv = vdir / "face_ref_mvfront.png"
            bg.crop((int(mw * 0.38), int(mh * 0.08), int(mw * 0.62), int(mh * 0.32))).resize((gen_res, gen_res), Image.LANCZOS).save(ref_mv)
            refs.append(ref_mv)
        src_png = char_dir / "source.png"
        if src_png.exists():
            src = Image.open(src_png).convert("RGB")
            sw, sh = src.size
            ref_src = vdir / "face_ref_source.png"
            src.crop((int(sw * 0.28), int(sh * 0.01), int(sw * 0.72), int(sh * 0.33))).resize((gen_res, gen_res), Image.LANCZOS).save(ref_src)
            refs.append(ref_src)

        neutral_raw_out = cells_dir / "00_neutral_raw.png"
        neutral_cmd = [sys.executable, str(qwen_tool)]
        for r in refs:
            neutral_cmd += ["--image", str(r)]
        neutral_cmd += [
            "--resolution", str(gen_res),
            "--steps", str(steps),
            "--seed", str(seed),
            "--prompt", (
                "Restore and repaint Picture 1 into a clean, straight-on eye-level close-up portrait of the "
                "exact character shown in Picture 2. Match the EXACT painterly gouache brushwork, ink thickness, "
                "soft matte shading, skin tone, and hand-painted texture of Picture 2 (not glossy or overly sharp). "
                "Keep the EXACT head outline, forehead height, eye positions, nose tip position, mouth position, "
                "jawline, neck, collar, and flat dark slate grey background (#383e48) pixel-aligned to Picture 1. "
                "Remove any vertical nose seam and dark under-chin smudge, painting symmetrical eyes looking straight "
                "forward and calm closed neutral lips."
            ),
            "--out", str(neutral_raw_out),
        ]
        done = subprocess.run(neutral_cmd, env=q_env, capture_output=True, text=True)
        if done.returncode != 0 or not neutral_raw_out.exists():
            raise RuntimeError(f"Qwen neutral face generation failed: {done.stderr[-800:] or done.stdout[-800:]}")

        # Gentle alignment scaling so portrait proportions fill the head proxy cleanly
        neu_im = Image.open(neutral_raw_out).convert("RGB")
        sx, sy, dy = 1.13, 1.11, -6
        nw, nh = int(round(gen_res * sx)), int(round(gen_res * sy))
        aligned = Image.new("RGB", (gen_res, gen_res), (56, 62, 72))
        aligned.paste(neu_im.resize((nw, nh), Image.LANCZOS), ((gen_res - nw) // 2, (gen_res - nh) // 2 + dy))
        neutral_path = cells_dir / "00_neutral.png"
        aligned.save(neutral_path)

        # Build clean eye/mouth masks with guaranteed untouched nose-bridge band around `split_v`
        def _box_mask(u0: float, v0: float, u1: float, v1: float, blur_px: int = 7) -> np.ndarray:
            im = Image.new("L", (gen_res, gen_res), 0)
            ImageDraw.Draw(im).rounded_rectangle(
                [int(u0 * gen_res), int(v0 * gen_res), int(u1 * gen_res), int(v1 * gen_res)],
                radius=int(0.05 * gen_res),
                fill=255,
            )
            return np.array(im.filter(ImageFilter.GaussianBlur(blur_px)), dtype=np.uint8)

        m_e = _box_mask(0.32, 0.255, 0.68, 0.435, blur_px=7)
        m_m = _box_mask(0.37, 0.502, 0.63, 0.635, blur_px=7)
        m_e[int(0.455 * gen_res) :, :] = 0
        m_m[: int(0.488 * gen_res), :] = 0
        mask_paths = {
            "eyes": vdir / "face_mask_eyes.png",
            "mouth": vdir / "face_mask_mouth.png",
            "both": vdir / "face_mask_both.png",
        }
        Image.fromarray(m_e, "L").save(mask_paths["eyes"])
        Image.fromarray(m_m, "L").save(mask_paths["mouth"])
        Image.fromarray(np.maximum(m_e, m_m), "L").save(mask_paths["both"])

        for idx, (cname, mask_kind, prompt_body) in enumerate(FACE_CELLS):
            if idx == 0:
                continue
            cell_out = cells_dir / f"{idx:02d}_{cname}.png"
            cmd = [
                sys.executable, str(qwen_tool),
                "--image", str(neutral_path),
                "--mask", str(mask_paths[mask_kind]),
                "--resolution", str(gen_res),
                "--steps", str(steps),
                "--seed", str(seed + 100 + idx),
                "--prompt", (
                    f"{prompt_body} Keep the exact same character, natural skin tone, painterly gouache brushwork, "
                    "lighting, nose, hair, jawline, neck, collar, and flat dark grey background completely unchanged."
                ),
                "--out", str(cell_out),
            ]
            done = subprocess.run(cmd, env=q_env, capture_output=True, text=True)
            if done.returncode != 0 or not cell_out.exists():
                raise RuntimeError(f"Qwen face cell '{cname}' failed: {done.stderr[-800:] or done.stdout[-800:]}")
            for suffix in (".edit.png", ".mask.png", ".history.json", ".prompt.json", ".guide.png"):
                Path(str(cell_out) + suffix).unlink(missing_ok=True)

    # 3. Load raw 512px Qwen cells for exact 3D registration & eye/mouth bounds, optionally run/load
    #    the Krea 2 pixel/gouache style pass, harmonize skin/contrast, and pack 4x2 RGBA8 atlas.
    cells_512: list[np.ndarray] = []
    for idx, (cname, _, _) in enumerate(FACE_CELLS):
        p = cells_dir / f"{idx:02d}_{cname}.png"
        if not p.exists():
            raise FileNotFoundError(f"Missing face cell {p}; run without --rebuild-atlas first.")
        im = Image.open(p).convert("RGB")
        cells_512.append(np.asarray(im.resize((gen_res, gen_res), Image.LANCZOS), dtype=np.uint8))

    feat_bounds_512 = _measure_face_feature_bounds(cells_512)
    if feat_bounds_512 is not None:
        split_v = round(float(feat_bounds_512["split_v"]), 3)

    if auto_register:
        # Prefer direct 3D nose-tip + jaw-bend geometry registration when the aligned proxy mesh
        # is available so the painted nose sits on the 3D nose and the jawline sits on the jaw bend.
        reg_3d: tuple[list[float], float, float] | None = None
        aligned_npz = vdir / "aligned_mesh.npz"
        if aligned_npz.exists():
            try:
                am = np.load(aligned_npz)
                v_m, f_m = am["verts"].astype(np.float64), am["faces"].astype(np.int32)
                n_m = compute_vertex_normals(v_m, f_m)
                reg_3d = _fit_face_registration_3d(v_m, n_m, cells_512, base_center, base_ortho)
            except Exception:
                reg_3d = None
        if reg_3d is not None:
            fitted_center, fitted_ortho, reg_corr = reg_3d
        else:
            fitted_center, fitted_ortho, reg_corr = _fit_face_registration(
                raw_head_rgb, cells_512[0], base_center, base_ortho
            )
    else:
        fitted_center, fitted_ortho, reg_corr = list(base_center), float(base_ortho), 0.0

    # Optional Krea 2 Turbo gouache + pixel-art harmonization pass (runs per 512px cell on ComfyUI
    # or reuses cached `face_cells/styled/*.png` during offline `--rebuild-atlas`).
    styled_dir = cells_dir / "styled"
    styled_paths = [styled_dir / f"{idx:02d}_{cname}.png" for idx, (cname, _, _) in enumerate(FACE_CELLS)]
    style_applied = False
    style_source = "none"
    pack_src_512 = cells_512
    if style_pass:
        have_cached_styled = all(p.exists() for p in styled_paths)
        if have_cached_styled and rebuild_atlas and not restylize:
            pack_src_512 = [
                np.asarray(Image.open(p).convert("RGB").resize((gen_res, gen_res), Image.LANCZOS), dtype=np.uint8)
                for p in styled_paths
            ]
            style_applied = True
            style_source = "cached"
        elif comfy_host:
            pack_src_512 = _stylize_face_cells_krea2(
                cells_dir,
                comfy_host,
                seed=seed,
                denoise=style_denoise,
                style_strength=style_strength,
                pixel_lora=pixel_lora,
                pixel_strength=pixel_strength,
                steps=style_steps,
            )
            style_applied = True
            style_source = "krea2"

    cells_out = [
        np.asarray(Image.fromarray(arr, "RGB").resize((cell_res, cell_res), Image.LANCZOS), dtype=np.uint8)
        for arr in pack_src_512
    ]

    atlas_rgba, harm_stats = _harmonize_face_cells(
        cells_out,
        raw_head_rgb,
        skin_match=skin_match,
        detail_match=detail_match,
        feather_sigma=feather_sigma,
        feat_bounds=feat_bounds_512,
        skip_blur=style_applied,
    )
    Image.fromarray(atlas_rgba, "RGBA").save(atlas_path, format="PNG", optimize=True)

    # Save visual contact sheet of the 8 expression cells (upscale <256px cells with NEAREST so
    # texels stay crisp and cell labels remain legible).
    disp_res = max(256, cell_res)
    contact = Image.new("RGB", (disp_res * 4, disp_res * 2))
    dr = ImageDraw.Draw(contact)
    for idx, (cname, _, _) in enumerate(FACE_CELLS):
        cx, cy = (idx % 4) * disp_res, (idx // 4) * disp_res
        tile = Image.fromarray(cells_out[idx], "RGB")
        if disp_res != cell_res:
            tile = tile.resize((disp_res, disp_res), Image.NEAREST)
        contact.paste(tile, (cx, cy))
        dr.rectangle([cx + 4, cy + 4, cx + 130, cy + 22], fill=(16, 20, 26))
        dr.text((cx + 8, cy + 7), f"{idx:02d}_{cname}", fill=(255, 240, 175))
    contact.save(contact_path)

    style_meta = {
        "applied": style_applied,
        "source": style_source,
        "denoise": round(float(style_denoise), 3) if style_applied else 0.0,
        "style_strength": round(float(style_strength), 3) if style_applied else 0.0,
        "pixel_lora": pixel_lora if (style_applied and pixel_lora and pixel_strength > 0.0) else None,
        "pixel_strength": round(float(pixel_strength), 3) if (style_applied and pixel_lora and pixel_strength > 0.0) else 0.0,
        "seed": int(seed) if style_applied else None,
    }

    calib = {
        "center": [round(float(x), 6) for x in fitted_center],
        "ortho_scale": round(float(fitted_ortho), 6),
        "raw_center": [round(float(x), 6) for x in base_center],
        "raw_ortho_scale": round(float(base_ortho), 6),
        "split_v": split_v,
        "grid": [4, 2],
        "cell_res": int(cell_res),
        "cell_names": [c[0] for c in FACE_CELLS],
        "reg_corr": round(float(reg_corr), 4),
        "style_pass": style_meta,
        "harmonization": harm_stats,
    }
    calib_path.write_text(json.dumps(calib, indent=2) + "\n")

    return {
        "status": "ok",
        "face_atlas": str(atlas_path),
        "face_calib": str(calib_path),
        "contact": str(contact_path),
        "atlas_size": [int(atlas_rgba.shape[1]), int(atlas_rgba.shape[0])],
        "disk_kb": round(atlas_path.stat().st_size / 1024.0, 1),
        "center": calib["center"],
        "ortho_scale": calib["ortho_scale"],
        "reg_corr": calib["reg_corr"],
        "style_pass": style_meta,
        "harmonization": harm_stats,
        "seconds": round(time.monotonic() - t0, 2),
    }
