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
from .orbit_bake import CLIP_DEFAULTS, CLIPS, load_weapon_sprite, pose_skeleton_3d, sample_clip_pose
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

def generate_proxy_mesh(
    char_dir: Path,
    host: str,
    *,
    bank_dir: Path | None = None,
    seed: int = 42,
    steps: int = 20,
    resolution: int = 304,
    target_tris: int = 20000,
    four_view: bool = True,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Generate a fast ~16–22 s 3D proxy mesh via ComfyUI `Hunyuan3D-2mv` from the orbit's 4 cardinal
    cutouts (`front`, `back`, `left`, `right`) and voxel-remesh in Blender for uniform sliver-free triangles."""
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    manifest = json.loads((b_dir / "manifest.json").read_text())
    ff = manifest["facing_frames"]
    f_front = int(ff["s"])
    f_back = int(ff["n"])
    # In our orbit cameras: `e` (-270/+90 deg) sees the character's left side; `w` (-90 deg) sees right side.
    f_left = int(ff["e"]) if "e" in ff else None
    f_right = int(ff["w"]) if "w" in ff else None

    vdir = char_dir / ORBIT_DIR / VDTM_DIR
    vdir.mkdir(parents=True, exist_ok=True)

    def to_white(src: Path, dst: Path) -> Path:
        im = Image.open(src).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        bg.convert("RGB").save(dst)
        return dst

    view_files: dict[str, Path] = {
        "front": to_white(b_dir / "cutouts" / f"f{f_front:02d}.png", vdir / "mv_front.png"),
        "back": to_white(b_dir / "cutouts" / f"f{f_back:02d}.png", vdir / "mv_back.png"),
    }
    if four_view and f_left is not None and f_right is not None:
        view_files["left"] = to_white(b_dir / "cutouts" / f"f{f_left:02d}.png", vdir / "mv_left.png")
        view_files["right"] = to_white(b_dir / "cutouts" / f"f{f_right:02d}.png", vdir / "mv_right.png")

    g: dict[str, Any] = {
        "1": {"class_type": "ImageOnlyCheckpointLoader", "inputs": {"ckpt_name": "hunyuan3d-dit-v2-mv_fp16.safetensors"}},
        "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}},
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
        g[str(40 + i)] = {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["2", 0], "image": [str(10 + i), 0]}}
        g[str(50 + i)] = {"class_type": "ImageCropToMask", "inputs": {
            "images": [str(10 + i), 0], "masks": [str(40 + i), 0],
            "width": 518, "height": 518, "pad_factor": 1.1, "grow_mask": 0, "background": "#FFFFFF",
        }}
        g[str(20 + i)] = {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["1", 1], "image": [str(50 + i), 0], "crop": "none"}}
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
    if shutil.which("blender") and target_tris > 0:
        # Uniform watertight Voxel Remesh eliminates long sliver triangles (which otherwise collapse smooth
        # skulls/helmets and short-circuit Laplacian skin weights across neck/collar!), then gently trims to target_tris.
        remesh_script = (
            "import sys, bpy\n"
            "inp, outp, tgt = sys.argv[-3], sys.argv[-2], int(sys.argv[-1])\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.ops.import_scene.gltf(filepath=inp)\n"
            "for o in bpy.context.scene.objects:\n"
            "  if o.type == 'MESH':\n"
            "    bpy.context.view_layer.objects.active = o\n"
            "    o.select_set(True)\n"
            "    zs = [v.co.z for v in o.data.vertices]\n"
            "    h = max(1e-3, max(zs) - min(zs)) if zs else 1.0\n"
            "    rm = o.modifiers.new('Remesh', 'REMESH')\n"
            "    rm.mode = 'VOXEL'\n"
            "    rm.voxel_size = h / 96.0\n"
            "    rm.use_smooth_shade = True\n"
            "    bpy.ops.object.modifier_apply(modifier=rm.name)\n"
            "    sm = o.modifiers.new('Smooth', 'SMOOTH')\n"
            "    sm.factor = 0.35\n"
            "    sm.iterations = 2\n"
            "    bpy.ops.object.modifier_apply(modifier=sm.name)\n"
            "    bpy.ops.object.mode_set(mode='EDIT')\n"
            "    bpy.ops.mesh.select_all(action='SELECT')\n"
            "    bpy.ops.mesh.quads_convert_to_tris()\n"
            "    bpy.ops.mesh.remove_doubles(threshold=1e-4)\n"
            "    bpy.ops.object.mode_set(mode='OBJECT')\n"
            "    tris = len(o.data.polygons)\n"
            "    if tris > tgt:\n"
            "      m = o.modifiers.new('Dec', 'DECIMATE')\n"
            "      m.ratio = max(0.35, tgt / float(tris))\n"
            "      bpy.ops.object.modifier_apply(modifier=m.name)\n"
            "bpy.ops.export_scene.gltf(filepath=outp, export_format='GLB', export_yup=True, export_materials='NONE')\n"
        )
        tmp_py = vdir / "_remesh.py"
        tmp_py.write_text(remesh_script)
        subprocess.run(
            ["blender", "--background", "--python", str(tmp_py), "--", str(raw_glb), str(proxy_glb), str(target_tris)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tmp_py.unlink(missing_ok=True)
    else:
        shutil.copy2(raw_glb, proxy_glb)

    # Invalidate any stale alignment cache when regenerating the proxy
    (vdir / "aligned_mesh.npz").unlink(missing_ok=True)
    (vdir / "aligned_mesh.json").unlink(missing_ok=True)

    rec = {
        "status": "ok",
        "proxy_glb": str(proxy_glb),
        "raw_glb": str(raw_glb),
        "mesh_seconds": mesh_s,
        "views": list(view_files.keys()),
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

    # Clamp triangle bboxes to [0, size-1]
    bx0 = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
    bx1 = np.minimum(size - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
    by0 = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
    by1 = np.minimum(size - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))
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

def align_proxy_to_orbit(
    V: np.ndarray,
    F: np.ndarray,
    bank_dir: Path,
    cam_by_f: dict[int, dict[str, Any]],
    facing_frames: dict[str, int],
    *,
    align_sz: int = 128,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align raw Hunyuan3D-2mv mesh to calibrated 8-view H3 orbit cutouts via exact filled-triangle silhouette IoU."""
    vmin, vmax = V.min(0), V.max(0)
    V0 = V.copy()
    V0[:, 0] -= 0.5 * (vmin[0] + vmax[0])
    V0[:, 2] -= 0.5 * (vmin[2] + vmax[2])
    V0[:, 1] -= vmin[1]
    V0 *= 1.72 / max(float(vmax[1] - vmin[1]), 1e-4)

    test_fs = [int(facing_frames[fn]) for fn in FACING_NAMES if fn in facing_frames]
    masks = {}
    for f in test_fs:
        im = Image.open(bank_dir / "cutouts" / f"f{f:02d}.png").convert("RGBA").resize((align_sz, align_sz), Image.BILINEAR)
        masks[f] = np.asarray(im)[..., 3] > 128

    # Subsample faces for rapid coordinate search if very dense
    F_sub = F[::max(1, len(F) // 12000)]

    def transform_v(pts: np.ndarray, p: tuple[float, float, float, float, float, float, float, float]) -> np.ndarray:
        yaw, pitch, sy, sx, sz, tx, ty, tz = p
        R = _rot_y(yaw) @ _rot_x(pitch)
        S = np.array([sy * sx, sy, sy * sz], dtype=np.float64)
        return (pts * S[None, :]) @ R.T + np.array([tx, ty, tz], dtype=np.float64)

    def eval_iou(p: tuple[float, float, float, float, float, float, float, float], use_full: bool = False) -> tuple[float, list[float]]:
        Vt = transform_v(V0, p)
        use_F = F if use_full else F_sub
        ious = []
        for f in test_fs:
            zbuf, _, _ = rasterize_gbuffer(Vt, use_F, cam_by_f[f], align_sz, cull_backface=False)
            pm = zbuf > -1e8
            tm = masks[f]
            ious.append(float((pm & tm).sum()) / max(1, int((pm | tm).sum())))
        return sum(ious) / max(1, len(ious)), ious

    # Coarse cardinal yaw check
    best_sc = -1.0
    best_p: list[float] = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    for y0 in (0.0, 90.0, 180.0, 270.0):
        cand = [y0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        sc, _ = eval_iou(tuple(cand))  # type: ignore[arg-type]
        if sc > best_sc:
            best_sc, best_p = sc, cand

    # Coordinate refinement over (yaw, pitch, sy, sx, sz, tx, ty, tz)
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
                    sc, _ = eval_iou(tuple(cand))  # type: ignore[arg-type]
                    if sc > best_sc + 2e-4:
                        best_sc, best_p = sc, cand
                        improved = True

    final_iou, per_f = eval_iou(tuple(best_p), use_full=True)  # type: ignore[arg-type]
    V_aligned = transform_v(V0, tuple(best_p))  # type: ignore[arg-type]
    return V_aligned, {
        "mean_iou": round(final_iou, 4),
        "per_facing_iou": [round(x, 3) for x in per_f],
        "params": [round(x, 4) for x in best_p],
    }


def _vdtm_bone_segments(j: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """Return `(a, b, radius_m)` for each of the 14 smooth articulated VDTM bones."""
    pelvis = 0.5 * (j["r_hip"] + j["l_hip"])
    neck = j["neck"]
    s1 = pelvis + 0.34 * (neck - pelvis)
    s2 = pelvis + 0.68 * (neck - pelvis)
    # Stop spine2 slightly BELOW the neck collar so upper torso weights never bleed up into the jaw/skull!
    collar_top = neck - np.array([0.0, 0.045, 0.0])
    r_fist = j["r_wrist"] + 0.30 * (j["r_wrist"] - j["r_elbow"])
    l_fist = j["l_wrist"] + 0.30 * (j["l_wrist"] - j["l_elbow"])
    head_top = j["head"] + 0.55 * (j["head"] - neck)
    return {
        "pelvis": (pelvis - np.array([0.0, 0.06, 0.0]), s1, 0.16),
        "spine1": (s1, s2, 0.16),
        "spine2": (s2, collar_top, 0.15),
        "head": (neck + 0.20 * (j["head"] - neck), head_top, 0.14),
        "upperarm_r": (j["r_shoulder"] + 0.18 * (j["r_elbow"] - j["r_shoulder"]), j["r_elbow"], 0.065),
        "forearm_r": (j["r_elbow"], r_fist, 0.065),
        "upperarm_l": (j["l_shoulder"] + 0.18 * (j["l_elbow"] - j["l_shoulder"]), j["l_elbow"], 0.065),
        "forearm_l": (j["l_elbow"], l_fist, 0.065),
        "thigh_r": (j["r_hip"], j["r_knee"], 0.085),
        "shin_r": (j["r_knee"], j["r_ankle"] + np.array([0.0, 0.03, 0.0]), 0.075),
        "foot_r": (j["r_ankle"] - np.array([0.0, 0.02, 0.03]), j["r_toe"], 0.065),
        "thigh_l": (j["l_hip"], j["l_knee"], 0.085),
        "shin_l": (j["l_knee"], j["l_ankle"] + np.array([0.0, 0.03, 0.0]), 0.075),
        "foot_l": (j["l_ankle"] - np.array([0.0, 0.02, 0.03]), j["l_toe"], 0.065),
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
        # Pauldron / upper shoulder sits cleanly on spine2 (strictly below neck_y!)
        if bname == "spine2":
            sh_ab = joints["l_shoulder"] - joints["r_shoulder"]
            sh2 = max(float(np.dot(sh_ab, sh_ab)), 1e-8)
            st = np.clip(((V - joints["r_shoulder"][None, :]) @ sh_ab) / sh2, 0.0, 1.0)
            sc = joints["r_shoulder"][None, :] + st[:, None] * sh_ab[None, :]
            d_sh = np.linalg.norm(V - sc, axis=1) * 0.94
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

    # Strong confidence on skull/helmet/horns & limbs; softer at cloth hems & joints for smooth blending
    c = (1.0 / np.maximum(min_d.ravel() ** 2 + 0.12, 0.12)) * (deg / np.maximum(float(np.mean(deg)), 1e-4))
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

    # Keep top-K influences per vertex sorted descending (k=0 is always dominant bone for DQS hemisphere alignment)
    k_eff = min(max_influences, n_b)
    order = np.argsort(-W, axis=1)[:, :k_eff]
    top_w = np.take_along_axis(W, order, axis=1)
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
    """Compute planted/level ankle rotation for `foot_r` / `foot_l` so feet never flip backward with the shin."""
    ankle_live = j_pose[f"{side}_ankle"]
    ankle_rest = rest_j[f"{side}_ankle"]
    # Keep foot yaw aligned with character/leg facing (`R_hip`), and keep pitch near horizontal when planted!
    lift_m = max(0.0, float(ankle_live[1] - ankle_rest[1]))
    # Blend only 0..25% of shin tilt when foot is lifted mid-stride; stay 100% level on ground contact
    tilt_alpha = min(0.25, lift_m / 0.28 * 0.25)
    return _slerp_rot(R_hip, R_shin, tilt_alpha)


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
    return qr_b, qd_b


# --- Step 4: Bone-Local VDTM Renderer & Sprite-Sheet Baker -----------------------------------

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
    ):
        self.bank_dir = bank_dir
        self.manifest = json.loads((bank_dir / "manifest.json").read_text())
        self.guide_dir = Path(self.manifest["guide_dir"])
        cam_doc = json.loads((self.guide_dir / "cameras.json").read_text())
        self.cam_by_f = {int(c["frame"]): c for c in cam_doc["cameras"]}
        self.rest_joints = {k: np.array(v, dtype=np.float64) for k, v in self.manifest["joints_m"].items()}
        self.pitch_deg = float(self.manifest["pitch_deg"])
        self.target = np.array(self.manifest["target"], dtype=np.float64)
        self.ortho_scale = float(self.manifest["ortho_scale"])

        # Load or align proxy mesh
        if cache_align is not None and cache_align.exists():
            dat = np.load(cache_align)
            self.V_rest = dat["verts"].astype(np.float64)
            self.F = dat["faces"].astype(np.int32)
            self.align_info = json.loads(cache_align.with_suffix(".json").read_text()) if cache_align.with_suffix(".json").exists() else {}
        else:
            V_raw, F_raw = load_glb_trimesh(proxy_glb)
            self.V_rest, self.align_info = align_proxy_to_orbit(
                V_raw, F_raw, bank_dir, self.cam_by_f, self.manifest["facing_frames"]
            )
            self.F = F_raw
            if cache_align is not None:
                cache_align.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache_align, verts=self.V_rest.astype(np.float32), faces=self.F.astype(np.int32))
                cache_align.with_suffix(".json").write_text(json.dumps(self.align_info, indent=2) + "\n")

        self.N_rest = compute_vertex_normals(self.V_rest, self.F)
        self.bone_ids, self.bone_w = compute_laplacian_skin_weights(self.V_rest, self.F, self.rest_joints)

        # Precompute bone-region triangle masks (`head` vs `body`) for modular shared-guide VDTM swaps
        head_bi = VDTM_BONES.index("head")
        neck_y = float(self.rest_joints["neck"][1])
        v_is_head = (self.bone_ids[:, 0] == head_bi) & (self.V_rest[:, 1] > neck_y + 0.005)
        v_strict_head = (self.bone_ids[:, 0] == head_bi) & (self.V_rest[:, 1] > neck_y + 0.025)
        f_head_cnt = v_is_head[self.F].sum(axis=1)
        f_strict_cnt = v_strict_head[self.F].sum(axis=1)
        self.head_tri_mask = f_head_cnt >= 1
        # Keep a tiny 2cm collar overlap on body so swapped heads seat seamlessly inside collars/pauldrons
        self.body_tri_mask = f_strict_cnt < 3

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
        self.view_rgb_filled: list[np.ndarray] = []

        from scipy.ndimage import distance_transform_edt

        for f, cam in zip(self.view_frames, self.view_cams):
            im = Image.open(bank_dir / "cutouts" / f"f{f:02d}.png").convert("RGBA")
            if im.width != self.tex_res:
                im = im.resize((self.tex_res, self.tex_res), Image.LANCZOS)
            arr = np.asarray(im, dtype=np.float32)
            self.view_rgba.append(arr)
            # Inpaint interior opaque paint into edge margin so grazing proxy contours pull clean armor/bone color
            fg = arr[..., 3] > 200.0
            filled = arr[..., :3].copy()
            if fg.any() and not fg.all():
                dist, idx = distance_transform_edt(~fg, return_indices=True)
                near = (~fg) & (dist <= 10.0)
                filled[near] = arr[idx[0][near], idx[1][near], :3]
            self.view_rgb_filled.append(filled)
            # Precompute rest-pose depth map for accurate self-occlusion testing
            zb, _, _ = rasterize_gbuffer(self.V_rest, self.F, cam, self.depth_res, cull_backface=True)
            self.view_zbuf.append(zb)

        self.view_rgb_stack = np.stack(self.view_rgb_filled, axis=0)  # (C, H, W, 3)
        self.view_alpha_stack = np.stack([a[..., 3] / 255.0 for a in self.view_rgba], axis=0)  # (C, H, W)
        self.view_z_stack = np.stack(self.view_zbuf, axis=0)  # (C, D, D)

    def skin_pose(
        self,
        pose_state: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply volume-preserving 14-bone Dual Quaternion Skinning (DQS) -> `(V_live_Nx3, R_vert_Nx3x3)`."""
        qr_b, qd_b = _pose_to_dual_quats(self.rest_joints, pose_state)

        # Blend dual quaternions with hemisphere alignment to the dominant bone (k=0)
        dom_qr = qr_b[self.bone_ids[:, 0]]
        qr_sum = np.zeros((len(self.V_rest), 4), dtype=np.float64)
        qd_sum = np.zeros((len(self.V_rest), 4), dtype=np.float64)
        for k in range(self.bone_ids.shape[1]):
            bi = self.bone_ids[:, k]
            w = self.bone_w[:, k : k + 1].astype(np.float64)
            qr_k = qr_b[bi]
            qd_k = qd_b[bi]
            if k > 0:
                sgn = np.where(np.sum(dom_qr * qr_k, axis=1, keepdims=True) < 0.0, -1.0, 1.0)
                qr_k = qr_k * sgn
                qd_k = qd_k * sgn
            qr_sum += w * qr_k
            qd_sum += w * qd_k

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
    ) -> np.ndarray:
        """Evaluate Bone-Local VDTM RGB `(P, 3)` float32 for hit fragments `(fg_ys, fg_xs)`."""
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

        def sample_bilinear(c_arr: np.ndarray) -> np.ndarray:
            fx = np.clip(u_norm[p_idx, c_arr] * (self.tex_res - 1), 0.0, self.tex_res - 1.001)
            fy = np.clip(v_norm[p_idx, c_arr] * (self.tex_res - 1), 0.0, self.tex_res - 1.001)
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

        return sample_bilinear(c1) * w1_c[:, None] + sample_bilinear(c2) * w2_c[:, None]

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
        if weapon is not None:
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

        feet_3d = np.array([
            0.5 * (self.rest_joints["r_ankle"][0] + self.rest_joints["l_ankle"][0]),
            0.0,
            0.5 * (self.rest_joints["r_ankle"][2] + self.rest_joints["l_ankle"][2]),
        ], dtype=np.float64)
        fx, fy, _ = project_point(feet_3d, cam, size)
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
    if mocap_path is None and clip not in CLIPS:
        raise ValueError(f"Unknown clip {clip!r}; expected one of {CLIPS} or pass --mocap")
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
        cdef = CLIP_DEFAULTS[clip]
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
                pp = sample_clip_pose(clip, fi / float(n_frames))
                pp["weapon_hand"] = weapon_hand
                pstate = pose_skeleton_3d(proxy.rest_joints, pp)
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
    is_loop = bool(CLIP_DEFAULTS.get(clip, {}).get("loop", True)) if mocap_poses is None else False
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
) -> dict[str, Any]:
    """Pack a 14-bone VDTM proxy, tight-cropped calibrated H3 views (<5 MB VRAM), modular
    body/collar/head triangle slices, 3D weapon sockets, and skeletal clips into `.rvdtm` v1."""
    from scipy.ndimage import distance_transform_edt

    t0 = time.monotonic()
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    vdir = char_dir / ORBIT_DIR / VDTM_DIR
    p_glb = proxy_glb or (vdir / "proxy.glb")
    if not p_glb.exists():
        raise FileNotFoundError(f"VDTM proxy mesh not found at {p_glb}; run `puppet-studio orbit vdtm-proxy` first.")

    proxy = OrbitVDTMProxy(
        b_dir, p_glb, view_step=view_step, tex_res=256, depth_res=256,
        cache_align=vdir / "aligned_mesh.npz",
    )
    n_v = len(proxy.V_rest)
    if n_v > 65535:
        raise ValueError(f"Proxy mesh has {n_v} vertices (> 65535 u16 index limit); remesh with --tris <= 20000.")

    # Partition triangles into 3 contiguous slices so Full, BodyOnly, and HeadOnly are single draw ranges!
    body_only_m = proxy.body_tri_mask & (~proxy.head_tri_mask)
    collar_m = proxy.body_tri_mask & proxy.head_tri_mask
    head_only_m = (~proxy.body_tri_mask) & proxy.head_tri_mask
    F_sorted = np.concatenate([proxy.F[body_only_m], proxy.F[collar_m], proxy.F[head_only_m]], axis=0).astype("<u2")
    body_only_indices = int(body_only_m.sum()) * 3
    collar_end_index = (int(body_only_m.sum()) + int(collar_m.sum())) * 3
    index_count = int(len(F_sorted)) * 3

    # Pack 32-byte GPU vertices: pos_rest(3f), norm_rest(3f), bone_ids(4B), bone_weights(4B)
    w_u8 = _quantize_weights_u8(proxy.bone_w)
    b_u8 = np.clip(proxy.bone_ids, 0, 255).astype(np.uint8)
    vtx_dtype = np.dtype([
        ("pos", "<f4", (3,)),
        ("norm", "<f4", (3,)),
        ("bids", "u1", (4,)),
        ("bw", "u1", (4,)),
    ])
    vtx_arr = np.empty(n_v, dtype=vtx_dtype)
    vtx_arr["pos"] = proxy.V_rest.astype(np.float32)
    vtx_arr["norm"] = proxy.N_rest.astype(np.float32)
    vtx_arr["bids"] = b_u8
    vtx_arr["bw"] = w_u8
    vtx_bytes = vtx_arr.tobytes()
    idx_bytes = F_sorted.tobytes()

    # Compute union tight UV bounding box across all calibrated cutouts (+3% margin)
    full_ims: list[Image.Image] = []
    u_min, v_min, u_max, v_max = 1.0, 1.0, 0.0, 0.0
    for f in proxy.view_frames:
        im = Image.open(b_dir / "cutouts" / f"f{f:02d}.png").convert("RGBA")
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
        fg = arr[..., 3] > 200.0
        out_rgba = arr.copy()
        if fg.any() and not fg.all():
            dist, idx_ed = distance_transform_edt(~fg, return_indices=True)
            near = (~fg) & (dist <= 10.0)
            out_rgba[near, :3] = arr[idx_ed[0][near], idx_ed[1][near], :3]
        buf_c = io.BytesIO()
        Image.fromarray(out_rgba.clip(0, 255).astype(np.uint8), "RGBA").save(buf_c, format="PNG", optimize=True)
        view_color_chunks.append(_append_chunk(buf_c.getvalue()))

        # Crop rest-pose depth buffer to the exact same UV box and encode as lossless 16-bit PNG (0 = background)
        zb = proxy.view_zbuf[ci]
        dz_h, dz_w = zb.shape
        dx0 = int(round(u_min * dz_w))
        dy0 = int(round(v_min * dz_h))
        dx1 = max(dx0 + 1, int(round(u_max * dz_w)))
        dy1 = max(dy0 + 1, int(round(v_max * dz_h)))
        zb_crop = zb[dy0:dy1, dx0:dx1]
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
        for pstate in pose_list:
            qr_b, qd_b = _pose_to_dual_quats(proxy.rest_joints, pstate)
            dq_flat = np.concatenate([qr_b, qd_b], axis=1).astype("<f4").ravel()
            sw = pstate[2]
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
            "has_weapon": True,
            "chunk": _append_chunk(raw_c),
        })

    for cname in clips:
        if cname not in CLIPS:
            raise ValueError(f"Unknown built-in clip {cname!r}; expected one of {CLIPS}")
        cdef = CLIP_DEFAULTS[cname]
        nf = int(cdef["frames"])
        cfps = float(cdef["fps"])
        cloop = bool(cdef.get("loop", True))
        poses: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]] = []
        for fi in range(nf):
            pp = sample_clip_pose(cname, fi / float(nf))
            pp["weapon_hand"] = weapon_hand
            poses.append(pose_skeleton_3d(proxy.rest_joints, pp))
        _pack_clip_frames(cname, cfps, cloop, poses)

    if mocaps:
        from .orbit_mocap import load_mocap_clip

        for mname, mpath, mclip, mhand in mocaps:
            mposes, mfps, _ = load_mocap_clip(
                mpath, proxy.rest_joints, clip_name=mclip, frames_count=24, fps=16,
                weapon_hand=mhand or weapon_hand,
            )
            _pack_clip_frames(mname, float(mfps), False, mposes)

    # Canonical 3D attachment sockets
    rj = proxy.rest_joints
    l_grip = rj["l_wrist"] + 0.30 * (rj["l_wrist"] - rj["l_elbow"])
    r_grip = rj["r_wrist"] + 0.30 * (rj["r_wrist"] - rj["r_elbow"])
    sockets = [
        {"name": "weapon_l", "bone_index": VDTM_BONES.index("forearm_l"), "rest_pos": [float(x) for x in l_grip], "rest_dir": [0.0, 1.0, 0.0]},
        {"name": "weapon_r", "bone_index": VDTM_BONES.index("forearm_r"), "rest_pos": [float(x) for x in r_grip], "rest_dir": [0.0, 1.0, 0.0]},
        {"name": "head_attach", "bone_index": VDTM_BONES.index("head"), "rest_pos": [float(x) for x in rj["head"]], "rest_dir": [0.0, 1.0, 0.0]},
    ]

    header = {
        "version": 1,
        "name": char_dir.name,
        "target": [float(x) for x in proxy.target],
        "ortho_scale": float(proxy.ortho_scale),
        "pitch_deg": float(proxy.pitch_deg),
        "z_min": float(z_min),
        "z_max": float(z_max),
        "bone_names": list(VDTM_BONES),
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
        "view_color_chunks": view_color_chunks,
        "view_depth_chunks": view_depth_chunks,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    dst = out_path or (char_dir / "build" / "vdtm.rvdtm")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as fh:
        fh.write(RVDTM_MAGIC)
        fh.write(struct.pack("<II", len(header_bytes), len(blob)))
        fh.write(header_bytes)
        fh.write(blob)

    disk_bytes = dst.stat().st_size
    vram_bytes = len(vtx_bytes) + len(idx_bytes) + 2576 + n_views * (tex_w * tex_h * 4 + depth_w * depth_h * 2)
    return {
        "status": "ok",
        "rvdtm": str(dst),
        "name": char_dir.name,
        "disk_bytes": disk_bytes,
        "disk_mb": round(disk_bytes / (1024 * 1024), 3),
        "vram_bytes": vram_bytes,
        "vram_mb": round(vram_bytes / (1024 * 1024), 3),
        "vertices": n_v,
        "triangles": index_count // 3,
        "views": n_views,
        "tex_size": [tex_w, tex_h],
        "depth_size": [depth_w, depth_h],
        "clips": [c["name"] for c in clips_meta],
        "seconds": round(time.monotonic() - t0, 2),
    }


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
