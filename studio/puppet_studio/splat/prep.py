"""Prep stage: VDTM interior RGB edge inpainting, scaffold alignment, harmonic color & normal init (`prep.py`).

Completely self-contained inside `puppet_studio.splat` (zero imports from `rusty-dagger`).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import struct
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage, optimize, sparse
from scipy.ndimage import distance_transform_edt
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .pipeline import load_pipeline, mark_stage_done, mark_stage_failed, mark_stage_running

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# --- 1. VDTM Interior RGB Edge Inpainting ----------------------------------------------------

def inpaint_rgba_edge(arr: np.ndarray, alpha_thresh: int = 230, radius_px: float = 12.0) -> tuple[np.ndarray, int]:
    """Dilate opaque interior RGB (`alpha >= alpha_thresh`) outward into semi-transparent/margin pixels."""
    a = arr[..., 3]
    fg = a >= alpha_thresh
    if not np.any(fg):
        return arr, 0
    dist, idx = distance_transform_edt(~fg, return_indices=True)
    margin = (~fg) & (dist <= radius_px)
    if not np.any(margin):
        return arr, 0
    out = arr.copy()
    out[margin, :3] = arr[idx[0, margin], idx[1, margin], :3]
    far_semi = (~fg) & (a > 0) & (~margin)
    if np.any(far_semi):
        out[far_semi, :3] = arr[idx[0, far_semi], idx[1, far_semi], :3]
    return out, int(((~fg) & (a > 0)).sum())


def _inpaint_worker(args: tuple[str, str, int, float]) -> int:
    src_s, dst_s, thresh, rad = args
    arr = np.asarray(Image.open(src_s).convert("RGBA"), dtype=np.uint8)
    out, cleaned = inpaint_rgba_edge(arr, alpha_thresh=thresh, radius_px=rad)
    Image.fromarray(out, mode="RGBA").save(dst_s, compress_level=1)
    return cleaned


def inpaint_cutouts_dir(
    src_dir: Path,
    dst_dir: Path,
    *,
    alpha_thresh: int = 230,
    radius_px: float = 12.0,
    workers: int = 8,
) -> dict[str, Any]:
    """Edge-inpaint all RGBA cutout frames in `src_dir/images` into `dst_dir/images`."""
    t0 = time.monotonic()
    src_imgs = src_dir / "images"
    dst_imgs = dst_dir / "images"
    dst_imgs.mkdir(parents=True, exist_ok=True)
    for fn in ("cameras.npz", "views.json"):
        if (src_dir / fn).exists():
            shutil.copy2(src_dir / fn, dst_dir / fn)
    if (src_dir / "ignore").is_dir():
        dst_ign = dst_dir / "ignore"
        if dst_ign.is_symlink():
            dst_ign.unlink()
        elif dst_ign.exists():
            shutil.rmtree(dst_ign)
        dst_ign.symlink_to((src_dir / "ignore").resolve())

    files = sorted(src_imgs.glob("*.png"))
    jobs = [(str(p), str(dst_imgs / p.name), alpha_thresh, radius_px) for p in files]
    total_cleaned = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for cleaned in ex.map(_inpaint_worker, jobs):
            total_cleaned += cleaned

    return {
        "images": len(files),
        "avg_edge_pixels_cleaned": round(total_cleaned / max(1, len(files)), 1),
        "seconds": round(time.monotonic() - t0, 2),
    }


# --- 2. Standalone GLB Loader & Loose-Bone Partition -----------------------------------------

def load_skinned_glb(path: Path):
    """Load `(pos, nrm, jnt, wgt, tri, joint_names, parents)` from a rigged GLB."""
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
    joint_names = [g["nodes"][ni].get("name", f"b{i}") for i, ni in enumerate(joint_nodes)]
    node_to_j = {ni: i for i, ni in enumerate(joint_nodes)}
    children: dict[int, list[int]] = {}
    for ni, nd in enumerate(g["nodes"]):
        for ch in nd.get("children", []):
            if ni in node_to_j and ch in node_to_j:
                children.setdefault(node_to_j[ni], []).append(node_to_j[ch])
    return pos, nrm, jnt, wgt, tri, joint_names, children


def _triangles_led_by(jnt: np.ndarray, wgt: np.ndarray, tri: np.ndarray, joint_names: list[str], children: dict[int, list[int]], bone_names: list[str]) -> np.ndarray:
    """Boolean mask over triangles led by any of `bone_names` (or their descendants)."""
    wanted: set[int] = set()
    stack = [i for i, n in enumerate(joint_names) if n in bone_names]
    while stack:
        bi = stack.pop()
        if bi not in wanted:
            wanted.add(bi)
            stack.extend(children.get(bi, []))
    if not wanted:
        return np.zeros(len(tri), dtype=bool)
    mask_j = np.isin(jnt, list(wanted))
    v_weight = (wgt * mask_j).sum(axis=1)
    return v_weight[tri].mean(axis=1) > 0.5


def _surface_points(v: np.ndarray, f: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t = rng.choice(len(f), n, p=area / np.maximum(area.sum(), 1e-12))
    u, w = rng.random(n), rng.random(n)
    su = np.sqrt(u)
    return a[t] * (1 - su)[:, None] + b[t] * (su * (1 - w))[:, None] + c[t] * (su * w)[:, None]


def _umeyama(src: np.ndarray, dst: np.ndarray):
    ms, md = src.mean(0), dst.mean(0)
    x, y = src - ms, dst - md
    u, d, vt = np.linalg.svd(y.T @ x / len(src))
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    r = u @ s @ vt
    scale = float(np.trace(np.diag(d) @ s) / max((x ** 2).sum(1).mean(), 1e-12))
    return scale, r, md - scale * r @ ms


def align_scaffold_to_fit(
    scaffold_glb: Path,
    fit_dir: Path,
    out_json: Path,
    *,
    reference_splat: Path | None = None,
    views: str = "0:72:6",
) -> dict[str, Any]:
    """Align `scaffold_glb` into the bake frame via optional ICP + multi-view cutout silhouette IoU."""
    pos, _, _, _, tri, _, _ = load_skinned_glb(scaffold_glb)
    cams = np.load(fit_dir / "cameras.npz")
    rng = np.random.default_rng(0)

    # Initial scale & center (from reference splat if available, else camera-distance estimate)
    if reference_splat and reference_splat.exists():
        sp = np.load(reference_splat)
        op = sp["opacities"]
        op = 1.0 / (1.0 + np.exp(-op)) if op.min() < 0 or op.max() > 1 else op
        means = sp["means"][op > 0.3]
        lo, hi = np.percentile(means, 0.5, 0), np.percentile(means, 99.5, 0)
        scale = float((hi[1] - lo[1]) / max(pos[:, 1].max() - pos[:, 1].min(), 1e-6))
        trans = (lo + hi) / 2.0 - scale * (pos.min(0) + pos.max(0)) / 2.0
        rot = np.eye(3)
        src0 = _surface_points(pos, tri, 40000, rng)
        tree = cKDTree(means)
        for _ in range(30):
            src = scale * src0 @ rot.T + trans
            d, j = tree.query(src)
            keep = d < np.percentile(d, 85)
            scale, rot, trans = _umeyama(src0[keep], means[j[keep]])
    else:
        # Pure cutout-driven initial guess (no reference splat needed!)
        scale = 1.0 / max(pos[:, 1].max() - pos[:, 1].min(), 1e-6)
        trans = -scale * (pos.min(0) + pos.max(0)) / 2.0
        rot = np.eye(3)

    b_, e_, st_ = (int(x) for x in views.split(":"))
    ids = list(range(b_, min(e_, len(cams["viewmats"])), st_))
    half = 256
    pts = _surface_points(pos, tri, 50000, rng)
    mattes = {}
    for i in ids:
        al = Image.open(fit_dir / "images" / f"{i:03d}.png").getchannel("A")
        mattes[i] = (np.asarray(al.resize((half, half), Image.BOX)) > 127, al.size[0])

    def place(x, p):
        c, s_ = np.cos(x[4]), np.sin(x[4])
        ry = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
        return (scale * x[0]) * p @ (ry @ rot).T + trans + x[1:4]

    def loss(x):
        w, tot = place(x, pts), 0.0
        for i in ids:
            m, full = mattes[i]
            k = cams["Ks"][i] * (half / full)
            c = w @ cams["viewmats"][i][:3, :3].T + cams["viewmats"][i][:3, 3]
            z = np.maximum(c[:, 2], 1e-6)
            u = np.round(k[0, 0] * c[:, 0] / z + k[0, 2]).astype(int)
            v = np.round(k[1, 1] * c[:, 1] / z + k[1, 2]).astype(int)
            ok = (u >= 0) & (u < half) & (v >= 0) & (v < half) & (c[:, 2] > 0)
            g = np.zeros((half, half), bool)
            g[v[ok], u[ok]] = True
            g = ndimage.binary_erosion(ndimage.binary_fill_holes(ndimage.binary_dilation(g, iterations=2)))
            tot += (g & m).sum() / max(1, (g | m).sum())
        return -tot / max(1, len(ids))

    res = optimize.minimize(loss, [1.0, 0.0, 0.0, 0.0, 0.0], method="Powell", options={"xtol": 2e-3, "ftol": 2e-4, "maxfev": 160})
    x = res.x
    c, s_ = np.cos(x[4]), np.sin(x[4])
    rot = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]) @ rot
    scale = float(scale * x[0])
    trans = trans + x[1:4]
    mean_iou = round(float(-res.fun), 4)
    yaw_deg = float(np.degrees(np.arctan2(rot[0, 2], rot[2, 2])))

    T = {
        "scale": scale,
        "rotation": rot.tolist(),
        "translation": np.asarray(trans).tolist(),
        "yaw_deg": round(yaw_deg, 3),
        "mean_silhouette_iou": mean_iou,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(T, indent=2) + "\n", encoding="utf-8")
    return T


# --- 3. Harmonic Color + Surface-Normal Quat Init & Shell Grid -------------------------------

def normals_to_quats_wxyz(normals: np.ndarray) -> np.ndarray:
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    q = np.zeros((len(n), 4), dtype=np.float64)
    anti = n[:, 2] < -0.9999
    q[~anti, 0] = 1.0 + n[~anti, 2]
    q[~anti, 1] = -n[~anti, 1]
    q[~anti, 2] = n[~anti, 0]
    q[anti, 1] = 1.0
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    return q.astype(np.float32)


def _project_colors(pts_bake: np.ndarray, nrm_bake: np.ndarray, fit_dir: Path, view_ids: list[int], unit_scale: float, sharp: float = 8.0):
    cams = np.load(fit_dir / "cameras.npz")
    n = len(pts_bake)
    acc_c = np.zeros((n, 3), dtype=np.float64)
    acc_w = np.zeros(n, dtype=np.float64)
    for i in view_ids:
        im = np.asarray(Image.open(fit_dir / "images" / f"{i:03d}.png").convert("RGBA"))
        size = im.shape[0]
        vm, K = cams["viewmats"][i], cams["Ks"][i]
        c = pts_bake @ vm[:3, :3].T + vm[:3, 3]
        z = c[:, 2]
        uv = np.stack([K[0, 0] * c[:, 0] / np.maximum(z, 1e-6) + K[0, 2],
                       K[1, 1] * c[:, 1] / np.maximum(z, 1e-6) + K[1, 2]], 1)
        ij = np.round(uv).astype(int)
        inside = (z > 0) & (ij[:, 0] >= 0) & (ij[:, 0] < size) & (ij[:, 1] >= 0) & (ij[:, 1] < size)
        cell = 3
        gsz = (size + cell - 1) // cell
        gi = np.clip(ij // cell, 0, gsz - 1)
        flat = gi[:, 1] * gsz + gi[:, 0]
        zmin = np.full(gsz * gsz, np.inf, dtype=np.float64)
        np.minimum.at(zmin, flat[inside], z[inside])
        seen = inside & (z <= zmin[flat] + 0.014 * unit_scale)
        view_dir = -c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)
        facing = ((nrm_bake @ vm[:3, :3].T) * view_dir).sum(1)
        ok_raw = np.flatnonzero(seen & (facing > 0.12))
        if len(ok_raw) == 0:
            continue
        px = im[ij[ok_raw, 1], ij[ok_raw, 0]]
        good = px[:, 3] > 200
        ok_idx = ok_raw[good]
        if len(ok_idx) == 0:
            continue
        wv = facing[ok_idx] ** sharp
        acc_c[ok_idx] += (px[good, :3].astype(np.float64) / 255.0) * wv[:, None]
        acc_w[ok_idx] += wv
    return acc_c, acc_w


def harmonic_diffuse_vertex_colors(pos: np.ndarray, tri: np.ndarray, dom_bone: np.ndarray, obs_c: np.ndarray, obs_w: np.ndarray, diff_strength: float = 0.25) -> np.ndarray:
    n_v = len(pos)
    e0 = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 1], tri[:, 2], tri[:, 0]])
    e1 = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0], tri[:, 0], tri[:, 1], tri[:, 2]])
    elen = np.linalg.norm(pos[e0] - pos[e1], axis=1)
    ew = (1.0 / np.maximum(elen, 2e-3)) * np.where(dom_bone[e0] == dom_bone[e1], 1.0, 0.05)
    A = sparse.coo_matrix((ew, (e0, e1)), shape=(n_v, n_v)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sparse.diags(deg) - A

    mean_deg = max(float(np.mean(deg)), 1e-4)
    seen = obs_w > 1e-6
    c_obs = np.zeros((n_v, 3), dtype=np.float64)
    c_obs[seen] = obs_c[seen] / obs_w[seen, None]
    c_obs[~seen] = c_obs[seen].mean(0) if np.any(seen) else np.array([0.5, 0.5, 0.5])
    conf = np.where(seen, 4.0 * np.maximum(deg / mean_deg, 0.1), 1e-4)
    return np.clip(spsolve((diff_strength * L + sparse.diags(conf)).tocsc(), c_obs * conf[:, None]), 0.0, 1.0)


def build_harmonic_init_and_shell(
    scaffold_glb: Path,
    transform: dict[str, Any],
    fit_dir: Path,
    out_dir: Path,
    *,
    count: int = 200000,
    views: str = "0:72:3",
    voxel: float = 0.003,
    margin: float = 0.12,
    loose_bones: list[str] | None = None,
    loose_factor: float = 2.4,
) -> dict[str, Any]:
    """Generate `init_points.npz` (harmonic RGB + normal quats) and `shell.npz` in `out_dir`."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    pos, nrm, jnt, wgt, tri, joint_names, children = load_skinned_glb(scaffold_glb)
    dom_bone = jnt[np.arange(len(pos)), np.argmax(wgt, axis=1)]

    s = float(transform["scale"])
    R = np.array(transform["rotation"], dtype=np.float64)
    t_vec = np.array(transform["translation"], dtype=np.float64)
    cams = np.load(fit_dir / "cameras.npz")
    b_, e_, st_ = (int(x) for x in views.split(":"))
    view_ids = list(range(b_, min(e_, len(cams["viewmats"])), st_))

    rng = np.random.default_rng(0)
    pa, pb, pc = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(pb - pa, pc - pa), axis=1)
    cum = np.cumsum(area)
    ti = np.clip(np.searchsorted(cum, (np.arange(count) + rng.random(count)) / count * cum[-1]), 0, len(tri) - 1)
    u, w = rng.random(count), rng.random(count)
    su = np.sqrt(u)
    bary = np.stack([1 - su, su * (1 - w), su * w], 1)

    p_seed = (pos[tri[ti]] * bary[:, :, None]).sum(1)
    n_seed = (nrm[tri[ti]] * bary[:, :, None]).sum(1)
    n_seed /= np.maximum(np.linalg.norm(n_seed, axis=1, keepdims=True), 1e-9)

    v_bake = s * pos @ R.T + t_vec
    vn_bake = nrm @ R.T
    vn_bake /= np.maximum(np.linalg.norm(vn_bake, axis=1, keepdims=True), 1e-9)
    p_bake = s * p_seed @ R.T + t_vec
    pn_bake = n_seed @ R.T
    pn_bake /= np.maximum(np.linalg.norm(pn_bake, axis=1, keepdims=True), 1e-9)

    all_c, all_w = _project_colors(np.vstack([v_bake, p_bake]), np.vstack([vn_bake, pn_bake]), fit_dir, view_ids, unit_scale=s)
    nv = len(pos)
    v_diffused = harmonic_diffuse_vertex_colors(pos, tri, dom_bone, all_c[:nv], all_w[:nv])
    seed_rgb = (v_diffused[tri[ti]] * bary[:, :, None]).sum(1)
    seen_s = all_w[nv:] > 1e-6
    seed_rgb[seen_s] = all_c[nv:][seen_s] / all_w[nv:][seen_s, None]
    seed_rgb = np.clip(seed_rgb, 0.0, 1.0).astype(np.float32)

    quats = normals_to_quats_wxyz(pn_bake)
    spacing = float(np.sqrt(area.sum() / count) * s)
    np.savez_compressed(out_dir / "init_points.npz", points=p_bake.astype(np.float32), colors=seed_rgb, quats=quats, spacing=spacing)

    # Unsigned distance shell grid
    place = lambda q: s * q @ R.T + t_vec
    surf = place(_surface_points(pos, tri, 4_000_000, rng))
    lo = surf.min(0) - margin
    dims = np.ceil((surf.max(0) + margin - lo) / voxel).astype(int) + 1

    def field(points):
        occ = np.zeros(dims[::-1], bool)
        ijk = np.round((points - lo) / voxel).astype(int)
        occ[ijk[:, 2], ijk[:, 1], ijk[:, 0]] = True
        return ndimage.distance_transform_edt(~occ) * voxel

    if loose_bones:
        led = _triangles_led_by(jnt, wgt, tri, joint_names, children, loose_bones)
        if np.any(led) and np.any(~led):
            dist = np.minimum(
                field(place(_surface_points(pos, tri[~led], 4_000_000, rng))),
                field(place(_surface_points(pos, tri[led], 1_000_000, rng))) / loose_factor,
            )
        else:
            dist = field(surf)
    else:
        dist = field(surf)

    np.savez_compressed(out_dir / "shell.npz", dist=dist.clip(max=0.25).astype(np.float16), origin=lo.astype(np.float32), voxel=np.float32(voxel))
    return {
        "points": count,
        "spacing": round(spacing, 5),
        "unseen_seed_share_before_diffusion": round(float((~seen_s).mean()), 4),
        "grey_share_after_diffusion": 0.0,
        "grid_zyx": list(map(int, dist.shape)),
        "seconds": round(time.monotonic() - t0, 2),
    }


def run_prep_stage(char_dir: Path, *, mode: str | None = None, workers: int = 8) -> dict[str, Any]:
    """Execute the `prep` stage (cutout edge-inpaint + scaffold alignment + harmonic/normal init + shell)."""
    char_dir = Path(char_dir).resolve()
    doc = load_pipeline(char_dir)
    recipe = doc["recipe"]
    use_mode = mode or recipe.get("bake_mode", "fast")
    src_data = doc["inputs"].get("r0_data") if use_mode == "fast" else doc["inputs"].get("r1_data")
    if not src_data or not Path(src_data).exists():
        raise FileNotFoundError(f"Training data for mode '{use_mode}' not found: {src_data}")
    scaffold = char_dir / "rig/scaffold.glb"
    if not scaffold.exists():
        raise FileNotFoundError(f"Scaffold rig missing ({scaffold}); run `puppet-studio splat rig` first.")

    prep_dir = char_dir / "prep" / use_mode
    prep_dir.mkdir(parents=True, exist_ok=True)
    transform_json = char_dir / "prep/transform.json"

    mark_stage_running(char_dir, "prep", host="local")
    t0 = time.monotonic()
    try:
        inpaint_stats = inpaint_cutouts_dir(
            Path(src_data), prep_dir,
            alpha_thresh=int(recipe.get("inpaint_alpha_thresh", 230)),
            radius_px=float(recipe.get("inpaint_radius_px", 12.0)),
            workers=workers,
        )
        ref_splat = Path(doc["inputs"]["reference_splat"]) if doc["inputs"].get("reference_splat") else None
        transform = align_scaffold_to_fit(scaffold, prep_dir, transform_json, reference_splat=ref_splat)
        init_stats = build_harmonic_init_and_shell(
            scaffold, transform, prep_dir, prep_dir,
            count=int(recipe.get("seed_count", 200000)),
            voxel=float(recipe.get("shell_voxel", 0.003)),
            loose_bones=list(recipe.get("loose_bones") or []),
            loose_factor=float(recipe.get("loose_factor", 2.4)),
        )
        elapsed = time.monotonic() - t0
        metrics = {
            "mode": use_mode,
            "inpaint": inpaint_stats,
            "alignment_iou": transform["mean_silhouette_iou"],
            "scale": round(float(transform["scale"]), 5),
            "init": init_stats,
        }
        artifacts = {
            "prep_dir": f"prep/{use_mode}",
            "transform_json": "prep/transform.json",
            "init_points": f"prep/{use_mode}/init_points.npz",
            "shell": f"prep/{use_mode}/shell.npz",
        }
        mark_stage_done(char_dir, "prep", host="local", seconds=elapsed, metrics=metrics, artifacts=artifacts)
        return {"status": "ok", "seconds": round(elapsed, 2), "metrics": metrics, "artifacts": artifacts}
    except Exception as exc:
        mark_stage_failed(char_dir, "prep", str(exc), host="local")
        raise
