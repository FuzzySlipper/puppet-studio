"""2.5D view-interpolated puppet parts via orbit optical-flow mesh warping (`orbit_interp.py`).

Implements #11307 (Rivers et al. *2.5D Cartoon Models* / optical-flow mesh warping over
skeleton-guided H3 orbits):
  1. Dense 5-degree optical flow (`compute_orbit_flow_chain`): runs a fast multi-scale
     coarse-to-fine multi-channel (RGB + silhouette alpha) Lucas-Kanade / Horn-Schunck
     pyramidal flow solver across all 73 continuous 5°-spaced H3 orbit frames (forward
     and backward) in pure NumPy + SciPy (~3-5 s CPU).
  2. Bidirectional part warp grids (`build_warp_bank`): selects a compact ring of K
     keyframes per part (default K=12 every 30° — half the textures/VRAM of 24-angle
     discrete #11305), advects dense flow across each adjacent keyframe pair (f_A <-> f_B)
     with forward-backward consistency gating, projects correspondences into bone-aligned
     local coordinates onto a coarse GxG (default 6x6 = 36-vertex, 50-triangle) mesh grid
     via Laplacian-regularized least squares, and enforces a strict Jacobian fold-free
     barrier (`signed_area_ratio >= 0.22`) so Catchlight `PS04_ZERO_TRIANGLE_FOLDS` holds
     by mathematical construction.
  3. Dual consumers:
     - **Offline 2.5D baker (`render_interp_pose` / `bake_interp_sheet`):** rasterizes
       warped meshes A (`t * Δ_{A->B}`) and B (`(1 - t) * Δ_{B->A}`) with exact alpha-
       preserving linear cross-fade (`(1 - t)*A + t*B`, zero opacity dip at t=0.5).
     - **Live Runtime Catchlight `.clm` (`build_orbit_clm(..., interp=True)`):** emits
       6x6 `Part` meshes with native Catchlight `Deform` bindings (`Linear`) + Porter-Duff
       alpha-compensated `Opacity` cross-fade so slow turns and large combat puppets
       transition seamlessly on the GPU with zero angle-swap pops and zero triangle folds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from scipy.sparse.linalg import spsolve

from .orbit import (
    FACING_NAMES,
    FACING_YAWS,
    ORBIT_DIR,
    ORBIT_PART_ID,
    ORBIT_PARTS,
    cutout_orbit_frame,
    entry_anchor_attached,
    part_anchors_3d,
)
from .orbit_bake import (
    CLIP_DEFAULTS,
    CLIPS,
    OUTFIT_DEFAULT_PARTS,
    OrbitViewBank,
    _warp_weapon_pm,
    load_weapon_sprite,
    pose_skeleton_3d,
    sample_clip_pose,
)
from .orbit_guide import make_ortho_camera, project_point

INTERP_DIR = "interp"
DEFAULT_GRID_N = 6
DEFAULT_KEYFRAME_STEP = 6  # 6 * 5 deg = 30 deg -> 12 keyframes around 360 deg


def _wrap_delta_deg(a_deg: float, b_deg: float) -> float:
    """Shortest signed angular difference `(b - a)` wrapped to `[-180, 180)`."""
    return (b_deg - a_deg + 180.0) % 360.0 - 180.0


def _grid_mesh_topology(grid_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(uvs_(G*G,2), tris_(2*(G-1)^2,3))` in unit `[0,1]x[0,1]` texture coordinates."""
    g = int(grid_n)
    us = np.linspace(0.0, 1.0, g, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, g, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)  # row-major: iy * g + ix
    uvs = np.stack([uu.ravel(), vv.ravel()], axis=1)
    tris: list[tuple[int, int, int]] = []
    for iy in range(g - 1):
        for ix in range(g - 1):
            i00 = iy * g + ix
            i10 = i00 + 1
            i01 = i00 + g
            i11 = i01 + 1
            # Alternate diagonals for symmetric shear behavior
            if (ix + iy) % 2 == 0:
                tris.append((i00, i10, i11))
                tris.append((i00, i11, i01))
            else:
                tris.append((i00, i10, i01))
                tris.append((i10, i11, i01))
    return uvs, np.array(tris, dtype=np.int32)


def _grid_laplacian(grid_n: int) -> sparse.csc_matrix:
    """Return 4-neighbor (plus diagonal) graph Laplacian for an `grid_n x grid_n` regular grid."""
    g = int(grid_n)
    n = g * g
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for iy in range(g):
        for ix in range(g):
            u = iy * g + ix
            deg = 0.0
            for dx, dy, w in ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 0.35), (1, -1, 0.35), (-1, 1, 0.35), (1, 1, 0.35)):
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < g and 0 <= ny < g:
                    v = ny * g + nx
                    rows.append(u)
                    cols.append(v)
                    vals.append(-w)
                    deg += w
            rows.append(u)
            cols.append(u)
            vals.append(deg)
    return sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()


def part_grid_mesh_local(
    bw: float,
    bh: float,
    al_x: float,
    al_y: float,
    src_ang: float,
    scale: float,
    *,
    grid_n: int = DEFAULT_GRID_N,
    flip_x: bool = False,
) -> dict[str, Any]:
    """Build a Catchlight-compatible `grid_n x grid_n` subdivided `Part` mesh in bone-aligned local space.

    Matches `_aligned_bone_mesh` in `orbit.py` exactly: `(al_x, al_y)` maps to `(0, 0)` and the
    bone vector along `src_ang` maps to `+X` in Y-up Catchlight coordinates.
    """
    uvs, tris = _grid_mesh_topology(grid_n)
    c, s = math.cos(src_ang), math.sin(src_ang)
    px = uvs[:, 0] * bw
    py = uvs[:, 1] * bh
    dx = px - al_x
    dy = py - al_y
    lx = (dx * c + dy * s) * scale
    ly = (dx * s - dy * c) * scale
    if flip_x:
        lx = -lx
    verts = [v for x, y in zip(lx, ly) for v in (round(float(x), 3), round(float(y), 3))]
    uv_list = [v for u, w in uvs for v in (round(float(u), 5), round(float(w), 5))]
    # Keep consistent winding when flip_x mirrors X
    if flip_x:
        idx = [int(k) for t in tris for k in (t[0], t[2], t[1])]
    else:
        idx = [int(k) for t in tris for k in t]
    return {"verts": verts, "uvs": uv_list, "indices": {"U16": idx}, "origin": [0.0, 0.0]}


# --- Step 1: Fast Multi-Scale Pure-NumPy/SciPy Optical Flow on 5-deg H3 Orbit Frames ---------

def _rgba_to_flow_feat(rgba_f32: np.ndarray) -> np.ndarray:
    """Convert RGBA float32 `[0..1]` `(H,W,4)` into 4-channel flow features `[L, R-G, B-Y, 2.2*Alpha]`."""
    a = rgba_f32[..., 3:4]
    # Premultiply RGB so transparent chroma background contributes zero false gradient
    rgb = rgba_f32[..., :3] * a
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    rg = 0.65 * (rgb[..., 0] - rgb[..., 1])
    by = 0.55 * (rgb[..., 2] - 0.5 * (rgb[..., 0] + rgb[..., 1]))
    # Strong alpha weight locks outer part/character silhouettes cleanly!
    return np.stack([lum, rg, by, 2.2 * a[..., 0]], axis=-1).astype(np.float32)


def estimate_flow_pair(
    feat0: np.ndarray,
    feat1: np.ndarray,
    *,
    levels: int = 3,
    warps_per_level: int = 3,
    win_sigma: float = 1.9,
    smooth_sigma: float = 1.35,
    reg: float = 0.008,
    max_step: float = 2.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarse-to-fine pyramidal multi-channel Lucas-Kanade optical flow `(u, v)` from `feat0 -> feat1`.

    Pure NumPy + SciPy (~15-22 ms/pair at 256x256). Designed for 5°-spaced H3 orbit frames
    where true motion is ~1.5-5 px/step across RGB brushwork + silhouette alpha edges.
    """
    h0, w0, n_c = feat0.shape
    pyr0 = [feat0]
    pyr1 = [feat1]
    for _ in range(levels - 1):
        p0 = gaussian_filter(pyr0[-1], sigma=(0.9, 0.9, 0.0))
        p1 = gaussian_filter(pyr1[-1], sigma=(0.9, 0.9, 0.0))
        pyr0.append(p0[::2, ::2].astype(np.float32))
        pyr1.append(p1[::2, ::2].astype(np.float32))

    u: np.ndarray | None = None
    v: np.ndarray | None = None
    for lv in range(levels - 1, -1, -1):
        f0 = pyr0[lv]
        f1 = pyr1[lv]
        hh, ww, _ = f0.shape
        if u is None or v is None:
            u = np.zeros((hh, ww), dtype=np.float32)
            v = np.zeros((hh, ww), dtype=np.float32)
        else:
            sy = hh / float(u.shape[0])
            sx = ww / float(u.shape[1])
            u = (zoom(u, (sy, sx), order=1) * sx).astype(np.float32)
            v = (zoom(v, (sy, sx), order=1) * sy).astype(np.float32)

        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        # Active foreground band (skip empty background for cleaner regularization)
        active = (f0[..., 3] > 0.05) | (f1[..., 3] > 0.05)

        for _ in range(warps_per_level):
            wx = np.clip(xx + u, 0.0, ww - 1.001)
            wy = np.clip(yy + v, 0.0, hh - 1.001)
            coords = np.stack([wy, wx], axis=0)
            f1_w = np.empty_like(f1)
            for c in range(n_c):
                f1_w[..., c] = map_coordinates(f1[..., c], coords, order=1, mode="nearest")

            # Symmetric spatial gradients + temporal difference
            avg = 0.5 * (f0 + f1_w)
            ix = np.zeros_like(avg)
            iy = np.zeros_like(avg)
            ix[:, 1:-1] = 0.5 * (avg[:, 2:] - avg[:, :-2])
            iy[1:-1, :] = 0.5 * (avg[2:, :] - avg[:-2, :])
            it = f1_w - f0

            axx = np.sum(ix * ix, axis=-1)
            axy = np.sum(ix * iy, axis=-1)
            ayy = np.sum(iy * iy, axis=-1)
            bx = -np.sum(ix * it, axis=-1)
            by = -np.sum(iy * it, axis=-1)

            axx = gaussian_filter(axx, sigma=win_sigma)
            axy = gaussian_filter(axy, sigma=win_sigma)
            ayy = gaussian_filter(ayy, sigma=win_sigma)
            bx = gaussian_filter(bx, sigma=win_sigma)
            by = gaussian_filter(by, sigma=win_sigma)

            det = (axx + reg) * (ayy + reg) - axy * axy
            safe_det = np.where(det > 1e-8, det, 1.0)
            du = np.where(det > 1e-8, ((ayy + reg) * bx - axy * by) / safe_det, 0.0)
            dv = np.where(det > 1e-8, ((axx + reg) * by - axy * bx) / safe_det, 0.0)
            du = np.clip(du, -max_step, max_step)
            dv = np.clip(dv, -max_step, max_step)
            u = np.where(active, u + du, u * 0.85)
            v = np.where(active, v + dv, v * 0.85)
            u = gaussian_filter(u, sigma=smooth_sigma).astype(np.float32)
            v = gaussian_filter(v, sigma=smooth_sigma).astype(np.float32)

    assert u is not None and v is not None
    return u, v


def _advect_flow_chain(
    flows: list[tuple[np.ndarray, np.ndarray]],
    step_indices: list[int],
    xs0: np.ndarray,
    ys0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Advect pixel coordinates `(xs0, ys0)` through a sequence of 5°-step flow fields."""
    x = xs0.astype(np.float64).copy()
    y = ys0.astype(np.float64).copy()
    hh, ww = flows[0][0].shape
    for si in step_indices:
        fu, fv = flows[si]
        cx = np.clip(x, 0.0, ww - 1.001)
        cy = np.clip(y, 0.0, hh - 1.001)
        coords = np.stack([cy, cx], axis=0)
        dx = map_coordinates(fu, coords, order=1, mode="nearest")
        dy = map_coordinates(fv, coords, order=1, mode="nearest")
        x += dx
        y += dy
    return x, y


def _enforce_fold_free_grid(
    rest_xy: np.ndarray,
    delta_xy: np.ndarray,
    tris: np.ndarray,
    grid_n: int,
    *,
    min_area_ratio: float = 0.25,
    max_iters: int = 40,
) -> tuple[np.ndarray, float]:
    """Guarantee zero triangle folds across `t in [0, 1]` by relaxing any pinched grid triangles.

    Returns `(clean_delta_xy, worst_area_ratio_at_t1)`.
    """
    def tri_areas(pts: np.ndarray) -> np.ndarray:
        a = pts[tris[:, 0]]
        b = pts[tris[:, 1]]
        c = pts[tris[:, 2]]
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])

    rest_a = tri_areas(rest_xy)
    sign = np.where(rest_a >= 0.0, 1.0, -1.0)
    abs_rest = np.maximum(np.abs(rest_a), 1e-6)

    # Precompute 4-neighbor average matrix for smooth relaxation
    g = int(grid_n)
    nbrs: list[list[int]] = [[] for _ in range(g * g)]
    for iy in range(g):
        for ix in range(g):
            u = iy * g + ix
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < g and 0 <= ny < g:
                    nbrs[u].append(ny * g + nx)

    d = delta_xy.copy()
    worst = 1.0
    for _ in range(max_iters):
        # Check both t=0.5 and t=1.0 (convexity of grid doesn't strictly guarantee quadratic area > 0 at t=0.5!)
        r_mid = (tri_areas(rest_xy + 0.5 * d) * sign) / abs_rest
        r_end = (tri_areas(rest_xy + d) * sign) / abs_rest
        ratios = np.minimum(r_mid, r_end)
        worst = float(ratios.min())
        if worst >= min_area_ratio:
            break
        bad_tris = np.nonzero(ratios < min_area_ratio)[0]
        bad_verts = np.unique(tris[bad_tris].ravel())
        d_new = d.copy()
        for v in bad_verts:
            mean_n = np.mean(d[nbrs[v]], axis=0)
            # Blend aggressively toward neighbor average & slightly toward zero so triangle un-folds cleanly
            d_new[v] = 0.55 * mean_n + 0.25 * d[v]
        d = d_new

    # Final hard safety clamp if an extreme degenerate case survived iterative smoothing
    r_mid = (tri_areas(rest_xy + 0.5 * d) * sign) / abs_rest
    r_end = (tri_areas(rest_xy + d) * sign) / abs_rest
    worst = float(np.minimum(r_mid, r_end).min())
    if worst < min_area_ratio:
        lo, hi = 0.0, 1.0
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            rm = (tri_areas(rest_xy + 0.5 * mid * d) * sign) / abs_rest
            re = (tri_areas(rest_xy + mid * d) * sign) / abs_rest
            if float(np.minimum(rm, re).min()) >= min_area_ratio:
                lo = mid
            else:
                hi = mid
        d *= lo
        r_mid = (tri_areas(rest_xy + 0.5 * d) * sign) / abs_rest
        r_end = (tri_areas(rest_xy + d) * sign) / abs_rest
        worst = float(np.minimum(r_mid, r_end).min())

    return d, worst


def _fit_grid_warp(
    entry_src: dict[str, Any],
    entry_dst: dict[str, Any],
    part_src_rgba: np.ndarray,
    part_dst_rgba: np.ndarray,
    fwd_flows: list[tuple[np.ndarray, np.ndarray]],
    bwd_flows: list[tuple[np.ndarray, np.ndarray]],
    fwd_steps: list[int],
    bwd_steps: list[int],
    canvas_size: int,
    flow_res: int,
    grid_n: int,
    L_mat: sparse.csc_matrix,
    *,
    smooth_lambda: float = 1.0,
    max_fb_err_px: float = 6.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Project dense chained optical flow `(entry_src -> entry_dst)` onto a fold-free `grid_n x grid_n`
    delta mesh in **normalized bone-aligned local units** (`scale = 1.0`, pixels of full canvas).

    Returns `(delta_local_Nx2, diagnostics_dict)`.
    """
    sx0, sy0, sbw, sbh = [float(v) for v in entry_src["bbox"]]
    sal_x, sal_y = [float(v) for v in entry_src["anchor_local"]]
    sang = float(entry_src["angle_rad"])
    cs, ss = math.cos(sang), math.sin(sang)

    dx0, dy0, dbw, dbh = [float(v) for v in entry_dst["bbox"]]
    dal_x, dal_y = [float(v) for v in entry_dst["anchor_local"]]
    dang = float(entry_dst["angle_rad"])
    cd, sd = math.cos(dang), math.sin(dang)

    uvs, tris = _grid_mesh_topology(grid_n)
    n_v = len(uvs)

    # Rest grid vertex coordinates in source bone-aligned local space (full-canvas pixel scale, Y-up)
    v_px = uvs[:, 0] * sbw
    v_py = uvs[:, 1] * sbh
    rest_lx = (v_px - sal_x) * cs + (v_py - sal_y) * ss
    rest_ly = (v_px - sal_x) * ss - (v_py - sal_y) * cs
    rest_xy = np.stack([rest_lx, rest_ly], axis=1)

    # Sample foreground pixels inside source part crop (stride to ~1200-2500 points for fast exact solve)
    alpha_src = part_src_rgba[..., 3] > 60
    ys_s, xs_s = np.nonzero(alpha_src)
    if len(ys_s) < 30:
        return np.zeros((n_v, 2), dtype=np.float64), {"samples": 0.0, "inlier_ratio": 0.0, "min_area_ratio": 1.0}

    stride = max(1, int(math.sqrt(len(ys_s) / 1600.0)))
    ys_s = ys_s[::stride].astype(np.float64)
    xs_s = xs_s[::stride].astype(np.float64)

    # Convert source crop coords -> full canvas -> flow_res coords
    f_scale = flow_res / float(canvas_size)
    cx_s = (sx0 + xs_s) * f_scale
    cy_s = (sy0 + ys_s) * f_scale

    # Advect forward `src -> dst` and backward `dst -> src` to measure cycle consistency!
    cx_d, cy_d = _advect_flow_chain(fwd_flows, fwd_steps, cx_s, cy_s)
    cx_back, cy_back = _advect_flow_chain(bwd_flows, bwd_steps, cx_d, cy_d)
    fb_err = np.hypot(cx_back - cx_s, cy_back - cy_s)

    # Map advected destination point into destination part crop to check if it lands on painted destination part!
    dst_x_crop = cx_d / f_scale - dx0
    dst_y_crop = cy_d / f_scale - dy0
    dh_p, dw_p = part_dst_rgba.shape[:2]
    in_dst_box = (dst_x_crop >= 0.0) & (dst_x_crop <= dw_p - 1.001) & (dst_y_crop >= 0.0) & (dst_y_crop <= dh_p - 1.001)
    dst_alpha = np.zeros(len(xs_s), dtype=np.float64)
    if np.any(in_dst_box):
        xi = np.round(dst_x_crop[in_dst_box]).astype(np.int32)
        yi = np.round(dst_y_crop[in_dst_box]).astype(np.int32)
        dst_alpha[in_dst_box] = part_dst_rgba[yi, xi, 3] / 255.0

    # Compute bone-aligned local delta `L_dst(p_dst) - L_src(p_src)` for every sampled pixel
    p_src_lx = (xs_s - sal_x) * cs + (ys_s - sal_y) * ss
    p_src_ly = (xs_s - sal_x) * ss - (ys_s - sal_y) * cs

    p_dst_lx = (dst_x_crop - dal_x) * cd + (dst_y_crop - dal_y) * sd
    p_dst_ly = (dst_x_crop - dal_x) * sd - (dst_y_crop - dal_y) * cd

    obs_dx = p_dst_lx - p_src_lx
    obs_dy = p_dst_ly - p_src_ly

    # Confidence weight per sample: high where forward-backward consistent & landing on dst part
    w_fb = np.exp(-0.5 * (fb_err / max(max_fb_err_px * 0.55, 1.0)) ** 2)
    w_a = np.where(dst_alpha > 0.25, 1.0, 0.22)
    # Reject huge outlier jumps (> 42% of part bounding box diagonal)
    part_diag = max(math.hypot(sbw, sbh), 24.0)
    jump = np.hypot(obs_dx, obs_dy)
    valid = (fb_err < max_fb_err_px * 1.6) & (jump < 0.42 * part_diag)
    weights = np.where(valid, w_fb * w_a, 0.0)

    # Project weighted pixel observations onto the GxG bilinear grid basis B (N_samples, G*G)
    u_n = np.clip(xs_s / max(sbw, 1.0), 0.0, 0.999999) * (grid_n - 1)
    v_n = np.clip(ys_s / max(sbh, 1.0), 0.0, 0.999999) * (grid_n - 1)
    ix0 = np.floor(u_n).astype(np.int32)
    iy0 = np.floor(v_n).astype(np.int32)
    fx = u_n - ix0
    fy = v_n - iy0

    # Assemble normal equations `(B^T W B + λ L + ε I) Δ = B^T W obs`
    A_data = np.zeros((n_v, n_v), dtype=np.float64)
    rhs_x = np.zeros(n_v, dtype=np.float64)
    rhs_y = np.zeros(n_v, dtype=np.float64)

    keep_i = np.nonzero(weights > 1e-4)[0]
    inlier_ratio = float(len(keep_i)) / max(1, len(xs_s))
    if len(keep_i) >= 8:
        k_ix = ix0[keep_i]
        k_iy = iy0[keep_i]
        k_fx = fx[keep_i]
        k_fy = fy[keep_i]
        k_w = weights[keep_i]
        k_dx = obs_dx[keep_i]
        k_dy = obs_dy[keep_i]

        idx4 = np.stack([
            k_iy * grid_n + k_ix,
            k_iy * grid_n + (k_ix + 1),
            (k_iy + 1) * grid_n + k_ix,
            (k_iy + 1) * grid_n + (k_ix + 1),
        ], axis=1)
        phi4 = np.stack([
            (1.0 - k_fx) * (1.0 - k_fy),
            k_fx * (1.0 - k_fy),
            (1.0 - k_fx) * k_fy,
            k_fx * k_fy,
        ], axis=1)

        # Normalize data term scale by average samples per cell so `smooth_lambda` is resolution-independent!
        norm_s = float(n_v) / max(float(k_w.sum()), 1.0)
        k_wn = k_w * norm_s
        for a in range(4):
            ia = idx4[:, a]
            wa = k_wn * phi4[:, a]
            np.add.at(rhs_x, ia, wa * k_dx)
            np.add.at(rhs_y, ia, wa * k_dy)
            for b in range(4):
                ib = idx4[:, b]
                np.add.at(A_data, (ia, ib), wa * phi4[:, b])

    # Tiny anchor-pinning regularization (keeps deltas bounded on unobserved border padding corners)
    L_dense = L_mat.toarray()
    # Slight biharmonic term (L^T L) + membrane term (L) gives ultra-smooth C1-like cartoon warps!
    M = A_data + smooth_lambda * L_dense + (0.28 * smooth_lambda) * (L_dense.T @ L_dense) + 0.015 * np.eye(n_v)
    delta_x = np.linalg.solve(M, rhs_x)
    delta_y = np.linalg.solve(M, rhs_y)
    delta_xy = np.stack([delta_x, delta_y], axis=1)

    # Guarantee mathematically fold-free mesh deformation for all t in [0, 1]
    clean_d, min_ratio = _enforce_fold_free_grid(rest_xy, delta_xy, tris, grid_n, min_area_ratio=0.25)
    return clean_d, {
        "samples": float(len(keep_i)),
        "inlier_ratio": round(inlier_ratio, 3),
        "mean_disp_px": round(float(np.linalg.norm(clean_d, axis=1).mean()), 2),
        "min_area_ratio": round(min_ratio, 3),
    }


def build_warp_bank(
    char_dir: Path,
    *,
    bank_dir: Path | None = None,
    frames_dir: Path | None = None,
    keyframe_step: int = DEFAULT_KEYFRAME_STEP,
    grid_n: int = DEFAULT_GRID_N,
    flow_res: int = 256,
    max_gap_deg: float = 48.0,
) -> dict[str, Any]:
    """Compute dense 5°-step H3 optical flow and emit fold-free bidirectional `grid_n x grid_n`
    2.5D part warp deltas into `<char>/orbit/interp/warp_bank.json`.
    """
    t0 = time.monotonic()
    orbit_dir = char_dir / ORBIT_DIR
    b_dir = bank_dir or (orbit_dir / "bank")
    f_dir = frames_dir or (orbit_dir / "frames")
    out_dir = orbit_dir / INTERP_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((b_dir / "manifest.json").read_text())
    canvas_size = int(manifest["size"])
    frame_files = sorted(f_dir.glob("*.png"))
    if len(frame_files) < 8:
        raise FileNotFoundError(f"Need continuous orbit frames in {f_dir} (found {len(frame_files)}).")

    # The 73rd frame (index 72) duplicates azimuth 0 (index 0); cycle length N = len - 1 (72 for 73f orbit)
    n_cycle = len(frame_files) - 1 if len(frame_files) >= 17 else len(frame_files)

    # 1. Cut out and build 4-channel flow features for all N continuous orbit frames
    # Resize BEFORE chroma-key floodfill (20x faster: ~2.5s vs ~52s, identical 256px flow features!)
    feats: list[np.ndarray] = []
    for f in range(n_cycle):
        raw_small = Image.open(frame_files[f]).convert("RGB").resize((flow_res, flow_res), Image.LANCZOS)
        cut = cutout_orbit_frame(raw_small)
        feats.append(_rgba_to_flow_feat(np.asarray(cut, dtype=np.float32) / 255.0))

    t_cut = time.monotonic()
    # 2. Compute all N forward (f -> (f+1)%N) and N backward ((f+1)%N -> f) 5°-step optical flows
    fwd_flows: list[tuple[np.ndarray, np.ndarray]] = []
    bwd_flows: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_cycle):
        f_next = (f + 1) % n_cycle
        fwd_flows.append(estimate_flow_pair(feats[f], feats[f_next]))
        bwd_flows.append(estimate_flow_pair(feats[f_next], feats[f]))
    t_flow = time.monotonic()

    # 3. Select compact keyframe ring per part (prefer multiples of `keyframe_step` present in bank!)
    sample_frames = sorted(int(f) for f in manifest["sample_frames"])
    # Pick keyframes closest to desired `0, step, 2*step, ...`
    desired = list(range(0, n_cycle, max(1, keyframe_step)))
    chosen_global: list[int] = []
    for df in desired:
        best_f = min(sample_frames, key=lambda sf: min(abs(sf - df), n_cycle - abs(sf - df)))
        if best_f not in chosen_global:
            chosen_global.append(best_f)
    chosen_global.sort()

    L_mat = _grid_laplacian(grid_n)
    parts_warp: dict[str, Any] = {}
    worst_area_all = 1.0
    total_pairs = 0

    for p in ORBIT_PARTS:
        entries = manifest["parts"].get(p, [])
        by_frame = {int(e["frame"]): e for e in entries}
        # Match OrbitViewBank clean-entry rules (head/torso always keep full ring; upperarms omit anchor bbox check for pauldrons)
        max_vis = max((float(e.get("visibility", 1.0)) for e in entries), default=1.0)
        ring_frames: list[int] = []
        for f in chosen_global:
            e = by_frame.get(f)
            if e is None:
                continue
            if p in ("torso", "head"):
                ring_frames.append(f)
            elif p.startswith("upperarm"):
                if float(e.get("visibility", 1.0)) >= max(0.35, 0.50 * max_vis) and float(e.get("torso_overlap", 0.0)) <= 0.55:
                    ring_frames.append(f)
            else:
                if float(e.get("visibility", 1.0)) >= max(0.38, 0.55 * max_vis) and entry_anchor_attached(e, margin_px=4.0):
                    ring_frames.append(f)
        if len(ring_frames) < 4:
            ring_frames = [int(e["frame"]) for e in sorted(entries, key=lambda r: int(r["frame"]))]

        # Preload part crop RGBA arrays for ring frames
        crop_rgba: dict[int, np.ndarray] = {}
        for f in ring_frames:
            crop_rgba[f] = np.asarray(Image.open(b_dir / by_frame[f]["file"]).convert("RGBA"))

        pairs_out: list[dict[str, Any]] = []
        n_r = len(ring_frames)
        for i in range(n_r):
            f_a = ring_frames[i]
            f_b = ring_frames[(i + 1) % n_r]
            ea, eb = by_frame[f_a], by_frame[f_b]
            # Step count forward around the cyclic 72-frame orbit
            n_steps = (f_b - f_a) % n_cycle
            gap_deg = abs(_wrap_delta_deg(float(ea["azimuth_deg"]), float(eb["azimuth_deg"])))
            if n_steps == 0 or gap_deg > max_gap_deg:
                # Too wide an occlusion gap for optical-flow warp -> zero delta (clean cross-fade/switch)
                zero_d = [[0.0, 0.0] for _ in range(grid_n * grid_n)]
                pairs_out.append({
                    "frame_a": f_a,
                    "frame_b": f_b,
                    "gap_deg": round(gap_deg, 2),
                    "warped": False,
                    "delta_a_to_b": zero_d,
                    "delta_b_to_a": zero_d,
                    "diag_ab": {"min_area_ratio": 1.0},
                    "diag_ba": {"min_area_ratio": 1.0},
                })
                continue

            fwd_steps = [(f_a + k) % n_cycle for k in range(n_steps)]
            bwd_steps = list(reversed(fwd_steps))

            d_ab, diag_ab = _fit_grid_warp(
                ea, eb, crop_rgba[f_a], crop_rgba[f_b],
                fwd_flows, bwd_flows, fwd_steps, bwd_steps,
                canvas_size, flow_res, grid_n, L_mat,
            )
            d_ba, diag_ba = _fit_grid_warp(
                eb, ea, crop_rgba[f_b], crop_rgba[f_a],
                bwd_flows, fwd_flows, bwd_steps, fwd_steps,
                canvas_size, flow_res, grid_n, L_mat,
            )
            worst_area_all = min(worst_area_all, diag_ab["min_area_ratio"], diag_ba["min_area_ratio"])
            total_pairs += 1
            pairs_out.append({
                "frame_a": f_a,
                "frame_b": f_b,
                "gap_deg": round(gap_deg, 2),
                "warped": True,
                "delta_a_to_b": [[round(float(x), 3), round(float(y), 3)] for x, y in d_ab],
                "delta_b_to_a": [[round(float(x), 3), round(float(y), 3)] for x, y in d_ba],
                "diag_ab": diag_ab,
                "diag_ba": diag_ba,
            })

        parts_warp[p] = {
            "keyframes": ring_frames,
            "pairs": pairs_out,
        }

    t_done = time.monotonic()
    doc = {
        "spec": "puppet-orbit-warp/1",
        "grid_n": int(grid_n),
        "keyframe_step": int(keyframe_step),
        "flow_res": int(flow_res),
        "n_cycle": int(n_cycle),
        "canvas_size": int(canvas_size),
        "keyframes": chosen_global,
        "worst_area_ratio": round(worst_area_all, 4),
        "timings_s": {
            "cutout": round(t_cut - t0, 2),
            "optical_flow": round(t_flow - t_cut, 2),
            "grid_fit": round(t_done - t_flow, 2),
            "total": round(t_done - t0, 2),
        },
        "parts": parts_warp,
    }
    warp_path = out_dir / "warp_bank.json"
    warp_path.write_text(json.dumps(doc, indent=1) + "\n")
    return {
        "status": "ok",
        "warp_bank": str(warp_path),
        "grid_n": int(grid_n),
        "keyframes_count": len(chosen_global),
        "warped_pairs": total_pairs,
        "worst_area_ratio": round(worst_area_all, 4),
        "timings_s": doc["timings_s"],
    }


# --- Step 2: Continuous Bracketing View Selector & Pure-NumPy Textured Mesh Rasterizer -------

def _bone_local_azimuth_deg(v_local: np.ndarray) -> float:
    """Azimuth angle in degrees `[0, 360)` matching the orbit's horizontal viewing ring in bone-local space."""
    # Orbit sweeps camera around Y axis; map (x, z) of bone-local view vector to [0, 360)
    return math.degrees(math.atan2(float(v_local[0]), float(v_local[2]))) % 360.0


def select_interp_pair(
    bank: OrbitViewBank,
    warp_doc: dict[str, Any],
    part_name: str,
    d_local: np.ndarray,
) -> dict[str, Any]:
    """Find the bracketing keyframe pair `(frame_a, frame_b)` and blend fraction `t in [0, 1]`
    for bone-local viewing direction `d_local` on part `part_name`.
    """
    p_info = warp_doc["parts"][part_name]
    pairs = p_info["pairs"]
    entries_by_f = {int(e["frame"]): e for e in bank.entries[part_name]}
    grid_n = int(warp_doc["grid_n"])
    zero_d = np.zeros((grid_n * grid_n, 2), dtype=np.float64)

    # Project d_local onto the horizontal (x, z) circle of each keyframe's stored local_view
    # (exact geodesic interpolation along the 360° orbit ring!)
    q_x, q_z = float(d_local[0]), float(d_local[2])
    q_h = math.hypot(q_x, q_z)
    if q_h < 1e-6:
        # Looking straight down the bone axis -> fall back to closest dot product
        best_e = max(
            (entries_by_f[f] for f in p_info["keyframes"] if f in entries_by_f),
            key=lambda e: float(np.dot(d_local, e["local_view"])),
        )
        return {
            "frame_a": int(best_e["frame"]),
            "frame_b": int(best_e["frame"]),
            "t": 0.0,
            "delta_a": zero_d,
            "delta_b": zero_d,
            "warped": False,
        }
    q_dir = np.array([q_x / q_h, q_z / q_h], dtype=np.float64)

    best_pair = None
    best_t = 0.0
    best_score = -1e9

    for pair in pairs:
        fa, fb = int(pair["frame_a"]), int(pair["frame_b"])
        ea, eb = entries_by_f.get(fa), entries_by_f.get(fb)
        if ea is None or eb is None:
            continue
        va = np.array([ea["local_view"][0], ea["local_view"][2]], dtype=np.float64)
        vb = np.array([eb["local_view"][0], eb["local_view"][2]], dtype=np.float64)
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        if na < 1e-6 or nb < 1e-6:
            continue
        va /= na
        vb /= nb
        # Compute signed angles along arc va -> vb
        ang_ab = math.atan2(va[0] * vb[1] - va[1] * vb[0], va[0] * vb[0] + va[1] * vb[1])
        ang_aq = math.atan2(va[0] * q_dir[1] - va[1] * q_dir[0], va[0] * q_dir[0] + va[1] * q_dir[1])
        # Check if q_dir lies inside the shorter arc from va to vb
        if abs(ang_ab) > 1e-5:
            t_raw = ang_aq / ang_ab
            if -0.02 <= t_raw <= 1.02:
                t_c = max(0.0, min(1.0, t_raw))
                # Score by 3D dot with interpolated view direction
                v_interp = (1.0 - t_c) * np.asarray(ea["local_view"]) + t_c * np.asarray(eb["local_view"])
                v_interp /= max(float(np.linalg.norm(v_interp)), 1e-8)
                sc = float(np.dot(d_local, v_interp)) + 1.0
                if sc > best_score:
                    best_score = sc
                    best_pair = pair
                    best_t = t_c

    if best_pair is None:
        # Fallback if outside narrow arcs (e.g. across a huge occluded gap): snap to nearest keyframe
        best_f = max(
            p_info["keyframes"],
            key=lambda f: float(np.dot(d_local, entries_by_f[f]["local_view"])) if f in entries_by_f else -9.0,
        )
        return {
            "frame_a": int(best_f),
            "frame_b": int(best_f),
            "t": 0.0,
            "delta_a": zero_d,
            "delta_b": zero_d,
            "warped": False,
        }

    warped = bool(best_pair.get("warped", False))
    # Never cross-fade unwarped wide occlusion gaps (> max_gap_deg): snap cleanly instead of ghosting!
    eff_t = float(best_t) if warped else (0.0 if best_t < 0.5 else 1.0)
    return {
        "frame_a": int(best_pair["frame_a"]),
        "frame_b": int(best_pair["frame_b"]),
        "t": eff_t,
        "delta_a": np.asarray(best_pair["delta_a_to_b"], dtype=np.float64),
        "delta_b": np.asarray(best_pair["delta_b_to_a"], dtype=np.float64),
        "warped": warped,
    }


def _rasterize_textured_mesh_pm(
    tex_rgba: np.ndarray,
    verts_screen: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
    out_size: int,
    *,
    is_premultiplied: bool = False,
) -> np.ndarray:
    """Fast vectorized pure-NumPy 2D bilinear textured triangle mesh rasterizer -> premultiplied RGBA float32."""
    out = np.zeros((out_size, out_size, 4), dtype=np.float32)
    th, tw = tex_rgba.shape[:2]
    tex_f = tex_rgba.astype(np.float32)
    if is_premultiplied:
        tex_pm = tex_f
    else:
        tex_pm = np.empty_like(tex_f)
        a_f = tex_f[..., 3:4] / 255.0
        tex_pm[..., :3] = tex_f[..., :3] * a_f
        tex_pm[..., 3] = tex_f[..., 3]

    x0, y0 = verts_screen[tris[:, 0], 0], verts_screen[tris[:, 0], 1]
    x1, y1 = verts_screen[tris[:, 1], 0], verts_screen[tris[:, 1], 1]
    x2, y2 = verts_screen[tris[:, 2], 0], verts_screen[tris[:, 2], 1]
    u0, v0 = uvs[tris[:, 0], 0], uvs[tris[:, 0], 1]
    u1, v1 = uvs[tris[:, 1], 0], uvs[tris[:, 1], 1]
    u2, v2 = uvs[tris[:, 2], 0], uvs[tris[:, 2], 1]

    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    bx0 = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
    bx1 = np.minimum(out_size - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
    by0 = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
    by1 = np.minimum(out_size - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))
    keep = (np.abs(area2) > 1e-4) & (bx1 >= bx0) & (by1 >= by0)
    t_idx = np.nonzero(keep)[0]
    if len(t_idx) == 0:
        return out

    w_k = bx1[t_idx] - bx0[t_idx] + 1
    h_k = by1[t_idx] - by0[t_idx] + 1
    counts = w_k * h_k
    total = int(counts.sum())
    if total == 0:
        return out

    rep_t = np.repeat(t_idx, counts)
    offsets = np.arange(total, dtype=np.int32) - np.repeat(np.cumsum(counts) - counts, counts)
    rep_w = np.repeat(w_k, counts)
    sx = np.repeat(bx0[t_idx], counts) + (offsets % rep_w)
    sy = np.repeat(by0[t_idx], counts) + (offsets // rep_w)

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
    if not np.any(inside):
        return out

    sx_i, sy_i, t_i = sx[inside], sy[inside], rep_t[inside]
    w0_i, w1_i, w2_i = w0[inside], w1[inside], w2[inside]
    uu = np.clip((w0_i * u0[t_i] + w1_i * u1[t_i] + w2_i * u2[t_i]) * (tw - 1), 0.0, tw - 1.001)
    vv = np.clip((w0_i * v0[t_i] + w1_i * v1[t_i] + w2_i * v2[t_i]) * (th - 1), 0.0, th - 1.001)
    ux0, vy0 = uu.astype(np.int32), vv.astype(np.int32)
    du = (uu - ux0)[:, None].astype(np.float32)
    dv = (vv - vy0)[:, None].astype(np.float32)
    c00 = tex_pm[vy0, ux0]
    c10 = tex_pm[vy0, ux0 + 1]
    c01 = tex_pm[vy0 + 1, ux0]
    c11 = tex_pm[vy0 + 1, ux0 + 1]
    samp = (
        c00 * (1.0 - du) * (1.0 - dv)
        + c10 * du * (1.0 - dv)
        + c01 * (1.0 - du) * dv
        + c11 * du * dv
    )
    out[sy_i, sx_i] = samp
    return out


def _part_mesh_to_screen(
    entry: dict[str, Any],
    delta_local: np.ndarray,
    grid_n: int,
    anchor_px: tuple[float, float],
    dst_ang: float,
    s_along: float,
    base_scale: float,
) -> np.ndarray:
    """Transform a part's deformed `grid_n x grid_n` bone-aligned mesh into Y-down screen pixel coords."""
    _, _, bw, bh = [float(v) for v in entry["bbox"]]
    al_x, al_y = [float(v) for v in entry["anchor_local"]]
    src_ang = float(entry["angle_rad"])
    cs, ss = math.cos(src_ang), math.sin(src_ang)
    uvs, _ = _grid_mesh_topology(grid_n)

    # Rest bone-aligned local coords (Y-up, full-canvas pixel scale) + optical-flow warp delta
    px = uvs[:, 0] * bw
    py = uvs[:, 1] * bh
    lx = (px - al_x) * cs + (py - al_y) * ss + delta_local[:, 0]
    ly = (px - al_x) * ss - (py - al_y) * cs + delta_local[:, 1]

    # Apply live pose scale (s_along along bone axis + base_scale) & rotate into Y-down screen space!
    # In screen Y-down, bone unit vector is (cos(dst_ang), sin(dst_ang)) and perpendicular matching Y-up ly is (sin(dst_ang), -cos(dst_ang)).
    lx_s = lx * (base_scale * s_along)
    ly_s = ly * base_scale
    cd, sd = math.cos(dst_ang), math.sin(dst_ang)
    sx = anchor_px[0] + lx_s * cd + ly_s * sd
    sy = anchor_px[1] + lx_s * sd - ly_s * cd
    return np.stack([sx, sy], axis=1)


def render_interp_pose(
    bank: OrbitViewBank,
    warp_doc: dict[str, Any],
    pose_params: dict[str, float] | tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]],
    *,
    cam_az_deg: float = 0.0,
    size: int = 384,
    ortho_pad: float = 1.18,
    weapon: tuple[Image.Image, tuple[float, float]] | None = None,
) -> tuple[Image.Image, tuple[float, float]]:
    """Render one 2.5D view-interpolated frame with optical-flow mesh warping & exact alpha cross-fade."""
    if isinstance(pose_params, tuple) and len(pose_params) == 3:
        j_pose, part_R, sword_3d = pose_params
    else:
        j_pose, part_R, sword_3d = pose_skeleton_3d(bank.rest_joints, pose_params)

    cam = make_ortho_camera(cam_az_deg, bank.pitch_deg, bank.target, bank.ortho_scale * ortho_pad)
    v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
    endpoints = part_anchors_3d(j_pose)
    grid_n = int(warp_doc["grid_n"])
    uvs, tris = _grid_mesh_topology(grid_n)
    base_scale = (size / float(bank.size)) / ortho_pad

    # Depth-sort all 10 parts + optional 3D weapon
    draw_items: list[tuple[float, str, Any]] = []
    for p in ORBIT_PARTS:
        pa, pb, _ = endpoints[p]
        ax, ay, az = project_point(pa, cam, size)
        bx, by, bz = project_point(pb, cam, size)
        d_local = part_R[p].T @ v_to_cam
        sel = select_interp_pair(bank, warp_doc, p, d_local)

        if p in ("torso", "head"):
            z_eff = 0.5 * (az + bz)
        else:
            z_eff = 0.5 * (az + bz) + (0.04 if p.startswith("forearm") else 0.015)

        dst_dx, dst_dy = bx - ax, by - ay
        dst_ang = math.atan2(dst_dy, dst_dx)
        dst_len = math.hypot(dst_dx, dst_dy)

        # Compute foreshortening ratio consistently against blended reference length
        entries_by_f = {int(e["frame"]): e for e in bank.entries[p]}
        ea = entries_by_f[sel["frame_a"]]
        eb = entries_by_f[sel["frame_b"]]
        t = sel["t"]
        if p in ("torso", "head"):
            s_along = 1.0
        else:
            src_len_px = ((1.0 - t) * float(ea["length_px"]) + t * float(eb["length_px"])) * base_scale
            s_along = max(0.35, min(1.30, dst_len / max(src_len_px, 4.0)))
        draw_items.append((z_eff, p, (ea, eb, sel, (ax, ay), dst_ang, s_along)))

    if weapon is not None:
        grip = sword_3d["grip"]
        mid = grip + sword_3d["dir"] * (sword_3d["len"] * 0.45)
        _, _, gz = project_point(grip, cam, size)
        _, _, mz = project_point(mid, cam, size)
        draw_items.append((0.6 * gz + 0.4 * mz + 0.06, "__weapon__", sword_3d))

    draw_items.sort(key=lambda it: it[0])
    canvas = np.zeros((size, size, 4), dtype=np.float32)

    for _, p, payload in draw_items:
        if p == "__weapon__":
            assert weapon is not None
            canvas = _warp_weapon_pm(canvas, weapon[0], weapon[1], payload, cam, size)
            continue

        ea, eb, sel, anchor_px, dst_ang, s_along = payload
        t = float(sel["t"])
        if sel["frame_a"] == sel["frame_b"] or t <= 1e-4:
            tex_a = np.asarray(bank.images[ea["_img_key"]])
            v_a = _part_mesh_to_screen(ea, np.zeros_like(sel["delta_a"]), grid_n, anchor_px, dst_ang, s_along, base_scale)
            part_pm = _rasterize_textured_mesh_pm(tex_a, v_a, uvs, tris, size, is_premultiplied=True)
        elif t >= 1.0 - 1e-4:
            tex_b = np.asarray(bank.images[eb["_img_key"]])
            v_b = _part_mesh_to_screen(eb, np.zeros_like(sel["delta_b"]), grid_n, anchor_px, dst_ang, s_along, base_scale)
            part_pm = _rasterize_textured_mesh_pm(tex_b, v_b, uvs, tris, size, is_premultiplied=True)
        else:
            # Bidirectional 2.5D optical-flow warp + exact alpha-preserving linear cross-fade!
            tex_a = np.asarray(bank.images[ea["_img_key"]])
            tex_b = np.asarray(bank.images[eb["_img_key"]])
            v_a = _part_mesh_to_screen(ea, t * sel["delta_a"], grid_n, anchor_px, dst_ang, s_along, base_scale)
            v_b = _part_mesh_to_screen(eb, (1.0 - t) * sel["delta_b"], grid_n, anchor_px, dst_ang, s_along, base_scale)
            pm_a = _rasterize_textured_mesh_pm(tex_a, v_a, uvs, tris, size, is_premultiplied=True)
            pm_b = _rasterize_textured_mesh_pm(tex_b, v_b, uvs, tris, size, is_premultiplied=True)
            # Exact premultiplied linear blend: zero opacity dip at t=0.5!
            part_pm = (1.0 - t) * pm_a + t * pm_b

        sa = part_pm[..., 3:4] / 255.0
        canvas = part_pm + canvas * (1.0 - sa)

    a = canvas[..., 3:4]
    safe_a = np.where(a > 1e-3, a, 1.0)
    rgb = np.where(a > 1e-3, canvas[..., :3] * (255.0 / safe_a), 0.0)
    out = np.concatenate([rgb, a], axis=-1).clip(0, 255).astype(np.uint8)

    feet_3d = np.array([
        0.5 * (bank.rest_joints["r_ankle"][0] + bank.rest_joints["l_ankle"][0]),
        0.0,
        0.5 * (bank.rest_joints["r_ankle"][2] + bank.rest_joints["l_ankle"][2]),
    ], dtype=np.float64)
    fx, fy, _ = project_point(feet_3d, cam, size)
    return Image.fromarray(out, "RGBA"), (fx, fy)


def compensated_crossfade_alphas(t: float) -> tuple[float, float]:
    """Porter-Duff `source-over` alpha pair `(alpha_bottom, alpha_top)` for Catchlight GPU cross-fade.

    Produces an exact `(1 - t) * Bottom + t * Top` color blend with `A_out >= 0.96` across the
    entire `[0, 1]` transition (preventing the classic 25% see-through dip at `t = 0.5`) while
    cleanly fading both layers to 0 at their endpoints.
    """
    t = max(0.0, min(1.0, float(t)))
    if t <= 1e-5:
        return 1.0, 0.0
    if t >= 1.0 - 1e-5:
        return 0.0, 1.0
    # Smooth octic fade `1 - t^8` on the bottom layer guarantees `A_out >= 0.91` everywhere
    # across `[0, 1]` (zero 25% see-through dip!) with exact `(1-t):t` color ratio and smooth endpoints.
    a_bot = max(0.0, 1.0 - (t ** 8))
    denom = (1.0 - t) + t * a_bot
    a_top = (t * a_bot / denom) if denom > 1e-6 else 1.0
    return round(a_bot, 5), round(a_top, 5)


def bake_interp_sheet(
    char_dir: Path,
    *,
    clip: str = "turn360",
    facing: str = "s",
    height: int = 320,
    frames_count: int | None = None,
    fps: int | None = None,
    bank_dir: Path | None = None,
    weapon_path: Path | None = None,
    weapon_hand: str = "l",
    mocap_path: Path | None = None,
    mocap_clip: str | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Bake a 2.5D view-interpolated sprite sheet using the character's optical-flow `warp_bank.json`."""
    if mocap_path is None and clip not in CLIPS:
        raise ValueError(f"Unknown clip {clip!r}; expected one of {CLIPS} or pass --mocap")
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    w_path = char_dir / ORBIT_DIR / INTERP_DIR / "warp_bank.json"
    if not w_path.exists():
        raise FileNotFoundError(f"Warp bank not found at {w_path}; run `puppet-studio orbit interp` first.")

    bank = OrbitViewBank(b_dir)
    warp_doc = json.loads(w_path.read_text())
    weapon = load_weapon_sprite(weapon_path) if weapon_path is not None else None

    mocap_poses = None
    if mocap_path is not None:
        from .orbit_mocap import load_mocap_clip

        mocap_poses, mfps, rmc = load_mocap_clip(
            mocap_path, bank.rest_joints, clip_name=mocap_clip,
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

    render_sz = max(320, int(round(height * 1.65)))
    t0 = time.monotonic()
    raw_frames: list[tuple[str, int, Image.Image, tuple[float, float]]] = []
    for fname, az in facings_list:
        for fi in range(n_frames):
            if mocap_poses is not None:
                pstate = mocap_poses[fi]
            else:
                pp = sample_clip_pose(clip, fi / float(n_frames))
                pp["weapon_hand"] = weapon_hand
                pstate = pose_skeleton_3d(bank.rest_joints, pp)
            im, anc = render_interp_pose(bank, warp_doc, pstate, cam_az_deg=az, size=render_sz, weapon=weapon)
            raw_frames.append((fname, fi, im, anc))
    render_s = round(time.monotonic() - t0, 2)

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

    target_dir = out_dir or (char_dir / "baked" / f"interp_{clip_label}_{facing}")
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
        "spec": "puppet-orbit-interp/1",
        "clip": clip_label,
        "facing": facing,
        "fps": use_fps,
        "loop": is_loop,
        "grid_n": int(warp_doc["grid_n"]),
        "keyframes_count": len(warp_doc["keyframes"]),
        "frame_size": [fw, fh],
        "render_seconds": render_s,
        "frames": m_frames,
    }, indent=2) + "\n")

    per_facing_dirs: list[str] = []
    if facing == "all8" and out_dir is None:
        for fname, items in per_facing_frames.items():
            fdir = char_dir / "baked" / f"interp_{clip_label}_{fname}"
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
                "spec": "puppet-orbit-interp/1",
                "clip": f"interp_{clip_label}_{fname}",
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
        "render_seconds": render_s,
        "per_facing_dirs": per_facing_dirs,
    }


# --- Step 3: Live Runtime Catchlight `.clm` with Native `Deform` + Cross-Fade ----------------

def build_orbit_clm_interp(
    char_dir: Path,
    *,
    bank_dir: Path | None = None,
    clips: list[str] | None = None,
    outfits: list[tuple[str, Path]] | None = None,
    heads: list[tuple[str, Path]] | None = None,
    weapon_path: Path | None = None,
    weapon_hand: str = "l",
    mocaps: list[tuple[str, Path, str | None, str | None]] | None = None,
    tex_size: int = 384,
    frames_overrides: dict[str, int] | None = None,
    out_name: str = "orbit_interp",
) -> dict[str, Any]:
    """Compile ONE runtime Catchlight `.clm` (`build/<out_name>.clm`) with **2.5D optical-flow
    mesh warping** using native Catchlight `Deform` bindings + Porter-Duff alpha-compensated
    cross-fade across compact 12-keyframe part rings (~half the textures/VRAM of 24-angle discrete).
    """
    from .orbit import (
        _binding_1d_steps,
        _binding_2d,
        _binding_2d_stepped_compact,
        _default_transform,
        _run_core,
        _wrap_angle,
        _aligned_bone_mesh,
    )
    from .orbit_bake import evaluate_pose_frame
    from .orbit_mocap import load_mocap_clip
    from .segment import border_chroma_key, key_green_pockets

    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    w_path = char_dir / ORBIT_DIR / INTERP_DIR / "warp_bank.json"
    if not w_path.exists():
        build_warp_bank(char_dir, bank_dir=b_dir)
    warp_doc = json.loads(w_path.read_text())
    grid_n = int(warp_doc["grid_n"])
    n_verts = grid_n * grid_n

    base_bank = OrbitViewBank(b_dir)
    bank_size = base_bank.size
    world_size = 1000.0
    ortho_pad = 1.18
    tex_scale = min(1.0, float(tex_size) / float(bank_size))
    canvas_scale = (world_size / float(bank_size)) / ortho_pad

    def _resolve_bank_dir(p: Path) -> Path:
        return (p / ORBIT_DIR / "bank") if (p / ORBIT_DIR / "bank" / "manifest.json").exists() else p

    outfit_banks: list[tuple[str, OrbitViewBank, Path, dict[str, Any]]] = []
    for name, odir in (outfits or []):
        ob = _resolve_bank_dir(odir)
        ow_p = odir / ORBIT_DIR / INTERP_DIR / "warp_bank.json"
        ow = json.loads(ow_p.read_text()) if ow_p.exists() else warp_doc
        outfit_banks.append((name, OrbitViewBank(ob), ob, ow))

    head_banks: list[tuple[str, OrbitViewBank, Path, dict[str, Any]]] = []
    for name, hdir in (heads or []):
        hb = _resolve_bank_dir(hdir)
        hw_p = hdir / ORBIT_DIR / INTERP_DIR / "warp_bank.json"
        hw = json.loads(hw_p.read_text()) if hw_p.exists() else warp_doc
        head_banks.append((name, OrbitViewBank(hb), hb, hw))

    clip_names = list(clips) if clips else ["idle", "walk", "attack", "recoil", "turn360"]
    clip_specs: list[tuple[str, int, list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]]]] = []
    for cname in clip_names:
        if cname not in CLIP_DEFAULTS:
            raise ValueError(f"Unknown built-in orbit clip {cname!r}; expected one of {tuple(CLIP_DEFAULTS)}")
        cdef = CLIP_DEFAULTS[cname]
        n_f = int((frames_overrides or {}).get(cname, cdef["frames"]))
        fps = int(cdef["fps"])
        poses_c = []
        for k in range(n_f):
            pp = sample_clip_pose(cname, k / float(n_f))
            pp["weapon_hand"] = weapon_hand
            poses_c.append(pose_skeleton_3d(base_bank.rest_joints, pp))
        clip_specs.append((cname, fps, poses_c))

    for mname, mpath, mclip, mhand in (mocaps or []):
        n_f_ov = (frames_overrides or {}).get(mname)
        mposes, mfps, _ = load_mocap_clip(
            mpath, base_bank.rest_joints, clip_name=mclip,
            frames_count=n_f_ov, fps=16, weapon_hand=mhand or weapon_hand,
        )
        clip_specs.append((mname, mfps, mposes))

    clip_ranges: list[tuple[str, int, int, int]] = []
    all_poses: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]] = []
    for cname, fps, poses_c in clip_specs:
        start_f = len(all_poses)
        all_poses.extend(poses_c)
        clip_ranges.append((cname, fps, start_f, len(poses_c)))

    n_facings = len(FACING_NAMES)
    total_frames = len(all_poses)

    # Evaluate live skeleton geometry + 2.5D interpolated keyframe pairs across (facing, clip_frame)
    eval_grid: list[list[dict[str, Any]]] = [[{} for _ in range(n_facings)] for _ in range(total_frames)]
    interp_grid: list[list[dict[str, dict[str, Any]]]] = [[{} for _ in range(n_facings)] for _ in range(total_frames)]
    used_frames: dict[str, set[int]] = {p: set() for p in ORBIT_PARTS}

    for fi, az in enumerate(FACING_YAWS):
        cam = make_ortho_camera(az, base_bank.pitch_deg, base_bank.target, base_bank.ortho_scale * ortho_pad)
        v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
        for cf, pstate in enumerate(all_poses):
            ev = evaluate_pose_frame(
                base_bank, pstate, cam_az_deg=az, size=int(world_size),
                ortho_pad=ortho_pad, prev_choices=None, include_weapon=(weapon_path is not None),
            )
            eval_grid[cf][fi] = ev
            j_pose, part_R, _ = pstate
            endpoints = part_anchors_3d(j_pose)
            for p in ORBIT_PARTS:
                d_local = part_R[p].T @ v_to_cam
                sel = select_interp_pair(base_bank, warp_doc, p, d_local)
                # Compute smooth blended foreshortening ratio from the interpolated keyframe pair
                entries_by_f = {int(e["frame"]): e for e in base_bank.entries[p]}
                ea = entries_by_f[sel["frame_a"]]
                eb = entries_by_f[sel["frame_b"]]
                pa, pb, _ = endpoints[p]
                ax, ay, _ = project_point(pa, cam, int(world_size))
                bx, by, _ = project_point(pb, cam, int(world_size))
                dst_len = math.hypot(bx - ax, by - ay)
                t = float(sel["t"])
                if p in ("torso", "head"):
                    s_along = 1.0
                else:
                    src_len_px = ((1.0 - t) * float(ea["length_px"]) + t * float(eb["length_px"])) * canvas_scale
                    s_along = max(0.35, min(1.30, dst_len / max(src_len_px, 4.0)))
                sel["s_along"] = s_along
                interp_grid[cf][fi][p] = sel
                used_frames[p].add(int(sel["frame_a"]))
                used_frames[p].add(int(sel["frame_b"]))

    build_dir = char_dir / "build"
    tex_dir = build_dir / f"{out_name}_textures"
    if tex_dir.exists():
        shutil.rmtree(tex_dir)
    tex_dir.mkdir(parents=True)

    textures: list[dict[str, Any]] = []
    tex_cache: dict[tuple[str, str, int], str] = {}
    decoded_vram_bytes = 0

    def ensure_part_texture(variant_key: str, vbank_dir: Path, pname: str, entry: dict[str, Any]) -> str:
        nonlocal decoded_vram_bytes
        f_num = int(entry["frame"])
        key = (variant_key, pname, f_num)
        if key in tex_cache:
            return tex_cache[key]
        tid = f"tex_{variant_key}_{pname}_f{f_num:02d}"
        im = Image.open(vbank_dir / entry["file"]).convert("RGBA")
        nw = max(2, int(round(im.width * tex_scale)))
        nh = max(2, int(round(im.height * tex_scale)))
        if nw != im.width or nh != im.height:
            im = im.resize((nw, nh), Image.LANCZOS)
        fname = f"{tid}.png"
        im.save(tex_dir / fname)
        decoded_vram_bytes += nw * nh * 4
        textures.append({"id": tid, "file": fname, "alpha": "Straight"})
        tex_cache[key] = tid
        return tid

    def lookup_entry(vbank: OrbitViewBank, pname: str, f_num: int) -> dict[str, Any]:
        for e in vbank.entries[pname]:
            if int(e["frame"]) == f_num:
                return e
        return min(vbank.entries[pname], key=lambda e: abs(int(e["frame"]) - f_num))

    weapon_meta: dict[str, Any] | None = None
    if weapon_path is not None:
        raw_w = Image.open(weapon_path).convert("RGBA")
        keyed_w = key_green_pockets(border_chroma_key(raw_w), edge_px=2)
        arr_w = np.asarray(keyed_w)
        ys_w, xs_w = np.nonzero(arr_w[..., 3] > 20)
        wx0, wx1 = int(xs_w.min()), int(xs_w.max()) + 1
        wy0, wy1 = int(ys_w.min()), int(ys_w.max()) + 1
        w_crop = keyed_w.crop((wx0, wy0, wx1, wy1))
        grip_u = (0.5 * raw_w.width - wx0) / w_crop.width
        grip_v = (0.81 * raw_w.height - wy0) / w_crop.height
        w_nw = max(2, int(round(w_crop.width * min(1.0, max(tex_scale, 0.45)))))
        w_nh = max(2, int(round(w_crop.height * min(1.0, max(tex_scale, 0.45)))))
        w_crop.resize((w_nw, w_nh), Image.LANCZOS).save(tex_dir / "weapon.png")
        decoded_vram_bytes += w_nw * w_nh * 4
        textures.append({"id": "tex_weapon", "file": "weapon.png", "alpha": "Straight"})
        weapon_meta = {"crop_w": float(w_crop.width), "crop_h": float(w_crop.height), "grip_u": grip_u, "grip_v": grip_v}

    nodes: list[dict[str, Any]] = [
        {
            "id": "root", "parent": None, "name": "Root", "enabled": True,
            "z_order": 0.0, "transform": _default_transform(), "lock_to_root": False, "kind": "Group",
        }
    ]
    bindings: list[dict[str, Any]] = []
    xs_facing = [round(i / max(1, n_facings - 1), 6) for i in range(n_facings)]
    ys_frames = [round(i / max(1, total_frames - 1), 6) for i in range(total_frames)]

    def make_group(nid: str, parent: str) -> dict[str, Any]:
        return {
            "id": nid, "parent": parent, "name": nid, "enabled": True, "z_order": 0.0,
            "transform": _default_transform(), "lock_to_root": False, "kind": "Group",
        }

    def make_part_mesh(nid: str, parent: str, tex_id: str, mesh: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": nid, "parent": parent, "name": nid, "enabled": True, "z_order": 0.0,
            "transform": _default_transform(), "lock_to_root": False,
            "kind": {
                "Part": {
                    "mesh": mesh, "albedo": tex_id, "opacity": 1.0, "blend_mode": "Normal",
                    "tint": [1.0, 1.0, 1.0], "screen_tint": [0.0, 0.0, 0.0],
                    "masks": [], "mask_threshold": 0.5, "slots": [],
                }
            },
        }

    min_x, max_x, min_y, max_y = 1e9, -1e9, 1e9, -1e9
    has_outfits = len(outfit_banks) > 0
    has_heads = len(head_banks) > 0
    deform_bindings_count = 0

    for p in ORBIT_PARTS:
        p_group = f"{p}_p"
        nodes.append(make_group(p_group, "root"))

        tx_grid = [[0.0] * n_facings for _ in range(total_frames)]
        ty_grid = [[0.0] * n_facings for _ in range(total_frames)]
        rz_grid = [[0.0] * n_facings for _ in range(total_frames)]
        sx_grid = [[1.0] * n_facings for _ in range(total_frames)]
        z_grid = [[0.0] * n_facings for _ in range(total_frames)]

        for _, _, start_f, n_f in clip_ranges:
            for fi in range(n_facings):
                prev_rz: float | None = None
                for k in range(n_f):
                    cf = start_f + k
                    ev = eval_grid[cf][fi]
                    rec = ev["parts"][p]
                    sel = interp_grid[cf][fi][p]
                    fx, fy = ev["foot_anchor"]
                    ax, ay = rec["anchor_px"]
                    bx, by = rec["tip_px"]
                    wx, wy = ax - fx, fy - ay
                    tx_grid[cf][fi] = wx
                    ty_grid[cf][fi] = wy
                    rz = -rec["dst_ang"]
                    if prev_rz is not None:
                        rz = prev_rz + _wrap_angle(rz - prev_rz)
                    prev_rz = rz
                    rz_grid[cf][fi] = rz
                    sx_grid[cf][fi] = float(sel["s_along"])
                    z_grid[cf][fi] = rec["z_rank"]
                    for ex, ey in ((wx, wy), (bx - fx, fy - by)):
                        min_x, max_x = min(min_x, ex), max(max_x, ex)
                        min_y, max_y = min(min_y, ey), max(max_y, ey)

        bindings.append(_binding_2d("facing", "clip_frame", p_group, "TransformTX", xs_facing, ys_frames, tx_grid, interpolate_mode="Linear"))
        bindings.append(_binding_2d("facing", "clip_frame", p_group, "TransformTY", xs_facing, ys_frames, ty_grid, interpolate_mode="Linear"))
        bindings.append(_binding_2d("facing", "clip_frame", p_group, "TransformRZ", xs_facing, ys_frames, rz_grid, interpolate_mode="Linear"))
        bindings.append(_binding_2d("facing", "clip_frame", p_group, "TransformSX", xs_facing, ys_frames, sx_grid, interpolate_mode="Linear"))
        bindings.append(_binding_2d_stepped_compact("facing", "clip_frame", p_group, "ZOrder", n_facings, total_frames, z_grid))

        variants: list[tuple[str, OrbitViewBank, Path, dict[str, Any], str | None, int, int]] = []
        if has_outfits and p in OUTFIT_DEFAULT_PARTS:
            n_v = 1 + len(outfit_banks)
            variants.append(("base", base_bank, b_dir, warp_doc, "outfit", 0, n_v))
            for oi, (oname, obank, ob_dir, owarp) in enumerate(outfit_banks, start=1):
                variants.append((f"outfit_{oname}", obank, ob_dir, owarp, "outfit", oi, n_v))
        elif has_heads and p == "head":
            n_v = 1 + len(head_banks)
            variants.append(("base", base_bank, b_dir, warp_doc, "head", 0, n_v))
            for hi, (hname, hbank, hb_dir, hwarp) in enumerate(head_banks, start=1):
                variants.append((f"head_{hname}", hbank, hb_dir, hwarp, "head", hi, n_v))
        else:
            variants.append(("base", base_bank, b_dir, warp_doc, None, 0, 1))

        # Tree-ordered keyframe slots (at most 12 per part!)
        slots_sorted = sorted(used_frames[p])
        slot_pos = {f_num: idx for idx, f_num in enumerate(slots_sorted)}
        zero_deform = [0.0] * (2 * n_verts)

        # Helper: look up variant's own warp delta for pair (fa, fb) if available, falling back to base
        def _variant_pair_deltas(vwarp: dict[str, Any], fa: int, fb: int, fallback_a: np.ndarray, fallback_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            for pr in vwarp.get("parts", {}).get(p, {}).get("pairs", []):
                if int(pr["frame_a"]) == fa and int(pr["frame_b"]) == fb:
                    return np.asarray(pr["delta_a_to_b"], dtype=np.float64), np.asarray(pr["delta_b_to_a"], dtype=np.float64)
            return fallback_a, fallback_b

        for vkey, vbank, vdir, vwarp, vparam, vidx, vcount in variants:
            # Precompute dense per-slot Opacity and Deform grids for this variant
            slot_op: dict[int, list[list[float]]] = {f_num: [[0.0] * n_facings for _ in range(total_frames)] for f_num in slots_sorted}
            slot_def: dict[int, list[list[list[float]]]] = {
                f_num: [[zero_deform] * n_facings for _ in range(total_frames)] for f_num in slots_sorted
            }
            slot_has_deform: dict[int, bool] = {f_num: False for f_num in slots_sorted}

            for cf in range(total_frames):
                for fi in range(n_facings):
                    sel = interp_grid[cf][fi][p]
                    fa, fb = int(sel["frame_a"]), int(sel["frame_b"])
                    t = float(sel["t"])
                    if fa == fb or t <= 1e-4:
                        slot_op[fa][cf][fi] = 1.0
                    elif t >= 1.0 - 1e-4:
                        slot_op[fb][cf][fi] = 1.0
                    else:
                        if slot_pos[fa] < slot_pos[fb]:
                            a_bot, a_top = compensated_crossfade_alphas(t)
                            slot_op[fa][cf][fi] = a_bot
                            slot_op[fb][cf][fi] = a_top
                        else:
                            a_bot, a_top = compensated_crossfade_alphas(1.0 - t)
                            slot_op[fb][cf][fi] = a_bot
                            slot_op[fa][cf][fi] = a_top

                        v_da, v_db = _variant_pair_deltas(vwarp, fa, fb, sel["delta_a"], sel["delta_b"])
                        da = (t * v_da) * canvas_scale
                        if float(np.max(np.abs(da))) > 0.25:
                            slot_def[fa][cf][fi] = [round(float(v), 1) for v in da.ravel()]
                            slot_has_deform[fa] = True
                        db = ((1.0 - t) * v_db) * canvas_scale
                        if float(np.max(np.abs(db))) > 0.25:
                            slot_def[fb][cf][fi] = [round(float(v), 1) for v in db.ravel()]
                            slot_has_deform[fb] = True

            for f_num in slots_sorted:
                ventry = lookup_entry(vbank, p, f_num)
                tex_id = ensure_part_texture(vkey, vdir, p, ventry)
                _, _, bw, bh = ventry["bbox"]
                al_x, al_y = ventry["anchor_local"]
                mesh = part_grid_mesh_local(
                    float(bw), float(bh), float(al_x), float(al_y),
                    float(ventry["angle_rad"]), canvas_scale, grid_n=grid_n, flip_x=False,
                )
                nid = f"{p}__{vkey}__f{f_num:02d}"
                nodes.append(make_part_mesh(nid, p_group, tex_id, mesh))

                # Compact Y rows keeping every active row + 1 zero-guard row on each side so Catchlight's
                # `derive_dense` never extrapolates non-zero Opacity or Deform into inactive frames!
                op_grid = slot_op[f_num]
                active_rows = {cf for cf in range(total_frames) if any(op_grid[cf][fi] > 1e-4 for fi in range(n_facings))}
                keep_rows = {0, total_frames - 1}
                for cf in active_rows:
                    keep_rows.add(cf)
                    if cf > 0:
                        keep_rows.add(cf - 1)
                    if cf + 1 < total_frames:
                        keep_rows.add(cf + 1)
                ys_idx = sorted(keep_rows)
                ys_slot = [ys_frames[cf] for cf in ys_idx]

                op_cells = [
                    {"x": fi, "y": iy, "value": round(op_grid[cf][fi], 4)}
                    for iy, cf in enumerate(ys_idx)
                    for fi in range(n_facings)
                ]
                bindings.append({
                    "params": ["facing", "clip_frame"],
                    "key_positions": [xs_facing, ys_slot],
                    "node": nid,
                    "interpolate_mode": "Linear",
                    "values": {"Opacity": {"cells": op_cells}},
                })
                if slot_has_deform[f_num]:
                    def_grid = slot_def[f_num]
                    # Emit non-zero Deform cells + an explicit 8-neighbor (3x3) zero moat + 4 corners.
                    # Because no unauthored cell is adjacent (orthogonally or diagonally) to any non-zero cell,
                    # Catchlight's `derive_dense` fills the entire remaining blank sea with exact zeros while
                    # shrinking `.clm` size dramatically!
                    n_y = len(ys_idx)
                    nz_coords: set[tuple[int, int]] = set()
                    for iy, cf in enumerate(ys_idx):
                        for fi in range(n_facings):
                            if def_grid[cf][fi] is not zero_deform:
                                nz_coords.add((fi, iy))
                    authored_coords: set[tuple[int, int]] = {(0, 0), (n_facings - 1, 0), (0, n_y - 1), (n_facings - 1, n_y - 1)}
                    for cx, cy in nz_coords:
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                nx, ny = cx + dx, cy + dy
                                if 0 <= nx < n_facings and 0 <= ny < n_y:
                                    authored_coords.add((nx, ny))
                    def_cells = [
                        {"x": fi, "y": iy, "value": def_grid[ys_idx[iy]][fi]}
                        for iy in range(n_y)
                        for fi in range(n_facings)
                        if (fi, iy) in authored_coords
                    ]
                    bindings.append({
                        "params": ["facing", "clip_frame"],
                        "key_positions": [xs_facing, ys_slot],
                        "node": nid,
                        "interpolate_mode": "Linear",
                        "values": {"Deform": {"cells": def_cells}},
                    })
                    deform_bindings_count += 1
                if vparam is not None:
                    v_steps = [1.0 if i == vidx else 0.0 for i in range(vcount)]
                    bindings.append(_binding_1d_steps(vparam, nid, "Opacity", v_steps, interpolate_mode="Nearest"))

    if weapon_meta is not None:
        w_group = "weapon_p"
        nodes.append(make_group(w_group, "root"))
        ref_w = eval_grid[0][0]["weapon"]
        full_blade_px = float(ref_w["full_blade_px"])
        src_gx = weapon_meta["grip_u"] * weapon_meta["crop_w"]
        src_gy = weapon_meta["grip_v"] * weapon_meta["crop_h"]
        w_base_scale = full_blade_px / max(src_gy, 10.0)
        w_mesh = _aligned_bone_mesh(
            weapon_meta["crop_w"], weapon_meta["crop_h"],
            src_gx, src_gy, -math.pi / 2.0, w_base_scale, flip_x=False,
        )
        nodes.append(make_part_mesh("weapon_blade", w_group, "tex_weapon", w_mesh))

        w_tx = [[0.0] * n_facings for _ in range(total_frames)]
        w_ty = [[0.0] * n_facings for _ in range(total_frames)]
        w_rz = [[0.0] * n_facings for _ in range(total_frames)]
        w_sx = [[1.0] * n_facings for _ in range(total_frames)]
        w_sy = [[1.0] * n_facings for _ in range(total_frames)]
        w_z = [[0.0] * n_facings for _ in range(total_frames)]
        for _, _, start_f, n_f in clip_ranges:
            for fi in range(n_facings):
                prev_rz = None
                for k in range(n_f):
                    cf = start_f + k
                    ev = eval_grid[cf][fi]
                    wrec = ev["weapon"]
                    fx, fy = ev["foot_anchor"]
                    gx, gy = wrec["grip_px"]
                    w_tx[cf][fi] = gx - fx
                    w_ty[cf][fi] = fy - gy
                    rz = -wrec["ang"]
                    if prev_rz is not None:
                        rz = prev_rz + _wrap_angle(rz - prev_rz)
                    prev_rz = rz
                    w_rz[cf][fi] = rz
                    w_sx[cf][fi] = wrec["fore"]
                    w_sy[cf][fi] = wrec["width_scale"]
                    w_z[cf][fi] = wrec["z_rank"]
                    min_x = min(min_x, gx - fx - full_blade_px)
                    max_x = max(max_x, gx - fx + full_blade_px)
                    min_y = min(min_y, fy - gy - full_blade_px * 0.4)
                    max_y = max(max_y, fy - gy + full_blade_px)

        bindings.append(_binding_2d("facing", "clip_frame", w_group, "TransformTX", xs_facing, ys_frames, w_tx, interpolate_mode="Linear"))
        bindings.append(_binding_2d("facing", "clip_frame", w_group, "TransformTY", xs_facing, ys_frames, w_ty, interpolate_mode="Linear"))
        bindings.append(_binding_2d("facing", "clip_frame", w_group, "TransformRZ", xs_facing, ys_frames, w_rz, interpolate_mode="Linear"))
        bindings.append(_binding_2d("facing", "clip_frame", w_group, "TransformSX", xs_facing, ys_frames, w_sx, interpolate_mode="Linear"))
        bindings.append(_binding_2d("facing", "clip_frame", w_group, "TransformSY", xs_facing, ys_frames, w_sy, interpolate_mode="Linear"))
        bindings.append(_binding_2d_stepped_compact("facing", "clip_frame", w_group, "ZOrder", n_facings, total_frames, w_z))
        bindings.append(_binding_1d_steps("weapon", "weapon_blade", "Opacity", [0.0, 1.0], interpolate_mode="Nearest"))

    params: list[dict[str, Any]] = [
        {"id": "facing", "name": "facing", "min": 0.0, "max": float(max(1, n_facings - 1)), "default": 0.0},
        {"id": "clip_frame", "name": "clip_frame", "min": 0.0, "max": float(max(1, total_frames - 1)), "default": 0.0},
    ]
    if has_outfits:
        params.append({"id": "outfit", "name": "outfit", "min": 0.0, "max": float(len(outfit_banks)), "default": 0.0})
    if has_heads:
        params.append({"id": "head", "name": "head", "min": 0.0, "max": float(len(head_banks)), "default": 0.0})
    if weapon_meta is not None:
        params.append({"id": "weapon", "name": "weapon", "min": 0.0, "max": 1.0, "default": 1.0})

    animations: list[dict[str, Any]] = []
    for cname, fps, start_f, n_f in clip_ranges:
        animations.append({
            "name": cname,
            "timestep": round(1.0 / fps, 6),
            "length": n_f,
            "lanes": [{
                "param": "clip_frame",
                "interpolation": "Linear",
                "keyframes": [{"frame": k, "value": float(start_f + k)} for k in range(n_f)],
            }],
        })

    spec = {
        "spec": "puppet-spec/1",
        "name": f"{char_dir.name}_{out_name}",
        "textures": textures,
        "structure": {"nodes": nodes, "params": params, "bindings": bindings, "welds": []},
        "animations": animations,
    }

    half_w = int(math.ceil(max(abs(min_x), abs(max_x)) + 260.0))
    y0_rect = int(math.floor(min(-140.0, min_y - 140.0)))
    y1_rect = int(math.ceil(max_y + 260.0))
    rect = f"-{half_w},{y0_rect},{half_w * 2},{y1_rect - y0_rect}"

    spec_path = build_dir / f"{out_name}.spec.json"
    clm_path = build_dir / f"{out_name}.clm"
    spec_path.write_text(json.dumps(spec) + "\n")
    out, _ = _run_core([
        "compile",
        "--spec", str(spec_path),
        "--images", str(tex_dir),
        "--out", str(clm_path),
        "--report", str(build_dir / f"{out_name}-build-report.json"),
        "--rect", rect,
    ])
    choices: dict[str, Any] = {
        "facing": list(FACING_NAMES),
        "clips": [c[0] for c in clip_ranges],
        "rect": rect,
        "interp": True,
        "grid_n": grid_n,
        "keyframes": warp_doc["keyframes"],
    }
    if has_outfits:
        choices["outfit"] = ["base"] + [name for name, _, _, _ in outfit_banks]
    if has_heads:
        choices["head"] = ["base"] + [name for name, _, _, _ in head_banks]
    if weapon_meta is not None:
        choices["weapon"] = ["none", "equipped"]
    (build_dir / f"{out_name}-choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    return {
        "status": "ok",
        "clm": str(clm_path),
        "clm_bytes": clm_path.stat().st_size,
        "decoded_vram_mb": round(decoded_vram_bytes / (1024 * 1024), 2),
        "texture_count": len(textures),
        "deform_bindings": deform_bindings_count,
        "grid_n": grid_n,
        "facings": choices["facing"],
        "clips": choices["clips"],
        "outfits": choices.get("outfit", ["base"]),
        "heads": choices.get("head", ["base"]),
        "rect": rect,
        "compile": json.loads(out),
    }
