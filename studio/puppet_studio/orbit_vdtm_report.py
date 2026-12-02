"""Quality report for Bone-Local VDTM characters (`python -m puppet_studio.orbit_vdtm_report CHAR_DIR...`).

Scores how a character fails as well as how closely it matches its paintings, on the CPU
reference path (`OrbitVDTMProxy`):

- `fit`        proxy silhouette against each painting in that painting's own view, and how far
               the paintings agree with each other at all
- `coverage`   rest surface that no painting validly sees
- `own_view`   error against each painting at its own camera, by body region and worst block,
               and separately where the baked fallback colour dominates
- `rotation`   colour change of fixed surface points per camera step (pops at view switches)
- `clips`      the same under animation, plus fragments that have no valid painting to sample
- `stretch`    mesh edges pulled past their rest length during clips and surface turned inside
               out (which draws as holes), overall and in the loose geometry where capes, robes
               and tabards sit

Continuity is measured at fixed points on the surface, so camera and limb motion contribute
nothing and only the view-dependent texture change is left.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

from .orbit import ORBIT_DIR
from .orbit_guide import make_ortho_camera
from .orbit_vdtm_rig import HumanoidRig
from .orbit_vdtm import (
    _rasterize_silhouette_mask,
    VDTM_DIR,
    OrbitVDTMProxy,
    project_verts_ortho,
    rasterize_gbuffer,
)

REGION_NAMES = tuple(HumanoidRig.regions)

# A surface point whose colour jumps by more than this many 8-bit levels in one step reads as a pop.
HARD_SWITCH_LEVELS = 32.0
OCCLUSION_BIAS_M = 0.045
# An edge longer than this multiple of its rest length smears the paint across it.
STRETCH_LIMIT = 1.5
# A fragment counts as fallback when more than this share of its colour is the baked fallback.
FALLBACK_DOMINATES = 0.5
# Geometry further than this many capsule radii from every bone is "loose": cloth, armour bulk, wings.
LOOSE_CAPSULE_RADII = 1.5
BEHIND_TORSO_M = 0.12


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


def _wpercentile(vals: np.ndarray, w: np.ndarray, q: float) -> float:
    if len(vals) == 0 or float(w.sum()) <= 0.0:
        return 0.0
    order = np.argsort(vals)
    cw = np.cumsum(w[order])
    return float(vals[order][min(len(vals) - 1, int(np.searchsorted(cw, q * cw[-1])))])


def _region_names(proxy: Any) -> tuple[str, ...]:
    return tuple(proxy.rig.regions)


def _tri_regions(proxy: OrbitVDTMProxy) -> np.ndarray:
    base_bones = tuple(proxy.rig.bones)
    bones = tuple(getattr(proxy, "bone_names", base_bones))
    parents = tuple(getattr(proxy, "bone_parents", proxy.rig.parents))
    bone_region = np.full(len(bones), -1, dtype=np.int32)
    for ri, members in enumerate(proxy.rig.regions.values()):
        for b in members:
            if b in base_bones:
                bone_region[base_bones.index(b)] = ri
    # Map any appended cloth/hair bones to their parent bone's region
    for bi in range(len(bones)):
        cur = bi
        steps = 0
        while bone_region[cur] < 0 and steps < len(bones):
            par = parents[cur] if cur < len(parents) else -1
            if par < 0 or par >= len(bones):
                break
            cur = par
            steps += 1
        bone_region[bi] = bone_region[cur] if bone_region[cur] >= 0 else 0
    dom_bone = proxy.bone_ids[proxy.F, 0]
    dom_w = proxy.bone_w[proxy.F, 0]
    pick = np.argmax(dom_w, axis=1)
    return bone_region[dom_bone[np.arange(len(proxy.F)), pick]]


def _valid_views(proxy: OrbitVDTMProxy, P: np.ndarray) -> np.ndarray:
    """`(points, views)` bool: the view has paint at the point's rest projection and sees it unoccluded."""
    loc_r = np.einsum("ci,ci->c", proxy.view_locs, proxy.view_rights)
    loc_u = np.einsum("ci,ci->c", proxy.view_locs, proxy.view_ups)
    tgt_d = np.einsum("ci,ci->c", proxy.view_tgts, proxy.view_dirs)
    u = ((P @ proxy.view_rights.T) - loc_r) / proxy.view_orthos + 0.5
    v = 0.5 - ((P @ proxy.view_ups.T) - loc_u) / proxy.view_orthos
    z = (P @ proxy.view_dirs.T) - tgt_d
    cg = np.broadcast_to(np.arange(len(proxy.view_frames))[None, :], u.shape)
    dres, tres = proxy.depth_res, proxy.tex_res
    du = np.clip(np.round(u * (dres - 1)).astype(np.int32), 0, dres - 1)
    dv = np.clip(np.round(v * (dres - 1)).astype(np.int32), 0, dres - 1)
    unoccluded = z >= (proxy.view_z_stack[cg, dv, du] - OCCLUSION_BIAS_M)
    tu = np.clip(np.round(u * (tres - 1)).astype(np.int32), 0, tres - 1)
    tv = np.clip(np.round(v * (tres - 1)).astype(np.int32), 0, tres - 1)
    return unoccluded & (proxy.view_alpha_stack[cg, tv, tu] > 0.25)


def _shade_tris(proxy: OrbitVDTMProxy, tris: np.ndarray, R_vert: np.ndarray, v_to_cam: np.ndarray, sharpness: float) -> np.ndarray:
    """Shade triangle centroids through the renderer's own fragment routine."""
    n = len(tris)
    bary = np.full((1, n, 3), 1.0 / 3.0, dtype=np.float32)
    return proxy._shade_vdtm_pixels(
        np.zeros(n, dtype=np.int64), np.arange(n), tris, bary, proxy.F, R_vert, v_to_cam, sharpness,
    )


def _fallback_weight(proxy: Any, shade: Any) -> np.ndarray | None:
    """Share of each shaded colour that comes from the baked per-vertex fallback, or None when
    the proxy has none. Read off the renderer by shading with the fallback set to black and to
    white, so no blending rule is repeated here."""
    baked = getattr(proxy, "fallback_rgb", None)
    if baked is None:
        return None
    try:
        proxy.fallback_rgb = np.zeros_like(baked)
        lo = np.asarray(shade(), dtype=np.float64)
        proxy.fallback_rgb = np.full_like(baked, 255.0)
        hi = np.asarray(shade(), dtype=np.float64)
    finally:
        proxy.fallback_rgb = baked
    return np.clip((hi - lo).mean(axis=1) / 255.0, 0.0, 1.0)


def _visible_tris(V_live: np.ndarray, F: np.ndarray, cam: dict[str, Any], size: int) -> tuple[np.ndarray, np.ndarray]:
    """`(visible_mask, screen_area_weight)` per triangle for an orthographic camera."""
    zbuf, _, _ = rasterize_gbuffer(V_live, F, cam, size, cull_backface=True)
    tv = V_live[F]
    fn = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    area2 = np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    cosv = (fn / area2[:, None]) @ np.asarray(cam["v_to_cam"], dtype=np.float64)
    px, py, depth = project_verts_ortho(tv.mean(axis=1), cam, size)
    ix = np.clip(np.floor(px).astype(np.int32), 0, size - 1)
    iy = np.clip(np.floor(py).astype(np.int32), 0, size - 1)
    inside = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    vis = inside & (cosv > 0.05) & (depth >= zbuf[iy, ix] - 0.03)
    return vis, 0.5 * area2 * np.clip(cosv, 0.0, None)


class _Continuity:
    """Accumulates colour change of fixed surface points between consecutive samples."""

    def __init__(self, tri_region: np.ndarray, names: tuple[str, ...] = REGION_NAMES):
        self.tri_region = tri_region
        self.names = names
        self.prev: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.labels: list[float] = []
        self.step_mean: list[float] = []
        self.step_hard: list[float] = []
        self.deltas: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        self.regions: list[np.ndarray] = []

    def add(self, label: float, rgb: np.ndarray, vis: np.ndarray, w: np.ndarray) -> None:
        if self.prev is not None:
            p_rgb, p_vis, p_w = self.prev
            both = vis & p_vis
            if np.any(both):
                d = np.abs(rgb[both] - p_rgb[both]).mean(axis=1)
                ww = 0.5 * (w[both] + p_w[both])
                tot = max(float(ww.sum()), 1e-12)
                self.labels.append(label)
                self.step_mean.append(float((d * ww).sum() / tot))
                self.step_hard.append(float(ww[d > HARD_SWITCH_LEVELS].sum() / tot))
                self.deltas.append(d.astype(np.float32))
                self.weights.append(ww.astype(np.float32))
                self.regions.append(self.tri_region[both])
        self.prev = (rgb, vis, w)

    def summary(self) -> dict[str, Any]:
        if not self.step_mean:
            return {}
        means = np.asarray(self.step_mean)
        hard = np.asarray(self.step_hard)
        d = np.concatenate(self.deltas)
        w = np.concatenate(self.weights)
        reg = np.concatenate(self.regions)
        i_worst, i_hard = int(np.argmax(means)), int(np.argmax(hard))
        by_region: dict[str, Any] = {}
        for ri, rname in enumerate(self.names):
            m = reg == ri
            if np.any(m):
                by_region[rname] = {
                    "mean": _r((d[m] * w[m]).sum() / max(float(w[m].sum()), 1e-12), 3),
                    "p99": _r(_wpercentile(d[m], w[m], 0.99), 2),
                    "hard_switch_area": _r(w[m][d[m] > HARD_SWITCH_LEVELS].sum() / max(float(w[m].sum()), 1e-12)),
                }
        return {
            "steps": len(means),
            "mean": _r(means.mean(), 3),
            "p99": _r(_wpercentile(d, w, 0.99), 2),
            "pop_ratio": _r(means.max() / max(float(np.median(means)), 1e-6), 2),
            "worst_step": {"at": _r(self.labels[i_worst], 3), "mean": _r(means[i_worst], 3)},
            "hard_switch_area": {"mean": _r(hard.mean()), "max": _r(hard[i_hard]), "at": _r(self.labels[i_hard], 3)},
            "by_region": by_region,
            "worst_region": max(by_region, key=lambda k: by_region[k]["p99"]) if by_region else None,
        }


def _view_consistency(proxy: OrbitVDTMProxy, grid: int = 128) -> dict[str, Any]:
    """Share of each painting that could belong to one solid shape seen from all of them.

    Carves the space every view paints as figure, then looks back from each view. Paint outside
    that carved shape is contradicted by another view, so no proxy can show it without drawing
    past a silhouette somewhere else. It bounds the fit from above before any mesh exists."""
    res = proxy.tex_res
    half = 0.5 * float(np.max(proxy.view_orthos))
    g = (np.arange(grid) + 0.5) / grid * 2.0 - 1.0
    X, Y, Z = np.meshgrid(g * half + proxy.target[0], g * half + proxy.target[1], g * half + proxy.target[2], indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    masks = proxy.view_alpha_stack > 0.5
    inside = np.ones(len(P), dtype=bool)
    pix: list[tuple[np.ndarray, np.ndarray]] = []
    for c in range(len(proxy.view_frames)):
        rel = P - proxy.view_locs[c]
        px = ((rel @ proxy.view_rights[c]) / proxy.view_orthos[c] + 0.5) * res
        py = (0.5 - (rel @ proxy.view_ups[c]) / proxy.view_orthos[c]) * res
        ix = np.clip(px.astype(np.int32), 0, res - 1)
        iy = np.clip(py.astype(np.int32), 0, res - 1)
        inside &= (px >= 0) & (px < res) & (py >= 0) & (py < res) & masks[c, iy, ix]
        pix.append((ix, iy))
    kept: list[float] = []
    for c, (ix, iy) in enumerate(pix):
        seen = np.zeros((res, res), dtype=bool)
        seen[iy[inside], ix[inside]] = True
        # One pixel of growth covers the gaps between voxel centres.
        grown = seen.copy()
        grown[1:] |= seen[:-1]
        grown[:-1] |= seen[1:]
        grown[:, 1:] |= seen[:, :-1]
        grown[:, :-1] |= seen[:, 1:]
        kept.append(float((grown & masks[c]).sum()) / max(1, int(masks[c].sum())))
    worst = int(np.argmin(kept))
    return {"mean": _r(np.mean(kept)), "min": _r(kept[worst]), "frame": int(proxy.view_frames[worst])}


def _perforation(proxy: OrbitVDTMProxy) -> dict[str, Any]:
    """Small see-through holes in the rest mesh where its painting is solid.

    A remesh voxel about the size of the gap between two near parts (a sleeve against a cloak)
    bridges them with a perforated web. It shows the background through the figure in every
    pose, which looks like torn skinning but is in the mesh before anything moves."""
    from scipy import ndimage

    res = proxy.tex_res
    counts: list[int] = []
    areas: list[float] = []
    for c, cam in enumerate(proxy.view_cams):
        sil = _rasterize_silhouette_mask(proxy.V_rest, proxy.F, cam, res)
        labels, n = ndimage.label(~sil)
        sizes = np.bincount(labels.ravel(), minlength=n + 1)
        open_air = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])).tolist())
        painted = proxy.view_alpha_stack[c] > 0.5
        limit = 0.004 * float(sil.sum())
        holes = 0
        area = 0
        for k in range(1, n + 1):
            if k in open_air or sizes[k] >= limit:
                continue
            inside = int((painted & (labels == k)).sum())
            if 2 * inside >= sizes[k]:
                holes += 1
                area += int(sizes[k])
        counts.append(holes)
        areas.append(area / max(1.0, float(sil.sum())))
    worst = int(np.argmax(counts))
    return {
        "holes_mean": _r(np.mean(counts), 2),
        "holes_max": int(counts[worst]),
        "area_max": _r(np.max(areas)),
        "frame": int(proxy.view_frames[worst]),
    }


def _fit(proxy: OrbitVDTMProxy) -> dict[str, Any]:
    cut, bare = [], []
    for c in range(len(proxy.view_frames)):
        on_proxy = proxy.view_zbuf[c] > -1e8
        on_paint = proxy.view_alpha_stack[c] > 0.25
        cut.append(float((on_paint & ~on_proxy).sum()) / max(1, int(on_paint.sum())))
        bare.append(float((on_proxy & ~on_paint).sum()) / max(1, int(on_proxy.sum())))
    i_cut = int(np.argmax(cut))
    return {
        "align_iou": proxy.align_info.get("mean_iou"),
        "views_agree": _view_consistency(proxy),
        "perforation": _perforation(proxy),
        "paint_cut_off": {"mean": _r(np.mean(cut)), "max": _r(cut[i_cut]), "frame": int(proxy.view_frames[i_cut])},
        "proxy_without_paint": {"mean": _r(np.mean(bare)), "max": _r(np.max(bare))},
    }


def _coverage(proxy: OrbitVDTMProxy, tri_region: np.ndarray) -> dict[str, Any]:
    tv = proxy.V_rest[proxy.F]
    fn = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    area2 = np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    facing = (fn / area2[:, None]) @ proxy.view_dirs.T
    unseen = ~np.any(_valid_views(proxy, tv.mean(axis=1)) & (facing > 0.1), axis=1)
    by_region = {
        rname: _r(area2[unseen & (tri_region == ri)].sum() / max(float(area2[tri_region == ri].sum()), 1e-12))
        for ri, rname in enumerate(_region_names(proxy))
        if np.any(tri_region == ri)
    }
    return {
        "unseen_area": _r(area2[unseen].sum() / area2.sum()),
        "by_region": by_region,
        "worst_region": max(by_region, key=by_region.get) if by_region else None,
    }


def _own_view(proxy: OrbitVDTMProxy, tri_region: np.ndarray, sharpness: float, block: int = 16) -> dict[str, Any]:
    res = proxy.tex_res
    R_id = np.broadcast_to(np.eye(3), (len(proxy.V_rest), 3, 3))
    view_mae: list[float] = []
    names = _region_names(proxy)
    reg_sum = np.zeros(len(names))
    reg_cnt = np.zeros(len(names))
    worst_block: dict[str, Any] = {"mae": 0.0}
    fb_n = fb_err = fb_weight = rest_n = rest_err = 0.0
    has_fallback = False
    for c, cam in enumerate(proxy.view_cams):
        _, tri, bary = rasterize_gbuffer(proxy.V_rest, proxy.F, cam, res, cull_backface=True)
        ys, xs = np.nonzero(tri >= 0)
        if len(ys) == 0:
            continue
        v_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)

        def shade() -> np.ndarray:
            return proxy._shade_vdtm_pixels(ys, xs, tri[ys, xs], bary, proxy.F, R_id, v_cam, sharpness)

        rgb = shade()
        src = proxy.view_rgba[c]
        err = np.full((res, res), np.nan)
        err[ys, xs] = np.abs(rgb - src[ys, xs, :3]).mean(axis=1)
        err[src[..., 3] <= 200.0] = np.nan
        ok = ~np.isnan(err)
        if not np.any(ok):
            continue
        fw = _fallback_weight(proxy, shade)
        if fw is not None:
            has_fallback = True
            fw_img = np.zeros((res, res))
            fw_img[ys, xs] = fw
            dominated = ok & (fw_img > FALLBACK_DOMINATES)
            fb_n += float(dominated.sum())
            fb_err += float(err[dominated].sum())
            fb_weight += float(fw_img[ok].sum())
            rest_n += float((ok & ~dominated).sum())
            rest_err += float(err[ok & ~dominated].sum())
        view_mae.append(float(err[ok].mean()))
        regs = tri_region[tri[ok]]
        np.add.at(reg_sum, regs, err[ok])
        np.add.at(reg_cnt, regs, 1.0)
        nb = res // block
        e_b = err[: nb * block, : nb * block].reshape(nb, block, nb, block).transpose(0, 2, 1, 3).reshape(nb, nb, -1)
        filled = (~np.isnan(e_b)).sum(axis=2)
        b_mae = np.where(filled >= (block * block) // 2, np.nansum(e_b, axis=2) / np.maximum(filled, 1), 0.0)
        by, bx = np.unravel_index(int(np.argmax(b_mae)), b_mae.shape)
        if float(b_mae[by, bx]) > worst_block["mae"]:
            t_b = tri[by * block : (by + 1) * block, bx * block : (bx + 1) * block]
            worst_block = {
                "mae": _r(b_mae[by, bx], 2),
                "frame": int(proxy.view_frames[c]),
                "region": names[int(np.bincount(tri_region[t_b[t_b >= 0]]).argmax())],
                "at_uv": [_r((bx + 0.5) * block / res, 3), _r((by + 0.5) * block / res, 3)],
            }
    by_region = {names[i]: _r(reg_sum[i] / reg_cnt[i], 2) for i in range(len(names)) if reg_cnt[i] > 0}
    return {
        "mae": _r(np.mean(view_mae), 2) if view_mae else None,
        "worst_view_mae": _r(np.max(view_mae), 2) if view_mae else None,
        "by_region": by_region,
        "worst_region": max(by_region, key=by_region.get) if by_region else None,
        "worst_block": worst_block,
        "fallback": {
            "area": _r(fb_n / max(fb_n + rest_n, 1.0)),
            "mean_weight": _r(fb_weight / max(fb_n + rest_n, 1.0)),
            "mae": _r(fb_err / fb_n, 2) if fb_n > 0 else None,
            "mae_elsewhere": _r(rest_err / rest_n, 2) if rest_n > 0 else None,
        } if has_fallback else None,
    }


def _rotation(proxy: OrbitVDTMProxy, tri_region: np.ndarray, pitch: float, step_deg: float, sharpness: float, size: int) -> dict[str, Any]:
    R_id = np.broadcast_to(np.eye(3), (len(proxy.V_rest), 3, 3))
    acc = _Continuity(tri_region, _region_names(proxy))
    n = int(round(360.0 / step_deg))
    for k in range(n + 1):
        az = -k * step_deg
        cam = make_ortho_camera(az, pitch, proxy.target, proxy.ortho_scale * 1.18)
        vis, w = _visible_tris(proxy.V_rest, proxy.F, cam, size)
        rgb = np.zeros((len(proxy.F), 3), dtype=np.float32)
        idx = np.nonzero(vis)[0]
        rgb[idx] = _shade_tris(proxy, idx, R_id, np.asarray(cam["v_to_cam"], dtype=np.float64), sharpness)
        acc.add(az, rgb, vis, w)
    return {"pitch_deg": pitch, "step_deg": step_deg, **acc.summary()}


def _clip(proxy: OrbitVDTMProxy, tri_region: np.ndarray, clip: str, pitch: float, az: float, substeps: int, sharpness: float, size: int) -> dict[str, Any]:
    cam = make_ortho_camera(az, pitch, proxy.target, proxy.ortho_scale * 1.18)
    v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
    acc = _Continuity(tri_region, _region_names(proxy))
    n = int(proxy.rig.clips[clip]["frames"]) * substeps
    cen_rest = proxy.V_rest[proxy.F].mean(axis=1)
    fallback: list[float] = []
    zero_align: list[float] = []
    baked: list[float] = []
    for k in range(n):
        phase = k / float(n)
        V_live, R_vert = proxy.skin_pose(proxy.rig.sample_pose(proxy.rest_joints, clip, phase))
        vis, w = _visible_tris(V_live, proxy.F, cam, size)
        idx = np.nonzero(vis)[0]
        rgb = np.zeros((len(proxy.F), 3), dtype=np.float32)
        rgb[idx] = _shade_tris(proxy, idx, R_vert, v_to_cam, sharpness)
        acc.add(phase, rgb, vis, w)
        fw = _fallback_weight(proxy, lambda: _shade_tris(proxy, idx, R_vert, v_to_cam, sharpness))
        if fw is not None:
            baked.append(float((w[idx] * fw).sum() / max(float(w[idx].sum()), 1e-12)))

        d_local = np.einsum("nji,j->ni", R_vert, v_to_cam)[proxy.F[idx]].mean(axis=1)
        d_local /= np.maximum(np.linalg.norm(d_local, axis=1, keepdims=True), 1e-8)
        aligned = (d_local @ proxy.view_dirs.T) > 0.0
        tot = max(float(w[idx].sum()), 1e-12)
        fallback.append(float(w[idx][~np.any(_valid_views(proxy, cen_rest[idx]) & aligned, axis=1)].sum() / tot))
        zero_align.append(float(w[idx][~np.any(aligned, axis=1)].sum() / tot))
    return {
        "clip": clip,
        "pitch_deg": pitch,
        "az_deg": az,
        "substeps_per_frame": substeps,
        "no_valid_view": {"mean": _r(np.mean(fallback)), "max": _r(np.max(fallback))},
        "no_aligned_view": {"mean": _r(np.mean(zero_align)), "max": _r(np.max(zero_align))},
        "baked_fallback": {"mean": _r(np.mean(baked)), "max": _r(np.max(baked))} if baked else None,
        **acc.summary(),
    }


def _zones(proxy: OrbitVDTMProxy) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """`(edges, rest_lengths, edge_zone_masks, triangle_zone_masks)`. Zones are positional
    heuristics, not a cloth mask: `below_pelvis` is where a skirt or robe hangs and
    `behind_torso` where a cape does. Both are empty on a rig with no upright torso. A proxy
    with declared cloth also gets `cloth` and one zone per piece from its own masks."""
    F, V = proxy.F, proxy.V_rest
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    L0 = np.maximum(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1), 1e-9)
    off_bone = np.full(len(V), np.inf)
    for a, b, rad in proxy.rig.segments(proxy.rest_joints, V).values():
        ab = b - a
        t = np.clip(((V - a) @ ab) / max(float(ab @ ab), 1e-8), 0.0, 1.0)
        off_bone = np.minimum(off_bone, np.linalg.norm(V - (a + t[:, None] * ab), axis=1) / max(rad, 0.04))
    loose = off_bone > LOOSE_CAPSULE_RADII
    verts = {"all": np.ones(len(V), dtype=bool), "loose": loose}
    if "r_hip" in proxy.rest_joints:
        pelvis_y = 0.5 * float(proxy.rest_joints["r_hip"][1] + proxy.rest_joints["l_hip"][1])
        verts["below_pelvis"] = loose & (V[:, 1] < pelvis_y)
        verts["behind_torso"] = loose & (V[:, 2] < float(proxy.rest_joints["neck"][2]) - BEHIND_TORSO_M)
    else:
        verts["below_pelvis"] = verts["behind_torso"] = np.zeros(len(V), dtype=bool)
    pieces = {k: np.asarray(m) > 0.5 for k, m in (getattr(proxy, "cloth_masks", None) or {}).items()}
    pieces = {k: m for k, m in pieces.items() if m.any()}
    if pieces:
        verts["cloth"] = np.any(list(pieces.values()), axis=0)
        verts.update(pieces)
    return (
        E,
        L0,
        {k: m[E[:, 0]] & m[E[:, 1]] for k, m in verts.items()},
        {k: m[F].all(axis=1) for k, m in verts.items()},
    )


def _stretch(proxy: OrbitVDTMProxy, clip: str, substeps: int = 2) -> dict[str, Any]:
    E, L0, zones, tri_zones = _zones(proxy)
    F = proxy.F
    rest_tv = proxy.V_rest[F]
    rest_fn = np.cross(rest_tv[:, 1] - rest_tv[:, 0], rest_tv[:, 2] - rest_tv[:, 0])
    tri_area = 0.5 * np.linalg.norm(rest_fn, axis=1)
    n = int(proxy.rig.clips[clip]["frames"]) * substeps
    ratios = np.empty((n, len(E)), dtype=np.float32)
    flipped = np.empty((n, len(F)), dtype=bool)
    for k in range(n):
        V_live, R_vert = proxy.skin_pose(proxy.rig.sample_pose(proxy.rest_joints, clip, k / float(n)))
        ratios[k] = np.linalg.norm(V_live[E[:, 0]] - V_live[E[:, 1]], axis=1) / L0
        tv = V_live[F]
        live_fn = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        # A triangle is inside out when its skinned normal opposes its rest normal carried by its own bones.
        carried = np.einsum("nij,nj->ni", R_vert[F].mean(axis=1), rest_fn)
        flipped[k] = np.einsum("ni,ni->n", live_fn, carried) < 0.0
    total = float(L0.sum())
    out: dict[str, Any] = {}
    for zname, m in zones.items():
        tm = tri_zones[zname]
        if not np.any(m) or not np.any(tm):
            out[zname] = {"share": 0.0, "stretched_max": 0.0, "p99": 1.0, "flipped_max": 0.0}
            continue
        w = L0[m]
        stretched = ((ratios[:, m] > STRETCH_LIMIT) * w[None, :]).sum(axis=1) / float(w.sum())
        out[zname] = {
            "share": _r(float(w.sum()) / total),
            "stretched_max": _r(stretched.max()),
            "p99": _r(_wpercentile(ratios[:, m].ravel(), np.tile(w, n), 0.99), 3),
            "flipped_max": _r(((flipped[:, tm] * tri_area[tm][None, :]).sum(axis=1) / float(tri_area[tm].sum())).max()),
        }
    return {"clip": clip, "limit": STRETCH_LIMIT, "zones": out}


def _save_worst_step(proxy: OrbitVDTMProxy, rot: dict[str, Any], sharpness: float, out_dir: Path, name: str) -> list[str]:
    """Render the two frames either side of the worst rotation step plus a 4x amplified difference."""
    rest = proxy.rig.rest_pose(proxy.rest_joints)
    az1 = float(rot["hard_switch_area"]["at"])
    az0 = az1 + float(rot["step_deg"])
    ims = [
        np.asarray(proxy.render_vdtm_frame(rest, cam_az_deg=a, pitch_deg=rot["pitch_deg"], size=384, sharpness=sharpness)[0], dtype=np.float32)
        for a in (az0, az1)
    ]
    diff = np.clip(np.abs(ims[0][..., :3] - ims[1][..., :3]) * 4.0, 0, 255)
    strip = np.concatenate([ims[0][..., :3], ims[1][..., :3], diff], axis=1).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_rot_p{rot['pitch_deg']:.0f}_az{az1:.1f}.png"
    Image.fromarray(strip, "RGB").save(path)
    return [str(path)]


def vdtm_quality_report(
    char_dir: Path,
    *,
    proxy_glb: Path | None = None,
    bank_dir: Path | None = None,
    sharpness: float = 10.0,
    pitches: tuple[float, ...] = (0.0, 60.0),
    clips: tuple[str, ...] = ("walk", "attack"),
    sweep_step_deg: float = 1.0,
    clip_az_deg: float = -20.0,
    clip_substeps: int = 4,
    res: int = 256,
    raster_size: int = 192,
    frames_dir: Path | None = None,
) -> dict[str, Any]:
    """Measure one VDTM character on the CPU reference path. Colour figures are 8-bit levels."""
    proxy_glb = proxy_glb or (char_dir / ORBIT_DIR / VDTM_DIR / "proxy.glb")
    # The alignment cache belongs to the mesh, so it sits beside whichever proxy is measured.
    proxy = OrbitVDTMProxy(
        bank_dir or (char_dir / ORBIT_DIR / "bank"),
        proxy_glb,
        tex_res=res, depth_res=res, cache_align=proxy_glb.parent / "aligned_mesh.npz",
    )
    tri_region = _tri_regions(proxy)
    rep: dict[str, Any] = {
        "name": char_dir.name,
        "rig": proxy.rig.id,
        "sharpness": sharpness,
        "triangles": int(len(proxy.F)),
        "views": len(proxy.view_frames),
        "fit": _fit(proxy),
        "coverage": _coverage(proxy, tri_region),
        "own_view": _own_view(proxy, tri_region, sharpness),
        "rotation": [_rotation(proxy, tri_region, p, sweep_step_deg, sharpness, raster_size) for p in pitches],
        "clips": [
            _clip(proxy, tri_region, c, p, clip_az_deg, clip_substeps, sharpness, raster_size)
            for c in clips for p in pitches
        ],
        "stretch": [_stretch(proxy, c) for c in clips],
    }
    if frames_dir is not None:
        rep["frames"] = [f for rot in rep["rotation"] for f in _save_worst_step(proxy, rot, sharpness, frames_dir, char_dir.name)]
    return rep


def format_reports(reports: list[dict[str, Any]]) -> str:
    """Side-by-side text table, one column per character."""
    def pct(x: float | None) -> str:
        return "-" if x is None else f"{100.0 * x:.1f}%"

    rows: list[tuple[str, list[str]]] = [
        ("fit: align IoU", [str(r["fit"]["align_iou"]) for r in reports]),
        ("fit: paint the views agree on (mean / worst view)", [f"{pct(r['fit']['views_agree']['mean'])} / {pct(r['fit']['views_agree']['min'])}" for r in reports]),
        ("fit: see-through holes in the rest mesh, per view (mean / worst)", [f"{r['fit']['perforation']['holes_mean']} / {r['fit']['perforation']['holes_max']}" for r in reports]),
        ("fit: paint cut off (mean / max)", [f"{pct(r['fit']['paint_cut_off']['mean'])} / {pct(r['fit']['paint_cut_off']['max'])}" for r in reports]),
        ("coverage: unseen area (worst region)", [f"{pct(r['coverage']['unseen_area'])} ({r['coverage']['worst_region']})" for r in reports]),
        ("own view: error (worst region)", [f"{r['own_view']['mae']} ({r['own_view']['worst_region']} {r['own_view']['by_region'].get(r['own_view']['worst_region'])})" for r in reports]),
        ("own view: head error", [str(r["own_view"]["by_region"].get("head", "-")) for r in reports]),
        ("own view: fallback area, error there / elsewhere", [
            "-" if not r["own_view"].get("fallback") else
            f"{pct(r['own_view']['fallback']['area'])}, {r['own_view']['fallback']['mae']} / {r['own_view']['fallback']['mae_elsewhere']}"
            for r in reports
        ]),
        ("own view: worst block", [f"{r['own_view']['worst_block'].get('mae')} ({r['own_view']['worst_block'].get('region', '-')})" for r in reports]),
    ]
    for i, rot in enumerate(reports[0]["rotation"]):
        tag = f"rotate p{rot['pitch_deg']:.0f}"
        rows += [
            (f"{tag}: change/step mean, p99", [f"{r['rotation'][i]['mean']}, {r['rotation'][i]['p99']}" for r in reports]),
            (f"{tag}: pop ratio", [str(r["rotation"][i]["pop_ratio"]) for r in reports]),
            (f"{tag}: hard-switch area max (region)", [f"{pct(r['rotation'][i]['hard_switch_area']['max'])} ({r['rotation'][i]['worst_region']})" for r in reports]),
        ]
    for i, cl in enumerate(reports[0]["clips"]):
        tag = f"{cl['clip']} p{cl['pitch_deg']:.0f}"
        rows += [
            (f"{tag}: no valid view max", [pct(r["clips"][i]["no_valid_view"]["max"]) for r in reports]),
            (f"{tag}: no aligned view max", [pct(r["clips"][i]["no_aligned_view"]["max"]) for r in reports]),
            (f"{tag}: picture drawn from baked fallback, max", [pct((r["clips"][i].get("baked_fallback") or {}).get("max")) for r in reports]),
            (f"{tag}: change p99, hard-switch max", [f"{r['clips'][i]['p99']}, {pct(r['clips'][i]['hard_switch_area']['max'])}" for r in reports]),
        ]
    zone_names = ("all", "loose", "below_pelvis", "behind_torso")
    rows.append((
        "loose geometry share (below pelvis / behind torso)",
        ["{} ({} / {})".format(*(pct(r["stretch"][0]["zones"][z]["share"]) for z in zone_names[1:])) if r["stretch"] else "-" for r in reports],
    ))
    for i, st in enumerate(reports[0]["stretch"]):
        rows.append((
            f"{st['clip']}: edges >{st['limit']}x, worst frame (all / loose / below pelvis / behind torso)",
            [" / ".join(pct(r["stretch"][i]["zones"][z]["stretched_max"]) for z in zone_names) for r in reports],
        ))
        rows.append((
            f"{st['clip']}: surface inside out, worst frame (same zones)",
            [" / ".join(pct(r["stretch"][i]["zones"][z]["flipped_max"]) for z in zone_names) for r in reports],
        ))
    pieces = sorted({z for r in reports for st in r["stretch"] for z in st["zones"]} - set(zone_names))
    if pieces:
        for i, st in enumerate(reports[0]["stretch"]):
            for label, key in (("edges >1.5x", "stretched_max"), ("inside out", "flipped_max")):
                rows.append((
                    f"{st['clip']}: {label} in declared cloth ({' / '.join(pieces)})",
                    [" / ".join(pct(r["stretch"][i]["zones"][z][key]) if z in r["stretch"][i]["zones"] else "-" for z in pieces) for r in reports],
                ))
    head = ["metric"] + [r["name"] for r in reports]
    table = [head] + [[label, *vals] for label, vals in rows]
    widths = [max(len(row[c]) for row in table) for c in range(len(head))]
    return "\n".join("  ".join(cell.ljust(widths[c]) for c, cell in enumerate(row)).rstrip() for row in table)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m puppet_studio.orbit_vdtm_report", description=__doc__.split("\n")[0])
    ap.add_argument("chars", nargs="+", type=Path, help="Character folders containing orbit/bank and orbit/vdtm/proxy.glb")
    ap.add_argument("--sharpness", type=float, default=10.0, help="View-alignment sharpness to evaluate (default 10)")
    ap.add_argument("--pitches", default="0,60", help="Camera pitches for rotation and clip checks (default 0,60)")
    ap.add_argument("--clips", default="walk,attack", help="Built-in clips to check (default walk,attack)")
    ap.add_argument("--sweep-step", type=float, default=1.0, help="Rotation sweep step in degrees (default 1)")
    ap.add_argument("--res", type=int, default=256, help="Painting and rest-depth resolution to evaluate at (default 256)")
    ap.add_argument("--out", type=Path, default=None, help="Write the full JSON report here")
    ap.add_argument("--json", action="store_true", help="Print the full JSON instead of the summary table")
    ap.add_argument("--frames-dir", type=Path, default=None, help="Save before/after/difference strips of the worst rotation step")
    args = ap.parse_args(argv)

    reports = [
        vdtm_quality_report(
            c,
            sharpness=args.sharpness,
            pitches=tuple(float(p) for p in args.pitches.split(",") if p),
            clips=tuple(c2 for c2 in args.clips.split(",") if c2),
            sweep_step_deg=args.sweep_step,
            res=args.res,
            frames_dir=args.frames_dir,
        )
        for c in args.chars
    ]
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps(reports, indent=2) if args.json else format_reports(reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())
