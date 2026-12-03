"""Modular hand-slot partitioning, procedural painted skin-gradient sampling, and parametric hand parts.

Splits a humanoid VDTM proxy mesh cleanly at each wrist plane into `hand_r` and `hand_l`
submesh ranges (mirroring the `body`/`head` collar split), computes the exact 3D centroid and
cross-section of each cut wrist opening so mounted hands plug the cuff solidly with zero gap,
extracts a 3-stop painterly skin gradient (`shadow` -> `mid` -> `lit`) directly from the
character's calibrated orbit cutouts, and mounts anatomically sculpted Catmull-Clark parametric
hands (`fist` and `open`, baked from `asset-pipeline/tools/parametric-hands` with tendons,
palm creases, knuckle folds, and fingernails) in the exact wrist frame of `forearm_r`/`forearm_l`.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np

PARAMETRIC_HANDS_NPZ = Path(__file__).resolve().parent / "assets" / "parametric_hands.npz"


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, -1.0, 0.0], dtype=np.float64)


def wrist_frame(
    elbow: np.ndarray,
    wrist: np.ndarray,
    side_sign: float,
    hand_turn_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal `(along, inward, forward)` basis at a wrist joint.

    Matches `orbit_guide.relaxed_hand_capsules`:
      - `along`:   unit forearm axis pointing elbow -> wrist -> fingers
      - `inward`:  palm-facing normal pointing toward the torso (rotated by `hand_turn_deg`)
      - `forward`: thumb edge (+Z-ish in neutral A-pose)
    `side_sign`: `-1.0` for character's right hand (-X), `+1.0` for left hand (+X).
    """
    along = _unit(np.asarray(wrist, dtype=np.float64) - np.asarray(elbow, dtype=np.float64))
    z_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd0 = _unit(z_world - float(np.dot(z_world, along)) * along)
    inward0 = _unit(np.cross(along, fwd0))
    if float(inward0[0]) * side_sign > 0.0:
        inward0 = -inward0

    rad = math.radians(float(hand_turn_deg))
    c, s = math.cos(rad), math.sin(rad)
    inward = _unit(c * inward0 - s * fwd0)
    forward = _unit(s * inward0 + c * fwd0)
    return along, inward, forward


def slice_mesh_at_wrist_planes(
    V: np.ndarray,
    N: np.ndarray,
    F: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    fallback_rgb: np.ndarray,
    body_tri_mask: np.ndarray,
    head_tri_mask: np.ndarray,
    rest_joints: dict[str, Any],
    bone_names: tuple[str, ...] | list[str],
    *,
    wrist_margin_m: float = -0.068,
    max_radius_m: float = 0.115,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide only the triangles straddling each wrist cut plane so the wrist boundary
    is a razor-clean circular loop instead of a jagged sawtooth of unclipped triangles.

    Both sides of the split share the exact interpolated boundary vertices, so `Baked Open`
    mode stays 100% seamless while `Fist` / `Swapped Open` / `Hidden` gets a clean cuff edge.
    """
    name_to_idx = {str(b): i for i, b in enumerate(bone_names)}
    if (
        "forearm_r" not in name_to_idx
        or "forearm_l" not in name_to_idx
        or not all(k in rest_joints for k in ("r_elbow", "r_wrist", "l_elbow", "l_wrist"))
    ):
        return V, N, F, bone_ids, bone_weights, fallback_rgb, body_tri_mask, head_tri_mask

    V_cur = V.astype(np.float64, copy=True)
    N_cur = N.astype(np.float64, copy=True)
    F_cur = F.astype(np.int32, copy=True)
    bids_cur = bone_ids.astype(np.uint8, copy=True)
    bw_cur = bone_weights.astype(np.float64, copy=True)
    fb_cur = fallback_rgb.astype(np.float32, copy=True)
    bm_cur = body_tri_mask.astype(bool, copy=True)
    hm_cur = head_tri_mask.astype(bool, copy=True)

    for side in ("r", "l"):
        bi = name_to_idx[f"forearm_{side}"]
        el = np.asarray(rest_joints[f"{side}_elbow"], dtype=np.float64)
        wr = np.asarray(rest_joints[f"{side}_wrist"], dtype=np.float64)
        fa = _unit(wr - el)

        rel = V_cur - wr[None, :]
        signed_d = (rel @ fa) - float(wrist_margin_m)  # >= 0 is distal (hand), < 0 is proximal (forearm)
        rad = np.linalg.norm(rel - (rel @ fa)[:, None] * fa[None, :], axis=1)
        w_b = np.where(bids_cur == bi, bw_cur, 0.0).sum(axis=1)

        tri_d = signed_d[F_cur]
        tri_rad = rad[F_cur].mean(axis=1)
        tri_wb = w_b[F_cur].mean(axis=1)
        straddle = (
            (tri_d.min(axis=1) < -1e-6)
            & (tri_d.max(axis=1) > 1e-6)
            & (tri_rad <= float(max_radius_m))
            & (tri_wb >= 0.45)
        )
        straddle_idxs = np.nonzero(straddle)[0]
        if len(straddle_idxs) == 0:
            continue

        new_V: list[np.ndarray] = []
        new_N: list[np.ndarray] = []
        new_bids: list[np.ndarray] = []
        new_bw: list[np.ndarray] = []
        new_fb: list[np.ndarray] = []
        edge_cache: dict[tuple[int, int], int] = {}
        base_nv = len(V_cur)

        def interp_edge(ia: int, ib: int) -> int:
            key = (ia, ib) if ia < ib else (ib, ia)
            if key in edge_cache:
                return edge_cache[key]
            da, db = float(signed_d[ia]), float(signed_d[ib])
            t = float(np.clip(da / (da - db), 0.0, 1.0)) if abs(da - db) > 1e-12 else 0.5
            vp = (1.0 - t) * V_cur[ia] + t * V_cur[ib]
            vn = (1.0 - t) * N_cur[ia] + t * N_cur[ib]
            vn = vn / max(float(np.linalg.norm(vn)), 1e-8)
            vf = (1.0 - t) * fb_cur[ia] + t * fb_cur[ib]
            # Inherit skin weights from the endpoint closest along the edge (keeps 4-slot indices valid)
            src_i = ia if t < 0.5 else ib
            idx_new = base_nv + len(new_V)
            new_V.append(vp)
            new_N.append(vn)
            new_bids.append(bids_cur[src_i])
            new_bw.append(bw_cur[src_i])
            new_fb.append(vf)
            edge_cache[key] = idx_new
            return idx_new

        keep_mask = ~straddle
        out_F = [F_cur[keep_mask]]
        out_bm = [bm_cur[keep_mask]]
        out_hm = [hm_cur[keep_mask]]
        add_F: list[tuple[int, int, int]] = []
        add_bm: list[bool] = []
        add_hm: list[bool] = []

        for ti in straddle_idxs:
            i0, i1, i2 = int(F_cur[ti, 0]), int(F_cur[ti, 1]), int(F_cur[ti, 2])
            d0, d1, d2 = float(signed_d[i0]), float(signed_d[i1]), float(signed_d[i2])
            bm_v, hm_v = bool(bm_cur[ti]), bool(hm_cur[ti])
            pos_flags = [d0 >= 0.0, d1 >= 0.0, d2 >= 0.0]
            # Rotate triangle cyclically so the lone vertex (either only-positive or only-negative) is `a`,
            # preserving original CCW winding (a, b, c).
            n_pos = sum(pos_flags)
            if n_pos == 1:
                lone = pos_flags.index(True)
            else:
                lone = pos_flags.index(False)
            verts_rot = [i0, i1, i2]
            a = verts_rot[lone]
            b = verts_rot[(lone + 1) % 3]
            c = verts_rot[(lone + 2) % 3]
            ab = interp_edge(a, b)
            ac = interp_edge(a, c)
            # 1 tri on lone side: (a, ab, ac); 2 tris on pair side: (ab, b, c) and (ab, c, ac)
            add_F.append((a, ab, ac))
            add_F.append((ab, b, c))
            add_F.append((ab, c, ac))
            add_bm.extend([bm_v, bm_v, bm_v])
            add_hm.extend([hm_v, hm_v, hm_v])

        if new_V and (base_nv + len(new_V)) <= 65535:
            V_cur = np.concatenate([V_cur, np.asarray(new_V, dtype=np.float64)], axis=0)
            N_cur = np.concatenate([N_cur, np.asarray(new_N, dtype=np.float64)], axis=0)
            bids_cur = np.concatenate([bids_cur, np.asarray(new_bids, dtype=np.uint8)], axis=0)
            bw_cur = np.concatenate([bw_cur, np.asarray(new_bw, dtype=np.float64)], axis=0)
            fb_cur = np.concatenate([fb_cur, np.asarray(new_fb, dtype=np.float32)], axis=0)
            out_F.append(np.asarray(add_F, dtype=np.int32))
            out_bm.append(np.asarray(add_bm, dtype=bool))
            out_hm.append(np.asarray(add_hm, dtype=bool))
            F_cur = np.concatenate(out_F, axis=0)
            bm_cur = np.concatenate(out_bm, axis=0)
            hm_cur = np.concatenate(out_hm, axis=0)

    return V_cur, N_cur, F_cur, bids_cur, bw_cur, fb_cur, bm_cur, hm_cur


def split_hand_triangles(
    V_rest: np.ndarray,
    F: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest_joints: dict[str, Any],
    bone_names: tuple[str, ...] | list[str],
    *,
    wrist_margin_m: float = -0.068,
    max_radius_m: float = 0.115,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Classify triangles distal to `r_wrist` / `l_wrist` into `(hand_r_mask, hand_l_mask)`."""
    n_f = len(F)
    empty = np.zeros(n_f, dtype=bool)
    name_to_idx = {str(b): i for i, b in enumerate(bone_names)}
    if (
        "forearm_r" not in name_to_idx
        or "forearm_l" not in name_to_idx
        or not all(k in rest_joints for k in ("r_elbow", "r_wrist", "l_elbow", "l_wrist"))
    ):
        return empty.copy(), empty.copy(), {}

    bi_r = name_to_idx["forearm_r"]
    bi_l = name_to_idx["forearm_l"]

    w_r = np.where(bone_ids == bi_r, bone_weights, 0.0).sum(axis=1)
    w_l = np.where(bone_ids == bi_l, bone_weights, 0.0).sum(axis=1)

    tri_c = V_rest[F].mean(axis=1)
    tri_wr = w_r[F].mean(axis=1)
    tri_wl = w_l[F].mean(axis=1)

    masks: list[np.ndarray] = []
    for side, tri_w in (("r", tri_wr), ("l", tri_wl)):
        el = np.asarray(rest_joints[f"{side}_elbow"], dtype=np.float64)
        wr = np.asarray(rest_joints[f"{side}_wrist"], dtype=np.float64)
        fa = _unit(wr - el)
        rel = tri_c - wr[None, :]
        along = rel @ fa
        perp = rel - along[:, None] * fa[None, :]
        rad = np.linalg.norm(perp, axis=1)
        m = (along >= float(wrist_margin_m)) & (rad <= float(max_radius_m)) & (tri_w >= 0.45)
        masks.append(m)

    hand_r_m = masks[0]
    hand_l_m = masks[1] & (~hand_r_m)
    return hand_r_m, hand_l_m, {"bone_r": bi_r, "bone_l": bi_l}


def compute_wrist_anchors(
    V_rest: np.ndarray,
    F: np.ndarray,
    body_core_mask: np.ndarray,
    hand_r_mask: np.ndarray,
    hand_l_mask: np.ndarray,
    rest_joints: dict[str, Any],
    *,
    hand_turn_deg: float = 0.0,
) -> dict[str, dict[str, Any]]:
    """Measure the exact 3D centroid and cross-section half-extents of each cut wrist ring.

    Anchoring the parametric hand's wrist base directly on the mesh's actual cut boundary ring
    eliminates any sideways offset or hollow sleeve gap caused by skeleton-vs-mesh wrist drift.
    """
    body_verts = np.unique(F[body_core_mask]) if bool(body_core_mask.any()) else np.array([], dtype=np.int32)
    anchors: dict[str, dict[str, Any]] = {}
    for side, h_mask in (("r", hand_r_mask), ("l", hand_l_mask)):
        if not bool(h_mask.any()) or f"{side}_elbow" not in rest_joints or f"{side}_wrist" not in rest_joints:
            continue
        el = np.asarray(rest_joints[f"{side}_elbow"], dtype=np.float64)
        wr = np.asarray(rest_joints[f"{side}_wrist"], dtype=np.float64)
        side_sign = 1.0 if side == "l" else -1.0
        along, inward, fwd = wrist_frame(el, wr, side_sign, hand_turn_deg=hand_turn_deg)
        eX = fwd if side == "l" else -fwd
        eZ = -inward

        h_verts = np.unique(F[h_mask])
        ring_v = np.intersect1d(body_verts, h_verts)
        if len(ring_v) < 6:
            pts_h = V_rest[h_verts]
            proj = (pts_h - wr[None, :]) @ along
            ring_v = h_verts[proj <= float(np.percentile(proj, 18))]
        if len(ring_v) < 3:
            ring_v = h_verts
        if len(ring_v) < 3:
            continue

        pts = V_rest[ring_v]
        center = pts.mean(axis=0)
        rel = pts - center[None, :]
        # Measure 90th-percentile half-width (thumb-to-pinky, eX) and half-depth (palm-to-back, eZ)
        rx = float(np.percentile(np.abs(rel @ eX), 90))
        rz = float(np.percentile(np.abs(rel @ eZ), 90))

        # Also measure the character's actual baked hand breadth & reach so brutes get meaty
        # hands and slender elves get slender hands automatically.
        rel_h = V_rest[h_verts] - center[None, :]
        h_along = rel_h @ along
        h_x = rel_h @ eX
        hand_len = float(np.percentile(h_along, 98)) if len(h_verts) >= 6 else 0.165
        hand_width = float(np.percentile(h_x, 95) - np.percentile(h_x, 5)) if len(h_verts) >= 6 else 0.105
        anchors[side] = {
            "center": center,
            "rx": float(np.clip(rx, 0.018, 0.055)),
            "rz": float(np.clip(rz, 0.015, 0.048)),
            "hand_len": float(np.clip(hand_len, 0.08, 0.30)),
            "hand_width": float(np.clip(hand_width, 0.05, 0.22)),
            "ring_verts": ring_v,
        }

    # Bilateral symmetry for hand_scale so left and right swapped hands match each other identically
    if "r" in anchors and "l" in anchors:
        mean_w = 0.5 * (anchors["r"]["hand_width"] + anchors["l"]["hand_width"])
        mean_l = 0.5 * (anchors["r"]["hand_len"] + anchors["l"]["hand_len"])
        for s in ("r", "l"):
            anchors[s]["hand_width"] = mean_w
            anchors[s]["hand_len"] = mean_l
    return anchors


def sample_skin_palette(
    V_rest: np.ndarray,
    fallback_rgb: np.ndarray | None,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest_joints: dict[str, Any],
    bone_names: tuple[str, ...] | list[str],
    *,
    view_rgbs: list[np.ndarray] | None = None,
    view_alphas: list[np.ndarray] | None = None,
    view_cams: list[dict[str, Any]] | None = None,
) -> dict[str, list[float]]:
    """Procedurally extract a 3-stop painterly skin gradient (`shadow`, `mid`, `lit`) from painted hand pixels.

    Projects the character's own hand vertices into the calibrated orbit cutouts (front + sides)
    so the swapped hand shares the painting's exact warm highlights, flesh midtones, and rich
    painted shadows rather than a single flat synthetic tint.
    """
    default_pal = {
        "shadow": [0.34, 0.19, 0.15],
        "mid": [0.62, 0.41, 0.32],
        "lit": [0.80, 0.59, 0.48],
    }
    name_to_idx = {str(b): i for i, b in enumerate(bone_names)}

    hand_verts: list[np.ndarray] = []
    hand_idx_list: list[np.ndarray] = []
    for side in ("r", "l"):
        bname = f"forearm_{side}"
        if bname in name_to_idx and f"{side}_elbow" in rest_joints and f"{side}_wrist" in rest_joints:
            bi = name_to_idx[bname]
            el = np.asarray(rest_joints[f"{side}_elbow"], dtype=np.float64)
            wr = np.asarray(rest_joints[f"{side}_wrist"], dtype=np.float64)
            fa = _unit(wr - el)
            w_b = np.where(bone_ids == bi, bone_weights, 0.0).sum(axis=1)
            rel = V_rest - wr[None, :]
            along = rel @ fa
            rad = np.linalg.norm(rel - along[:, None] * fa[None, :], axis=1)
            m = (along >= -0.025) & (along <= 0.13) & (rad <= 0.085) & (w_b >= 0.55)
            if int(m.sum()) >= 8:
                hand_verts.append(V_rest[m])
                hand_idx_list.append(np.nonzero(m)[0])

    sampled_pts: list[np.ndarray] = []
    if view_rgbs and view_cams and hand_verts:
        hv = np.concatenate(hand_verts, axis=0)
        for vi, (v_rgb, v_cam) in enumerate(zip(view_rgbs, view_cams)):
            v_alpha = view_alphas[vi] if (view_alphas and vi < len(view_alphas)) else None
            tgt = np.asarray(v_cam["target"], dtype=np.float64)
            right = np.asarray(v_cam["right"], dtype=np.float64)
            up = np.asarray(v_cam["up"], dtype=np.float64)
            ortho = float(v_cam["ortho_scale"])
            H_im, W_im = v_rgb.shape[:2]
            rel = hv - tgt[None, :]
            u = (rel @ right) / ortho + 0.5
            v = 0.5 - (rel @ up) / ortho
            px = np.clip(np.round(u * (W_im - 1)).astype(np.int32), 0, W_im - 1)
            py = np.clip(np.round(v * (H_im - 1)).astype(np.int32), 0, H_im - 1)
            valid = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
            if v_alpha is not None:
                valid = valid & (v_alpha[py, px] > 0.80)
            if int(valid.sum()) >= 12:
                pts = np.asarray(v_rgb[py[valid], px[valid]], dtype=np.float64)
                if pts.max() > 1.5:
                    pts = pts / 255.0
                sampled_pts.append(pts)

    if sampled_pts:
        pts = np.concatenate(sampled_pts, axis=0)
        lum = 0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]
        # Exclude near-black outline halo pixels (< 5th pct) and extreme specular (< 97th)
        def band_med(lo_p: float, hi_p: float) -> list[float]:
            lo, hi = float(np.percentile(lum, lo_p)), float(np.percentile(lum, hi_p))
            band = pts[(lum >= lo) & (lum <= hi)]
            if len(band) < 4:
                band = pts
            med = np.median(band, axis=0)
            return [round(float(np.clip(c, 0.05, 0.96)), 4) for c in med]

        sh = band_med(12, 34)
        md = band_med(48, 68)
        lt = band_med(80, 95)
        # Ensure gentle monotonic warmth separation so the gradient always models form cleanly
        sh_arr = np.asarray(sh, dtype=np.float64)
        md_arr = np.asarray(md, dtype=np.float64)
        lt_arr = np.asarray(lt, dtype=np.float64)
        if float(np.mean(lt_arr - sh_arr)) < 0.14:
            sh_arr = np.clip(md_arr * np.array([0.58, 0.49, 0.47]), 0.05, 0.95)
            lt_arr = np.clip(md_arr * np.array([1.22, 1.18, 1.14]), 0.05, 0.96)
        return {
            "shadow": [round(float(c), 4) for c in sh_arr],
            "mid": [round(float(c), 4) for c in md_arr],
            "lit": [round(float(c), 4) for c in lt_arr],
        }

    # Fallback when called on legacy `.rvdtm` without cutout views
    if fallback_rgb is not None and len(fallback_rgb) == len(V_rest) and hand_idx_list:
        rgb = np.asarray(fallback_rgb, dtype=np.float64)
        if rgb.max() > 1.5:
            rgb = rgb / 255.0
        pts = np.clip(rgb[np.concatenate(hand_idx_list)], 0.0, 1.0)
        lum = 0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]
        top = pts[lum >= float(np.percentile(lum, 70))]
        if len(top) >= 4:
            md_arr = np.power(np.clip(np.median(top, axis=0), 0.02, 0.96), 0.72)
            sh_arr = np.clip(md_arr * np.array([0.56, 0.47, 0.45]), 0.05, 0.95)
            lt_arr = np.clip(md_arr * np.array([1.24, 1.19, 1.14]), 0.05, 0.96)
            return {
                "shadow": [round(float(c), 4) for c in sh_arr],
                "mid": [round(float(c), 4) for c in md_arr],
                "lit": [round(float(c), 4) for c in lt_arr],
            }
    return default_pal


def sample_skin_tint(
    V_rest: np.ndarray,
    fallback_rgb: np.ndarray | None,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest_joints: dict[str, Any],
    bone_names: tuple[str, ...] | list[str],
    *,
    view_rgb: np.ndarray | None = None,
    view_alpha: np.ndarray | None = None,
    view_cam: dict[str, Any] | None = None,
) -> list[float]:
    """Return representative midtone skin RGB `[r, g, b]` (wrapper around `sample_skin_palette`)."""
    pal = sample_skin_palette(
        V_rest, fallback_rgb, bone_ids, bone_weights, rest_joints, bone_names,
        view_rgbs=[view_rgb] if view_rgb is not None else None,
        view_alphas=[view_alpha] if view_alpha is not None else None,
        view_cams=[view_cam] if view_cam is not None else None,
    )
    return pal["mid"]


def _gouache_brush_grain(V_loc: np.ndarray) -> np.ndarray:
    """Deterministic low-frequency painterly dry-brush grain in hand-local space (`~0.94..1.06`)."""
    x, y, z = V_loc[:, 0] * 140.0, V_loc[:, 1] * 95.0, V_loc[:, 2] * 140.0
    g1 = np.sin(x * 1.7 + y * 0.9 + np.cos(z * 1.3))
    g2 = np.cos(y * 2.3 - z * 1.6 + np.sin(x * 1.1))
    return (1.0 + 0.032 * g1 + 0.022 * g2).astype(np.float32)


@lru_cache(maxsize=1)
def _load_parametric_hands_npz() -> dict[str, np.ndarray]:
    if not PARAMETRIC_HANDS_NPZ.is_file():
        raise FileNotFoundError(
            f"Parametric hand asset not found at {PARAMETRIC_HANDS_NPZ}; "
            "run `node scripts/bake_parametric_hands.mjs` to regenerate it."
        )
    with np.load(PARAMETRIC_HANDS_NPZ) as z:
        return {k: z[k].copy() for k in z.files}


def build_hand_mesh(
    kind: str,
    *,
    elbow: np.ndarray,
    wrist: np.ndarray,
    side: str,
    height_m: float = 1.72,
    hand_turn_deg: float = 0.0,
    anchor: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mount an anatomically-sculpted parametric `fist` or `open` hand mesh in world rest-pose coordinates.

    When `anchor` (from `compute_wrist_anchors`) is provided, the parametric hand's wrist base is
    centered DEAD-ON the actual mesh cut ring centroid and smoothly tapered to plug the sleeve/forearm
    cuff cross-section (`rx`, `rz`) cleanly from every angle.
    """
    if kind not in ("fist", "open"):
        raise ValueError(f"Unknown modular hand kind '{kind}' (expected 'fist' or 'open')")
    if side not in ("r", "l"):
        raise ValueError(f"Unknown hand side '{side}' (expected 'r' or 'l')")

    bank = _load_parametric_hands_npz()
    key = f"{kind}_{side}"
    V_loc = bank[f"{key}_V"].astype(np.float64)
    N_loc = bank[f"{key}_N"].astype(np.float64)
    F = bank[f"{key}_F"].astype(np.int32)
    rgb_mul = bank[f"{key}_C"].astype(np.float32)
    mat_ids = bank[f"{key}_M"].astype(np.uint8)

    side_sign = 1.0 if side == "l" else -1.0
    along, inward, fwd = wrist_frame(elbow, wrist, side_sign, hand_turn_deg=hand_turn_deg)
    sc_height = (float(height_m) / 1.72) * 1.04
    if anchor is not None and "hand_width" in anchor and "hand_len" in anchor:
        # Auto-fit hand scale to the character's actual baked hand breadth & reach (canonical heroic open = 104mm x 165mm)
        sc_w = float(anchor["hand_width"]) / 0.102
        sc_l = float(anchor["hand_len"]) / 0.162
        sc = float(np.clip(0.55 * sc_w + 0.45 * sc_l, sc_height * 0.85, sc_height * 1.28))
    else:
        sc = sc_height

    eX = fwd if side == "l" else -fwd
    eY = along
    eZ = -inward
    R = np.stack([eX, eY, eZ], axis=1)

    V_adj = V_loc.copy()
    w_mask_loc = V_adj[:, 1] < 0.014
    w_cx = float(V_adj[w_mask_loc, 0].mean()) if bool(w_mask_loc.any()) else 0.0
    w_cz = float(V_adj[w_mask_loc, 2].mean()) if bool(w_mask_loc.any()) else 0.0
    V_adj[:, 0] -= w_cx
    V_adj[:, 2] -= w_cz

    if anchor is not None and "center" in anchor:
        # Seat the wrist collar dead-center on the planar-clipped cut ring centroid.
        # Fit the visible wrist at y=0 snugly *inside* the cut opening (0.86*rx, 0.84*rz)
        # and gently taper the 1.8 cm tucked plug (y < 0) *inward* (0.76x) so the wrist
        # collar nests cleanly inside the sleeve cuff and NEVER bursts through its walls!
        origin = np.asarray(anchor["center"], dtype=np.float64) - (0.002 * sc) * along
        base_rx = max(float(np.percentile(np.abs(V_adj[w_mask_loc, 0]), 90)) * sc, 0.016)
        base_rz = max(float(np.percentile(np.abs(V_adj[w_mask_loc, 2]), 90)) * sc, 0.012)
        sx = float(np.clip((float(anchor["rx"]) * 0.86) / base_rx, 0.78, 1.28))
        sz = float(np.clip((float(anchor["rz"]) * 0.84) / base_rz, 0.82, 1.50))

        # Smooth transition from cuff cross-section into natural palm over 3.2 cm
        blend_w = np.clip(1.0 - V_adj[:, 1] / 0.032, 0.0, 1.0) ** 1.3
        V_adj[:, 0] *= (1.0 + (sx - 1.0) * blend_w)
        V_adj[:, 2] *= (1.0 + (sz - 1.0) * blend_w)

        # Extend proximal wrist ring 1.8 cm into the sleeve cuff while tapering INWARD (0.76x)
        # so the plug never protrudes out of the forearm/cuff sides!
        plug_w = np.clip(1.0 - V_adj[:, 1] / 0.014, 0.0, 1.0)
        V_adj[:, 1] -= 0.018 * plug_w
        inward_taper = 1.0 - 0.24 * (plug_w ** 1.4)
        V_adj[:, 0] *= inward_taper
        V_adj[:, 2] *= inward_taper
    else:
        origin = np.asarray(wrist, dtype=np.float64) - (0.068 * sc) * along
        plug_w = np.clip(1.0 - V_adj[:, 1] / 0.014, 0.0, 1.0)
        V_adj[:, 1] -= 0.018 * plug_w
        inward_taper = 1.0 - 0.22 * (plug_w ** 1.4)
        V_adj[:, 0] *= inward_taper
        V_adj[:, 2] *= inward_taper

    # Add subtle anatomical warmth gradient (slight wrist cuff shadow -> warm ruddy knuckles/fingertips)
    # plus subtle deterministic gouache dry-brush grain so close-ups feel painted, not plastic.
    y_norm = np.clip(V_loc[:, 1] / max(float(V_loc[:, 1].max()), 0.08), 0.0, 1.0).astype(np.float32)
    knuckle_warm = np.stack([
        0.96 + 0.08 * y_norm,
        0.95 + 0.01 * y_norm,
        0.94 - 0.03 * y_norm,
    ], axis=1)
    wrist_cuff_ao = np.clip((V_loc[:, 1] + 0.002) / 0.024, 0.82, 1.0).astype(np.float32)
    grain = _gouache_brush_grain(V_loc)
    rgb_out = np.clip(rgb_mul * knuckle_warm * (wrist_cuff_ao * grain)[:, None], 0.15, 1.42).astype(np.float32)

    V_world = (V_adj * sc) @ R.T + origin[None, :]
    N_world = N_loc @ R.T
    N_world = N_world / np.maximum(np.linalg.norm(N_world, axis=1, keepdims=True), 1e-8)
    return V_world, N_world, F, rgb_out, mat_ids


def bake_hand_vertex_gradient(
    N_world: np.ndarray,
    shade_rgb: np.ndarray,
    skin_palette: dict[str, list[float]] | None,
) -> np.ndarray:
    """Bake the 3-stop painted skin ramp (`shadow` -> `mid` -> `lit`) relative to `mid` into vertex colors.

    In glTF PBR (`BaseColor * COLOR_0`), multiplying this normalized ramp by `skin_tint` (`mid`)
    reproduces the exact studio-lit 3-stop gouache skin gradient inside engines using standard PBR
    materials while staying clean if overridden by a glove/gauntlet tint.
    """
    shade = np.asarray(shade_rgb, dtype=np.float32)
    if not isinstance(skin_palette, dict) or not all(k in skin_palette for k in ("shadow", "mid", "lit")):
        return shade
    c_sh = np.asarray(skin_palette["shadow"][:3], dtype=np.float32)
    c_mid = np.asarray(skin_palette["mid"][:3], dtype=np.float32)
    c_lit = np.asarray(skin_palette["lit"][:3], dtype=np.float32)
    n = np.asarray(N_world, dtype=np.float32)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    # Match HAND_PART_FS_SRC key direction (upper-right-front studio gouache key)
    key = np.array([0.28, 0.72, 0.64], dtype=np.float32)
    key /= float(np.linalg.norm(key))
    nd = n @ key
    t = np.clip(nd * 0.5 + 0.5, 0.0, 1.0)
    # Piecewise 3-stop blend: 0..0.55 shadow->mid, 0.55..1.0 mid->lit
    lo = np.clip(t / 0.55, 0.0, 1.0)[:, None]
    hi = np.clip((t - 0.55) / 0.45, 0.0, 1.0)[:, None]
    grad = np.where((t < 0.55)[:, None], c_sh * (1.0 - lo) + c_mid * lo, c_mid * (1.0 - hi) + c_lit * hi)
    # Normalize by midtone so Engine `BaseColor (mid) * COLOR_0` reproduces `grad * shade`
    rel = grad / np.maximum(c_mid[None, :], 0.08)
    return np.clip(shade * rel, 0.25, 1.35).astype(np.float32)


def pack_hand_parts_binary(
    parts_spec: list[tuple[str, str, int]],
    *,
    rest_joints: dict[str, Any],
    height_m: float = 1.72,
    hand_turn_deg: float = 0.0,
    anchors: dict[str, dict[str, Any]] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Pack posed parametric hands into one compact 28-byte/vert binary blob + byte-offset table."""
    buf = bytearray()
    meta: dict[str, Any] = {"rgb_scale": 1.5, "stride": 28, "parts": {}}
    vtx_dtype = np.dtype([
        ("pos", "<f4", (3,)),
        ("norm", "<f4", (3,)),
        ("rgb", "u1", (3,)),
        ("mat", "u1"),
    ])

    def append_bytes(b: bytes) -> dict[str, int]:
        while len(buf) % 4 != 0:
            buf.append(0)
        off = len(buf)
        buf.extend(b)
        return {"offset": off, "length": len(b)}

    for kind, side, bone_index in parts_spec:
        V, N, F, rgb_mul, mat_ids = build_hand_mesh(
            kind,
            elbow=np.asarray(rest_joints[f"{side}_elbow"], dtype=np.float64),
            wrist=np.asarray(rest_joints[f"{side}_wrist"], dtype=np.float64),
            side=side,
            height_m=height_m,
            hand_turn_deg=hand_turn_deg,
            anchor=(anchors or {}).get(side),
        )
        v_arr = np.empty(len(V), dtype=vtx_dtype)
        v_arr["pos"] = V.astype("<f4")
        v_arr["norm"] = N.astype("<f4")
        v_arr["rgb"] = np.clip(np.round((rgb_mul / 1.5) * 255.0), 0, 255).astype(np.uint8)
        v_arr["mat"] = mat_ids
        idx_arr = F.reshape(-1).astype("<u2")

        v_ref = append_bytes(v_arr.tobytes())
        i_ref = append_bytes(idx_arr.tobytes())
        meta["parts"][f"{kind}_{side}"] = {
            "kind": kind,
            "side": side,
            "bone": int(bone_index),
            "vertex_count": int(len(V)),
            "index_count": int(len(idx_arr)),
            "vtx": v_ref,
            "idx": i_ref,
        }

    return bytes(buf), meta
