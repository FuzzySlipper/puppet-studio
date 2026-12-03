"""Modular hand-slot partitioning, skin-tone sampling, and reusable sculpted hand parts.

Splits a humanoid VDTM proxy mesh cleanly at each wrist plane into `hand_r` and `hand_l`
submesh ranges (mirroring the `body`/`head` collar split), samples the character's own
painted skin tone from the fallback vertex colors, and constructs lightweight, watertight
sculpted hand meshes (`fist` and `open`) in the exact wrist frame of `forearm_r`/`forearm_l`.

Because `hand_r`, `hand_l`, `fist_r`, and `fist_l` live as material slots on the single
skinned `.vdtm.glb`, switching either hand between open and closed fist is a 0-ms
`UpdateAnimatedMeshMaterials` swap with zero extra bones, zero extra draw instances, and
automatic skin/glove tinting.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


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
    # Character right (-X) palm faces +X; character left (+X) palm faces -X.
    if float(inward0[0]) * side_sign > 0.0:
        inward0 = -inward0

    rad = math.radians(float(hand_turn_deg))
    c, s = math.cos(rad), math.sin(rad)
    # Turn palm toward -Z (back) when hand_turn_deg > 0, matching orbit_guide.
    inward = _unit(c * inward0 - s * fwd0)
    forward = _unit(s * inward0 + c * fwd0)
    return along, inward, forward


def split_hand_triangles(
    V_rest: np.ndarray,
    F: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest_joints: dict[str, Any],
    bone_names: tuple[str, ...] | list[str],
    *,
    wrist_margin_m: float = -0.048,
    max_radius_m: float = 0.115,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Classify triangles distal to `r_wrist` / `l_wrist` into `(hand_r_mask, hand_l_mask)`.

    Only triangles predominantly skinned to `forearm_r` / `forearm_l` and within `max_radius_m`
    of the forearm axis are included, so nearby thigh/hip triangles are never cut.
    """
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

    # Per-vertex total weight on forearm_r / forearm_l (across all 4 slots).
    w_r = np.where(bone_ids == bi_r, bone_weights, 0.0).sum(axis=1)
    w_l = np.where(bone_ids == bi_l, bone_weights, 0.0).sum(axis=1)

    tri_c = V_rest[F].mean(axis=1)  # (n_f, 3)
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

    # Guarantee mutual exclusivity
    hand_r_m = masks[0]
    hand_l_m = masks[1] & (~hand_r_m)
    return hand_r_m, hand_l_m, {"bone_r": bi_r, "bone_l": bi_l}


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
    """Sample representative painted hand/skin tone `[r, g, b]` in `[0, 1]` sRGB.

    When `view_rgb` + `view_cam` (front calibrated cutout) are provided, projects hand vertices
    straight into the painted pixels for an exact match across any skin tone (human, orc, elf, etc.).
    Falls back to `fallback_rgb` (with shadow-average lift) when called on legacy `.rvdtm` files.
    """
    default_rgb = [0.70, 0.50, 0.40]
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
            m = (along >= 0.015) & (along <= 0.13) & (rad <= 0.085) & (w_b >= 0.55)
            if int(m.sum()) >= 8:
                hand_verts.append(V_rest[m])
                hand_idx_list.append(np.nonzero(m)[0])

    # Priority 1: project hand vertices directly into the calibrated painted front cutout.
    if view_rgb is not None and view_cam is not None and hand_verts:
        hv = np.concatenate(hand_verts, axis=0)
        tgt = np.asarray(view_cam["target"], dtype=np.float64)
        right = np.asarray(view_cam["right"], dtype=np.float64)
        up = np.asarray(view_cam["up"], dtype=np.float64)
        ortho = float(view_cam["ortho_scale"])
        H_im, W_im = view_rgb.shape[:2]
        rel = hv - tgt[None, :]
        u = (rel @ right) / ortho + 0.5
        v = 0.5 - (rel @ up) / ortho
        px = np.clip(np.round(u * (W_im - 1)).astype(np.int32), 0, W_im - 1)
        py = np.clip(np.round(v * (H_im - 1)).astype(np.int32), 0, H_im - 1)
        valid = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        if view_alpha is not None:
            valid = valid & (view_alpha[py, px] > 0.75)
        if int(valid.sum()) >= 12:
            pts = np.asarray(view_rgb[py[valid], px[valid]], dtype=np.float64)
            if pts.max() > 1.5:
                pts = pts / 255.0
            lum = 0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]
            lo, hi = float(np.percentile(lum, 45)), float(np.percentile(lum, 92))
            lit = pts[(lum >= lo) & (lum <= hi)]
            if len(lit) >= 6:
                med = np.median(lit, axis=0)
                return [round(float(np.clip(c, 0.08, 0.96)), 4) for c in med]

    # Priority 2: fallback_rgb on hand vertices (lifted slightly to compensate for multi-view shadow averaging).
    if fallback_rgb is None or len(fallback_rgb) != len(V_rest):
        return default_rgb
    rgb = np.asarray(fallback_rgb, dtype=np.float64)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)

    if hand_idx_list:
        pts = rgb[np.concatenate(hand_idx_list)]
        lum = 0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]
        top = pts[lum >= float(np.percentile(lum, 75))]
        if len(top) >= 4:
            med = np.power(np.clip(np.median(top, axis=0), 0.02, 0.96), 0.72)
            return [round(float(np.clip(c, 0.08, 0.96)), 4) for c in med]
    return default_rgb


def _capsule_mesh(
    a: np.ndarray,
    b: np.ndarray,
    r0: float,
    r1: float,
    *,
    segs: int = 10,
    cap_rings: int = 3,
    shade_a: float = 1.0,
    shade_b: float = 1.0,
    squash_in: float = 1.0,
    inward_axis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a smooth closed tapered capsule between `a` and `b`, optionally flattened along `inward_axis`."""
    axis = b - a
    length = float(np.linalg.norm(axis))
    u_ax = _unit(axis) if length > 1e-7 else np.array([0.0, -1.0, 0.0], dtype=np.float64)

    if inward_axis is not None:
        ref = inward_axis - float(np.dot(inward_axis, u_ax)) * u_ax
        if float(np.linalg.norm(ref)) < 1e-6:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u_ax[0]) < 0.8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            ref = ref - float(np.dot(ref, u_ax)) * u_ax
        e1 = _unit(ref)
    else:
        tmp = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u_ax[0]) < 0.8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        e1 = _unit(np.cross(u_ax, tmp))
    e2 = _unit(np.cross(u_ax, e1))

    # Build rings from south pole (a - r0*u_ax) to north pole (b + r1*u_ax)
    rings: list[tuple[np.ndarray, float, float]] = []
    # Cap around `a` (theta from -pi/2 to 0)
    for k in range(1, cap_rings + 1):
        th = -0.5 * math.pi + (0.5 * math.pi) * (k / cap_rings)
        pos = a + math.sin(th) * r0 * u_ax
        rad = math.cos(th) * r0
        rings.append((pos, rad, shade_a))
    # Cap around `b` (theta from 0 to +pi/2)
    for k in range(0, cap_rings):
        th = (0.5 * math.pi) * (k / cap_rings)
        pos = b + math.sin(th) * r1 * u_ax
        rad = math.cos(th) * r1
        rings.append((pos, rad, shade_b))

    verts: list[np.ndarray] = []
    shades: list[float] = []
    # South pole (idx 0)
    verts.append(a - r0 * u_ax)
    shades.append(shade_a * 0.92)
    for center, rad, sh in rings:
        for j in range(segs):
            ang = 2.0 * math.pi * (j / segs)
            ca, sa = math.cos(ang), math.sin(ang)
            pt = center + (ca * rad * squash_in) * e1 + (sa * rad) * e2
            verts.append(pt)
            # Subtle warm directional modeling: back of hand brighter, inner palm crease slightly darker
            shades.append(sh * (0.94 - 0.10 * ca))
    # North pole (last idx)
    verts.append(b + r1 * u_ax)
    shades.append(shade_b * 0.95)

    V = np.asarray(verts, dtype=np.float64)
    S = np.asarray(shades, dtype=np.float64)
    n_rings = len(rings)
    faces: list[tuple[int, int, int]] = []

    # South pole fan
    for j in range(segs):
        jn = (j + 1) % segs
        faces.append((0, 1 + jn, 1 + j))
    # Quads between rings
    for r in range(n_rings - 1):
        b0 = 1 + r * segs
        b1 = 1 + (r + 1) * segs
        for j in range(segs):
            jn = (j + 1) % segs
            faces.append((b0 + j, b0 + jn, b1 + jn))
            faces.append((b0 + j, b1 + jn, b1 + j))
    # North pole fan
    north_idx = len(verts) - 1
    top_base = 1 + (n_rings - 1) * segs
    for j in range(segs):
        jn = (j + 1) % segs
        faces.append((top_base + j, top_base + jn, north_idx))

    F = np.asarray(faces, dtype=np.int32)
    return V, F, S


def _compute_smooth_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    N = np.zeros_like(V)
    np.add.at(N, F[:, 0], fn)
    np.add.at(N, F[:, 1], fn)
    np.add.at(N, F[:, 2], fn)
    lens = np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)
    return N / lens


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vs, fs, ss = [], [], []
    off = 0
    for V, F, S in parts:
        vs.append(V)
        fs.append(F + off)
        ss.append(S)
        off += len(V)
    V_all = np.concatenate(vs, axis=0)
    F_all = np.concatenate(fs, axis=0)
    S_all = np.concatenate(ss, axis=0)
    N_all = _compute_smooth_normals(V_all, F_all)
    return V_all, N_all, F_all, S_all


def build_hand_mesh(
    kind: str,
    *,
    elbow: np.ndarray,
    wrist: np.ndarray,
    side: str,
    height_m: float = 1.72,
    hand_turn_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a sculpted, watertight `fist` or `open` hand mesh in world rest-pose coordinates.

    Returns `(V, N, F, shade)` where `shade` is a per-vertex `[0.55..1.10]` warm gouache
    tonal multiplier (knuckle highlights, inter-finger AO, wrist-cuff transition).
    """
    side_sign = 1.0 if side == "l" else -1.0
    along, inward, fwd = wrist_frame(elbow, wrist, side_sign, hand_turn_deg=hand_turn_deg)
    sc = float(height_m) / 1.72
    # Fitted `r_wrist`/`l_wrist` sits near the palm heel; anchor the sculpted hand 4.4 cm proximal
    # so the wrist collar tucks right inside the sleeve cuff and the fingers/knuckles match the
    # baked hand's exact reach.
    wr = np.asarray(wrist, dtype=np.float64) - (0.044 * sc) * along

    def pt(a_m: float, in_m: float, fw_m: float) -> np.ndarray:
        return wr + (a_m * sc) * along + (in_m * sc) * inward + (fw_m * sc) * fwd

    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    if kind == "fist":
        # 1. Tapered wrist neck (starts 2.0 cm proximal to cut plane so cuff/bare forearm overlaps cleanly)
        parts.append(_capsule_mesh(
            pt(-0.020, 0.0, 0.0), pt(0.022, 0.0, 0.002),
            0.029 * sc, 0.030 * sc,
            segs=10, cap_rings=2, shade_a=0.82, shade_b=0.96, squash_in=0.78, inward_axis=inward,
        ))
        # 2. Sculpted metacarpal palm block (full natural adult hand volume)
        parts.append(_capsule_mesh(
            pt(0.016, -0.002, -0.018), pt(0.070, -0.002, -0.016),
            0.027 * sc, 0.027 * sc,
            segs=10, cap_rings=2, shade_a=0.96, shade_b=1.03, squash_in=0.74, inward_axis=inward,
        ))
        parts.append(_capsule_mesh(
            pt(0.016, -0.002, 0.017), pt(0.072, -0.001, 0.019),
            0.028 * sc, 0.028 * sc,
            segs=10, cap_rings=2, shade_a=0.98, shade_b=1.06, squash_in=0.74, inward_axis=inward,
        ))
        # 3. Four tightly curled fingers folded inward into the palm (index -> pinky)
        finger_z = (0.027, 0.010, -0.008, -0.024)
        finger_len = (0.048, 0.052, 0.048, 0.040)
        finger_rad = (0.0120, 0.0124, 0.0116, 0.0102)
        for zf, fl, fr in zip(finger_z, finger_len, finger_rad):
            knuckle = pt(0.068 + 0.004 * (zf > 0), -0.005, zf)
            mid_bend = pt(0.068 + fl * 0.64, 0.016, zf)
            tip_tuck = pt(0.052 + fl * 0.24, 0.027, zf)
            parts.append(_capsule_mesh(
                knuckle, mid_bend, fr * sc, fr * 0.94 * sc,
                segs=8, cap_rings=2, shade_a=1.07, shade_b=0.95,
            ))
            parts.append(_capsule_mesh(
                mid_bend, tip_tuck, fr * 0.94 * sc, fr * 0.84 * sc,
                segs=8, cap_rings=2, shade_a=0.92, shade_b=0.75,
            ))
        # 4. Thumb wrapped firmly across the front of the curled index & middle fingers
        t_base = pt(0.026, 0.009, 0.029)
        t_mid = pt(0.064, 0.022, 0.034)
        t_tip = pt(0.074, 0.029, 0.006)
        parts.append(_capsule_mesh(t_base, t_mid, 0.0148 * sc, 0.0130 * sc, segs=8, cap_rings=2, shade_a=0.96, shade_b=1.05))
        parts.append(_capsule_mesh(t_mid, t_tip, 0.0128 * sc, 0.0108 * sc, segs=8, cap_rings=2, shade_a=1.05, shade_b=0.94))

    elif kind == "open":
        # 1. Wrist overlap collar
        parts.append(_capsule_mesh(
            pt(-0.020, 0.0, 0.0), pt(0.022, 0.0, 0.0),
            0.029 * sc, 0.029 * sc,
            segs=10, cap_rings=2, shade_a=0.83, shade_b=0.96, squash_in=0.76, inward_axis=inward,
        ))
        # 2. Flattened palm
        parts.append(_capsule_mesh(
            pt(0.016, 0.0, -0.018), pt(0.078, 0.002, -0.020),
            0.023 * sc, 0.021 * sc,
            segs=10, cap_rings=2, shade_a=0.96, shade_b=1.02, squash_in=0.58, inward_axis=inward,
        ))
        parts.append(_capsule_mesh(
            pt(0.016, 0.0, 0.018), pt(0.082, 0.002, 0.020),
            0.024 * sc, 0.022 * sc,
            segs=10, cap_rings=2, shade_a=0.98, shade_b=1.05, squash_in=0.58, inward_axis=inward,
        ))
        # 3. Four gently curled hanging fingers (palm inward, fingers together)
        finger_specs = (
            (0.026, 0.080, 0.082, 0.0098),
            (0.009, 0.082, 0.090, 0.0102),
            (-0.009, 0.080, 0.082, 0.0096),
            (-0.025, 0.074, 0.066, 0.0084),
        )
        for zf, base_a, fl, fr in finger_specs:
            p0 = pt(base_a, 0.002, zf)
            p1 = pt(base_a + fl * 0.56, 0.011, zf)
            p2 = pt(base_a + fl, 0.026, zf * 0.96)
            parts.append(_capsule_mesh(p0, p1, fr * sc, fr * 0.88 * sc, segs=8, cap_rings=2, shade_a=1.04, shade_b=0.98))
            parts.append(_capsule_mesh(p1, p2, fr * 0.88 * sc, fr * 0.72 * sc, segs=8, cap_rings=2, shade_a=0.98, shade_b=0.90))
        # 4. Thumb forward and slightly inward
        t0 = pt(0.024, 0.009, 0.026)
        t1 = pt(0.066, 0.020, 0.044)
        t2 = pt(0.100, 0.026, 0.050)
        parts.append(_capsule_mesh(t0, t1, 0.0132 * sc, 0.0110 * sc, segs=8, cap_rings=2, shade_a=0.96, shade_b=1.05))
        parts.append(_capsule_mesh(t1, t2, 0.0110 * sc, 0.0090 * sc, segs=8, cap_rings=2, shade_a=1.05, shade_b=0.96))
    else:
        raise ValueError(f"Unknown modular hand kind '{kind}' (expected 'fist' or 'open')")

    return _merge_parts(parts)


def pack_hand_part_dict(
    kind: str,
    *,
    elbow: np.ndarray,
    wrist: np.ndarray,
    side: str,
    bone_index: int,
    height_m: float = 1.72,
    hand_turn_deg: float = 0.0,
) -> dict[str, Any]:
    """Serialize a compact sculpted hand mesh into JSON-ready arrays for `.rvdtm` / WebGL2 viewer."""
    V, N, F, S = build_hand_mesh(
        kind, elbow=elbow, wrist=wrist, side=side, height_m=height_m, hand_turn_deg=hand_turn_deg,
    )
    return {
        "kind": kind,
        "side": side,
        "bone": int(bone_index),
        "positions": [round(float(x), 5) for x in V.reshape(-1)],
        "normals": [round(float(x), 4) for x in N.reshape(-1)],
        "shade": [round(float(x), 3) for x in S.reshape(-1)],
        "indices": [int(x) for x in F.reshape(-1)],
    }
