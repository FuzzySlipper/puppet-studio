"""Modular hand-slot partitioning, skin-tone sampling, and parametric anatomically-sculpted hand parts.

Splits a humanoid VDTM proxy mesh cleanly at each wrist plane into `hand_r` and `hand_l`
submesh ranges (mirroring the `body`/`head` collar split), samples the character's own
painted skin tone from the calibrated front cutout, and mounts anatomically sculpted
Catmull-Clark parametric hands (`fist` and `open`, baked from `asset-pipeline/tools/parametric-hands`
with palm creases, knuckle folds, and fingernails) in the exact wrist frame of `forearm_r`/`forearm_l`.

Because `hand_r`, `hand_l`, `fist_r`, `fist_l`, `open_r`, and `open_l` live as material slots
on the single skinned `.vdtm.glb`, switching either hand between open and closed fist is a 0-ms
`UpdateAnimatedMeshMaterials` swap with zero extra bones, zero extra draw instances, and
automatic skin/glove tinting.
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
    wrist_margin_m: float = -0.070,
    max_radius_m: float = 0.115,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Classify triangles distal to `r_wrist` / `l_wrist` into `(hand_r_mask, hand_l_mask)`.

    `wrist_margin_m = -0.056` places the cut cleanly at the wrist/sleeve-cuff plane (proximal
    to the fitted palm-heel wrist landmark) so no jagged back-of-hand skin lip remains when
    hands are swapped. Only triangles predominantly skinned to `forearm_r`/`forearm_l` and
    within `max_radius_m` of the forearm axis are included, so nearby hips/thighs are untouched.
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
            m = (along >= 0.005) & (along <= 0.13) & (rad <= 0.085) & (w_b >= 0.55)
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
            lo, hi = float(np.percentile(lum, 50)), float(np.percentile(lum, 92))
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mount an anatomically-sculpted parametric `fist` or `open` hand mesh in world rest-pose coordinates.

    Canonical `parametric-hands` local coordinates:
      - Origin at wrist center
      - `+Y` toward fingertips
      - `+Z` toward back of hand / nails (`-Z` toward palm)
      - Right hand: `-X` is thumb edge, `+X` is little finger
      - Left hand:  `+X` is thumb edge, `-X` is little finger

    Mapping into our character's `(along, inward, forward)` wrist frame:
      - `eX = -forward` (right) or `+forward` (left)
      - `eY = +along`
      - `eZ = -inward` (nails face outward away from body; palm faces inward)
    Both hands have `det([eX, eY, eZ]) == +1` (exact right-handed rigid rotation, preserving winding).

    Returns `(V, N, F, rgb_mul, mat_ids)` where:
      - `V`: `(nv, 3)` float64 world positions
      - `N`: `(nv, 3)` float64 unit world normals
      - `F`: `(nf, 3)` int32 triangle indices
      - `rgb_mul`: `(nv, 3)` float32 multiplicative crease/warmth/nail vertex colors
      - `mat_ids`: `(nv,)` uint8 (`0=skin`, `1=nail`, `2=free_edge`, `3=palm`)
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
    sc = (float(height_m) / 1.72) * 1.04

    # Right-handed rotation columns [eX, eY, eZ]:
    # Right hand (-X thumb -> +fwd => eX = -fwd); Left hand (+X thumb -> +fwd => eX = +fwd)
    eX = fwd if side == "l" else -fwd
    eY = along
    eZ = -inward
    R = np.stack([eX, eY, eZ], axis=1)  # (3, 3)

    # Anchor wrist base 6.6 cm proximal to fitted `r_wrist`/`l_wrist` and extend the bottom wrist
    # ring 1.8 cm further inside the sleeve/forearm cuff (`wrist_margin_m = -0.070`) so the cut
    # edge tucks invisibly behind the cuff with zero jagged skin triangles protruding.
    origin = np.asarray(wrist, dtype=np.float64) - (0.066 * sc) * along

    V_adj = V_loc.copy()
    wrist_ring = V_adj[:, 1] < 0.014
    t_wr = 1.0 - np.clip(V_adj[wrist_ring, 1] / 0.014, 0.0, 1.0)
    V_adj[wrist_ring, 1] -= 0.018 * t_wr
    # Gently narrow the tucked wrist end slightly so it nests cleanly inside cuffs/sleeves
    V_adj[wrist_ring, 0] *= (1.0 - 0.10 * t_wr)
    V_adj[wrist_ring, 2] *= (1.0 - 0.08 * t_wr)

    V_world = (V_adj * sc) @ R.T + origin[None, :]
    N_world = N_loc @ R.T
    N_world = N_world / np.maximum(np.linalg.norm(N_world, axis=1, keepdims=True), 1e-8)
    return V_world, N_world, F, rgb_mul, mat_ids


def pack_hand_parts_binary(
    parts_spec: list[tuple[str, str, int]],
    *,
    rest_joints: dict[str, Any],
    height_m: float = 1.72,
    hand_turn_deg: float = 0.0,
) -> tuple[bytes, dict[str, Any]]:
    """Pack multiple posed parametric hands into one compact binary blob + byte-offset table for `.rvdtm`.

    Each part's vertex buffer uses 28 bytes/vert:
      - `pos`:   3 x float32 (12 B)
      - `norm`:  3 x float32 (12 B)
      - `rgb`:   3 x uint8   (3 B, normalized `rgb_mul / 1.5` so `[0..1.5]` fits in `[0..255]`)
      - `mat`:   1 x uint8   (1 B, `0=skin`, `1=nail`, `2=free_edge`, `3=palm`)
    Followed by `u16` triangle indices (`index_count * 2` B).
    """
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
