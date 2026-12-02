"""Per-asset conservative cloth & hair masks and variable-bone cloth rigging (#11337 Tiers 1-2).

Zero cloth is added unless a character explicitly declares cloth/hair pieces via:
  1. explicit `cloth_config` argument,
  2. `<char_dir>/orbit/vdtm/cloth.json`,
  3. `"cloth"` key in `<char_dir>/character.json`, or
  4. `"cloth"` key in `<char_dir>/generation.json`.

Supported piece types:
  - `robe_skirt`: 4 cone-clamped skirt panel bones (`skirt_f/b/r/l`) under `pelvis`
  - `cape`: 3-link trailing cloak chain (`cape_upper -> cape_mid -> cape_lower`) under `spine2`
  - `tabard`: 2 front/back center strip bones (`tabard_f/b`) under `pelvis`
  - `sleeves`: 2 gravity-damped wide sleeve drape bones (`sleeve_r/l`) under `forearm_r/l`
  - `long_hair_hood`: 2-link hair/beard/hood bridge (`hair_upper -> hair_lower`) under `head`
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

CLOTH_PIECE_TYPES: tuple[str, ...] = (
    "robe_skirt",
    "cape",
    "tabard",
    "sleeves",
    "long_hair_hood",
)

MAX_VDTM_BONES = 32


def _smoothstep(edge0: np.ndarray | float, edge1: np.ndarray | float, x: np.ndarray | float) -> np.ndarray:
    e0 = np.asarray(edge0, dtype=np.float64)
    e1 = np.asarray(edge1, dtype=np.float64)
    arr = np.asarray(x, dtype=np.float64)
    denom = e1 - e0
    safe_denom = np.where(np.abs(denom) < 1e-8, 1.0, denom)
    t = np.where(np.abs(denom) < 1e-8, (arr >= e1).astype(np.float64), np.clip((arr - e0) / safe_denom, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12)) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-12)) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-12)) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    n = float(np.linalg.norm(q))
    return (q / max(n, 1e-12)).astype(np.float64)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _slerp_rot(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    t = max(0.0, min(1.0, float(t)))
    if t <= 1e-6:
        return R0.copy()
    if t >= 1.0 - 1e-6:
        return R1.copy()
    q0 = _mat_to_quat(R0)
    q1 = _mat_to_quat(R1)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1 = -q1
        d = -d
    if d > 0.9995:
        q = (1.0 - t) * q0 + t * q1
        q /= max(float(np.linalg.norm(q)), 1e-12)
        return _quat_to_mat(q)
    ang = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(ang)
    q = (math.sin((1.0 - t) * ang) / s) * q0 + (math.sin(t * ang) / s) * q1
    return _quat_to_mat(q)


def normalize_cloth_config(raw: Any) -> list[dict[str, Any]]:
    """Normalize shorthand cloth declarations into a validated list of `{type, ...}` dicts."""
    if not raw:
        return []
    items: list[dict[str, Any]] = []
    if isinstance(raw, str):
        for tok in raw.split(","):
            tok = tok.strip()
            if tok:
                items.append({"type": tok})
    elif isinstance(raw, (list, tuple)):
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                items.append({"type": entry.strip()})
            elif isinstance(entry, dict) and entry.get("type"):
                items.append(dict(entry))
    elif isinstance(raw, dict):
        if "pieces" in raw:
            return normalize_cloth_config(raw["pieces"])
        if "type" in raw:
            items.append(dict(raw))
        else:
            for k, v in raw.items():
                if not v:
                    continue
                if isinstance(v, dict):
                    spec = dict(v)
                    spec["type"] = k
                    items.append(spec)
                else:
                    items.append({"type": k})

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for spec in items:
        ptype = str(spec.get("type", "")).strip()
        if ptype not in CLOTH_PIECE_TYPES:
            raise ValueError(f"Unknown cloth piece type '{ptype}'; expected one of {CLOTH_PIECE_TYPES}")
        if ptype in seen:
            continue
        seen.add(ptype)
        clean = dict(spec)
        clean["type"] = ptype
        out.append(clean)
    return out


def load_cloth_config(char_dir: Path | None, override: Any = None) -> list[dict[str, Any]]:
    """Load conservative per-asset cloth config (empty list when nothing is declared)."""
    if override is not None:
        return normalize_cloth_config(override)
    if char_dir is None:
        return []
    cloth_json = char_dir / "orbit" / "vdtm" / "cloth.json"
    if cloth_json.is_file():
        return normalize_cloth_config(json.loads(cloth_json.read_text()))
    for fname in ("character.json", "generation.json"):
        p = char_dir / fname
        if p.is_file():
            try:
                doc = json.loads(p.read_text())
            except Exception:
                continue
            if isinstance(doc, dict) and doc.get("cloth"):
                return normalize_cloth_config(doc["cloth"])
    return []


@dataclass(frozen=True)
class ClothBoneSpec:
    name: str
    parent: int
    pivot: np.ndarray
    piece_type: str
    role: str
    cone_deg: float
    damping: float
    follow_gain: float


@dataclass
class ClothRig:
    """Resolved variable-bone skeleton & per-vertex cloth masks/looseness for one proxy mesh."""
    bone_names: tuple[str, ...]
    bone_parents: tuple[int, ...]
    rest_pivots: np.ndarray  # (n_bones, 3) float64
    cloth_bones: tuple[ClothBoneSpec, ...]
    pieces: tuple[dict[str, Any], ...]
    looseness: np.ndarray  # (n_verts,) float32 in [0, 1]
    piece_masks: dict[str, np.ndarray]  # piece_type -> (n_verts,) float32 in [0, 1]

    @property
    def has_cloth(self) -> bool:
        return len(self.cloth_bones) > 0


def _point_to_seg_dist(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = max(float(ab @ ab), 1e-8)
    t = np.clip(((P - a[None, :]) @ ab) / denom, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(P - proj, axis=1)


def _mesh_smooth_field(F: np.ndarray, n_v: int, field: np.ndarray, iters: int = 4, alpha: float = 0.55) -> np.ndarray:
    """Smooth a scalar vertex field over mesh connectivity (isolated vertices remain unchanged)."""
    if len(F) == 0 or iters <= 0:
        return field.astype(np.float64, copy=True)
    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sparse.coo_matrix((np.ones(len(e0), dtype=np.float64), (e0, e1)), shape=(n_v, n_v)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)
    S = sparse.diags(inv_deg) @ A
    has_nb = deg > 0.0
    x = field.astype(np.float64, copy=True)
    for _ in range(iters):
        avg = S @ x
        x = np.where(has_nb, (1.0 - alpha) * x + alpha * avg, x)
    return x


def build_cloth_rig(
    V: np.ndarray,
    F: np.ndarray,
    rest_joints: dict[str, np.ndarray],
    base_bone_names: tuple[str, ...],
    base_bone_parents: tuple[int, ...],
    base_rest_pivots: np.ndarray,
    base_bids: np.ndarray,
    base_bw: np.ndarray,
    pieces: list[dict[str, Any]],
    *,
    max_influences: int = 4,
) -> tuple[ClothRig, np.ndarray, np.ndarray]:
    """Extend a canonical 14-bone VDTM rig with declared cloth/hair pieces, computing conservative
    geometric masks, smooth per-vertex looseness, and cloth-aware top-K bone weights.

    Returns `(cloth_rig, bone_ids_NxK, bone_weights_NxK)`. When `pieces` is empty, returns the
    input 14-bone weights untouched.
    """
    n_v = len(V)
    n_base = len(base_bone_names)
    if not pieces or n_v == 0:
        empty = ClothRig(
            bone_names=base_bone_names,
            bone_parents=base_bone_parents,
            rest_pivots=base_rest_pivots.copy(),
            cloth_bones=(),
            pieces=(),
            looseness=np.zeros(n_v, dtype=np.float32),
            piece_masks={},
        )
        return empty, base_bids.copy(), base_bw.copy()

    rj = {k: np.asarray(v, dtype=np.float64) for k, v in rest_joints.items()}
    pelvis0 = 0.5 * (rj["r_hip"] + rj["l_hip"])
    shoulder_y = 0.5 * float(rj["r_shoulder"][1] + rj["l_shoulder"][1])
    shoulder_hw = 0.5 * abs(float(rj["l_shoulder"][0] - rj["r_shoulder"][0]))
    hip_hw = 0.5 * abs(float(rj["l_hip"][0] - rj["r_hip"][0]))
    pelvis_y = float(pelvis0[1])
    pelvis_x = float(pelvis0[0])
    pelvis_z = float(pelvis0[2])
    neck_y = float(rj["neck"][1])
    knee_y = 0.5 * float(rj["r_knee"][1] + rj["l_knee"][1])
    bot_y = float(V[:, 1].min())

    # Base bone indices
    b_idx = {name: i for i, name in enumerate(base_bone_names)}
    pelvis_bi = b_idx["pelvis"]
    spine2_bi = b_idx["spine2"]
    head_bi = b_idx["head"]
    uarm_r_bi, farm_r_bi = b_idx["upperarm_r"], b_idx["forearm_r"]
    uarm_l_bi, farm_l_bi = b_idx["upperarm_l"], b_idx["forearm_l"]

    # Dense base weights (n_v, n_base)
    W_base = np.zeros((n_v, n_base), dtype=np.float64)
    for k in range(base_bids.shape[1]):
        W_base[np.arange(n_v), np.clip(base_bids[:, k], 0, n_base - 1)] += base_bw[:, k]

    arm_weight = W_base[:, uarm_r_bi] + W_base[:, farm_r_bi] + W_base[:, uarm_l_bi] + W_base[:, farm_l_bi]
    d_farm_r = _point_to_seg_dist(V, rj["r_elbow"], rj["r_wrist"])
    d_farm_l = _point_to_seg_dist(V, rj["l_elbow"], rj["l_wrist"])
    d_uarm_r = _point_to_seg_dist(V, rj["r_shoulder"], rj["r_elbow"])
    d_uarm_l = _point_to_seg_dist(V, rj["l_shoulder"], rj["l_elbow"])
    d_forearm = np.minimum(d_farm_r, d_farm_l)
    d_arm = np.minimum(d_forearm, np.minimum(d_uarm_r, d_uarm_l))
    # Smooth arm-ownership fades (never a hard binary cutoff that shears across a single edge)
    not_arm_soft = (1.0 - _smoothstep(0.18, 0.42, arm_weight)) * _smoothstep(0.055, 0.125, d_forearm)
    not_arm_upper = not_arm_soft * _smoothstep(0.055, 0.115, d_arm)

    bone_names = list(base_bone_names)
    bone_parents = list(base_bone_parents)
    rest_pivots = [base_rest_pivots[i].copy() for i in range(n_base)]
    cloth_bones: list[ClothBoneSpec] = []

    def add_bone(name: str, parent: int, pivot: np.ndarray, piece_type: str, role: str,
                 cone_deg: float, damping: float, follow_gain: float) -> int:
        if len(bone_names) >= MAX_VDTM_BONES:
            raise ValueError(f"Cloth rig exceeded MAX_VDTM_BONES ({MAX_VDTM_BONES})")
        idx = len(bone_names)
        bone_names.append(name)
        bone_parents.append(parent)
        rest_pivots.append(np.asarray(pivot, dtype=np.float64))
        cloth_bones.append(ClothBoneSpec(
            name=name, parent=parent, pivot=np.asarray(pivot, dtype=np.float64),
            piece_type=piece_type, role=role, cone_deg=cone_deg,
            damping=damping, follow_gain=follow_gain,
        ))
        return idx

    # Register bones for every declared piece
    piece_bone_ids: dict[str, dict[str, int]] = {}
    piece_specs: dict[str, dict[str, Any]] = {}
    for spec in pieces:
        ptype = spec["type"]
        piece_specs[ptype] = spec
        damping = float(spec.get("damping", 0.45))
        if ptype == "cape":
            cone = float(spec.get("cone_deg", 12.0))
            gain = float(spec.get("follow_gain", 0.42))
            back_z = pelvis_z - float(spec.get("back_offset", 0.04))
            cu = add_bone("cape_upper", spine2_bi, [pelvis_x, shoulder_y - 0.04, back_z], ptype, "cape_upper", cone * 0.30, damping * 0.7, gain)
            cm = add_bone("cape_mid", cu, [pelvis_x, pelvis_y + 0.04, back_z - 0.03], ptype, "cape_mid", cone * 0.50, damping, gain)
            cl = add_bone("cape_lower", cm, [pelvis_x, knee_y, back_z - 0.06], ptype, "cape_lower", cone * 0.70, min(0.85, damping * 1.15), gain)
            piece_bone_ids[ptype] = {"upper": cu, "mid": cm, "lower": cl}
        elif ptype == "robe_skirt":
            cone = float(spec.get("cone_deg", 9.0))
            gain = float(spec.get("follow_gain", 0.35))
            wy = pelvis_y + float(spec.get("waist_offset", 0.06))
            sf = add_bone("skirt_f", pelvis_bi, [pelvis_x, wy, pelvis_z + 0.02], ptype, "skirt_f", cone, damping, gain)
            sb = add_bone("skirt_b", pelvis_bi, [pelvis_x, wy, pelvis_z - 0.02], ptype, "skirt_b", cone * 0.85, damping, gain * 0.85)
            sr = add_bone("skirt_r", pelvis_bi, [pelvis_x - 0.02, wy, pelvis_z], ptype, "skirt_r", cone * 0.45, damping, gain * 0.45)
            sl = add_bone("skirt_l", pelvis_bi, [pelvis_x + 0.02, wy, pelvis_z], ptype, "skirt_l", cone * 0.45, damping, gain * 0.45)
            piece_bone_ids[ptype] = {"f": sf, "b": sb, "r": sr, "l": sl}
        elif ptype == "tabard":
            cone = float(spec.get("cone_deg", 16.0))
            gain = float(spec.get("follow_gain", 0.50))
            wy = pelvis_y + float(spec.get("waist_offset", 0.02))
            tf = add_bone("tabard_f", pelvis_bi, [pelvis_x, wy, pelvis_z + 0.04], ptype, "tabard_f", cone, damping, gain)
            tb = add_bone("tabard_b", pelvis_bi, [pelvis_x, wy, pelvis_z - 0.04], ptype, "tabard_b", cone * 0.85, damping, gain * 0.85)
            piece_bone_ids[ptype] = {"f": tf, "b": tb}
        elif ptype == "sleeves":
            cone = float(spec.get("cone_deg", 18.0))
            gain = float(spec.get("follow_gain", 0.45))
            sr = add_bone("sleeve_r", farm_r_bi, 0.5 * (rj["r_elbow"] + rj["r_wrist"]), ptype, "sleeve_r", cone, damping, gain)
            sl = add_bone("sleeve_l", farm_l_bi, 0.5 * (rj["l_elbow"] + rj["l_wrist"]), ptype, "sleeve_l", cone, damping, gain)
            piece_bone_ids[ptype] = {"r": sr, "l": sl}
        elif ptype == "long_hair_hood":
            cone = float(spec.get("cone_deg", 16.0))
            gain = float(spec.get("follow_gain", 0.55))
            hu = add_bone("hair_upper", head_bi, [pelvis_x, neck_y + 0.01, pelvis_z], ptype, "hair_upper", cone * 0.7, damping * 0.8, gain)
            hl = add_bone("hair_lower", hu, [pelvis_x, shoulder_y - 0.05, pelvis_z], ptype, "hair_lower", cone, damping, gain * 0.5)
            piece_bone_ids[ptype] = {"upper": hu, "lower": hl}

    n_total = len(bone_names)
    looseness = np.zeros(n_v, dtype=np.float64)
    piece_masks: dict[str, np.ndarray] = {}
    # Partition cloth ownership cleanly so overlapping cloth pieces (e.g. cape + robe_skirt)
    # sum to m_total <= 1 with ZERO base-skeleton (shin/thigh) weight leaking into seams.
    W_cloth_accum = np.zeros((n_v, n_total), dtype=np.float64)
    claimed = np.zeros(n_v, dtype=np.float64)

    def _claim_piece(desired_m: np.ndarray, W_piece: np.ndarray, loose_scale: np.ndarray) -> np.ndarray:
        nonlocal claimed, looseness, W_cloth_accum
        eff_m = np.minimum(np.clip(desired_m, 0.0, 1.0), np.maximum(0.0, 1.0 - claimed))
        W_cloth_accum += eff_m[:, None] * W_piece
        claimed = np.clip(claimed + eff_m, 0.0, 1.0)
        looseness = np.maximum(looseness, eff_m * loose_scale)
        return eff_m

    # 1. Cape (evaluated first so trailing cloak behind back claims its sheet cleanly,
    # while staying off the arms/wide sleeves via smooth arm & lateral fades)
    if "cape" in piece_specs:
        spec = piece_specs["cape"]
        ids = piece_bone_ids["cape"]
        top_y = shoulder_y + float(spec.get("top_offset", 0.05))
        back_off = float(spec.get("back_offset", 0.115))
        # Smoothly stay behind back plane (slightly deeper below waist so closed robe sides stay on skirt)
        z_back = np.where(V[:, 1] >= pelvis_y, pelvis_z - back_off, pelvis_z - (back_off + 0.035))
        behind = _smoothstep(z_back + 0.05, z_back - 0.04, V[:, 2])
        # Lateral envelope: bounded near shoulders up high, widening smoothly down toward the cape hem
        t_drop_cape = np.clip((top_y - V[:, 1]) / max(top_y - bot_y, 0.25), 0.0, 1.0)
        max_hw = shoulder_hw * (1.20 + 0.90 * t_drop_cape)
        in_width = 1.0 - _smoothstep(max_hw * 0.80, max_hw * 1.25, np.abs(V[:, 0] - pelvis_x))
        top_fade = _smoothstep(top_y + 0.02, top_y - 0.12, V[:, 1])
        raw_m = behind * in_width * top_fade * not_arm_upper
        # Smooth across mesh connectivity so thin two-sided cape sheets move together, then re-apply soft fades
        m = _mesh_smooth_field(F, n_v, raw_m, iters=5, alpha=0.55)
        m = m * top_fade * (1.0 - _smoothstep(0.28, 0.55, arm_weight)) * _smoothstep(0.045, 0.105, d_forearm)
        m = np.clip(m, 0.0, 1.0)

        W_cape = np.zeros((n_v, n_total), dtype=np.float64)
        w_s2 = 1.0 - _smoothstep(0.02, 0.28, t_drop_cape)
        w_cu = _smoothstep(0.02, 0.28, t_drop_cape) * (1.0 - _smoothstep(0.32, 0.60, t_drop_cape))
        w_cm = _smoothstep(0.32, 0.60, t_drop_cape) * (1.0 - _smoothstep(0.64, 0.92, t_drop_cape))
        w_cl = _smoothstep(0.64, 0.92, t_drop_cape)
        W_cape[:, spine2_bi] = w_s2
        W_cape[:, ids["upper"]] = w_cu
        W_cape[:, ids["mid"]] = w_cm
        W_cape[:, ids["lower"]] = w_cl
        W_cape /= np.maximum(W_cape.sum(axis=1, keepdims=True), 1e-8)

        eff_cape = _claim_piece(m, W_cape, t_drop_cape)
        piece_masks["cape"] = eff_cape.astype(np.float32)

    # 2. Robe skirt (closed or semi-closed lower robe below waist, decoupled from opposing leg split!
    # Optional `hem_y` > 0 fades the skirt off above exposed boots/ankles for knee/calf-length robes.)
    if "robe_skirt" in piece_specs:
        spec = piece_specs["robe_skirt"]
        ids = piece_bone_ids["robe_skirt"]
        waist_y = pelvis_y + float(spec.get("waist_offset", 0.06))
        hem_y = float(spec.get("hem_y", 0.0))
        below = _smoothstep(waist_y + 0.05, waist_y - 0.10, V[:, 1])
        above_hem = _smoothstep(hem_y - 0.04, hem_y + 0.16, V[:, 1]) if hem_y > 1e-4 else np.ones(n_v, dtype=np.float64)
        # Smoothly exclude arms/hands near waist height without hard edges
        arm_near_waist = np.where(V[:, 1] > pelvis_y - 0.12, not_arm_upper, not_arm_soft)
        raw_m = below * above_hem * arm_near_waist
        m = _mesh_smooth_field(F, n_v, raw_m, iters=4, alpha=0.50)
        m = np.clip(m * _smoothstep(waist_y + 0.08, waist_y - 0.04, V[:, 1]) * above_hem * (1.0 - _smoothstep(0.32, 0.58, arm_weight)), 0.0, 1.0)

        t_drop = np.clip((waist_y - V[:, 1]) / max(waist_y - max(bot_y, hem_y), 0.25), 0.0, 1.0)
        panel_t = _smoothstep(0.08, 0.42, t_drop)

        dx = V[:, 0] - pelvis_x
        dz = V[:, 2] - pelvis_z
        ang = np.arctan2(dx, dz)
        ca = np.cos(ang)
        sa = np.sin(ang)
        wf = np.maximum(0.0, ca) ** 2
        wb = np.maximum(0.0, -ca) ** 2
        wl = np.maximum(0.0, sa) ** 2
        wr = np.maximum(0.0, -sa) ** 2

        W_sk = np.zeros((n_v, n_total), dtype=np.float64)
        W_sk[:, pelvis_bi] = 1.0 - panel_t
        W_sk[:, ids["f"]] = panel_t * wf
        W_sk[:, ids["b"]] = panel_t * wb
        W_sk[:, ids["l"]] = panel_t * wl
        W_sk[:, ids["r"]] = panel_t * wr
        W_sk /= np.maximum(W_sk.sum(axis=1, keepdims=True), 1e-8)

        eff_sk = _claim_piece(m, W_sk, t_drop)
        piece_masks["robe_skirt"] = eff_sk.astype(np.float32)

    # 3. Tabard (center front/back hanging cloth panel between exposed walking legs;
    # leaves thighs, shins, and boots free to stride!)
    if "tabard" in piece_specs and "robe_skirt" not in piece_specs:
        spec = piece_specs["tabard"]
        ids = piece_bone_ids["tabard"]
        waist_y = pelvis_y + float(spec.get("waist_offset", 0.02))
        ankle_y = 0.5 * float(rj["r_ankle"][1] + rj["l_ankle"][1])
        half_w = hip_hw * float(spec.get("width_mult", 0.85))
        # Stay between/outside the leg capsules so shins & boots never freeze or split lengthwise
        d_thigh_r = _point_to_seg_dist(V, rj["r_hip"], rj["r_knee"])
        d_thigh_l = _point_to_seg_dist(V, rj["l_hip"], rj["l_knee"])
        d_shin_r = _point_to_seg_dist(V, rj["r_knee"], rj["r_ankle"])
        d_shin_l = _point_to_seg_dist(V, rj["l_knee"], rj["l_ankle"])
        d_leg = np.minimum(np.minimum(d_thigh_r, d_thigh_l), np.minimum(d_shin_r, d_shin_l))
        # Vertices strictly between the two legs (|x| < hip_hw * 0.6) or far off the leg capsules
        in_strip = 1.0 - _smoothstep(half_w * 0.55, half_w * 1.05, np.abs(V[:, 0] - pelvis_x))
        off_legs = _smoothstep(0.055, 0.115, d_leg)
        above_boots = _smoothstep(ankle_y + 0.04, ankle_y + 0.22, V[:, 1])
        below = _smoothstep(waist_y + 0.03, waist_y - 0.10, V[:, 1])
        m = below * above_boots * np.maximum(in_strip * _smoothstep(0.04, 0.09, d_leg), off_legs * in_strip) * not_arm_soft
        m = _mesh_smooth_field(F, n_v, m, iters=3, alpha=0.45)
        m = np.clip(m * _smoothstep(waist_y + 0.05, waist_y - 0.04, V[:, 1]) * above_boots * _smoothstep(0.04, 0.095, d_leg), 0.0, 1.0)

        t_drop = np.clip((waist_y - V[:, 1]) / max(waist_y - (ankle_y + 0.10), 0.25), 0.0, 1.0)
        panel_t = _smoothstep(0.06, 0.35, t_drop)

        is_front = _smoothstep(-0.025, 0.025, V[:, 2] - pelvis_z)
        W_tb = np.zeros((n_v, n_total), dtype=np.float64)
        W_tb[:, pelvis_bi] = 1.0 - panel_t
        W_tb[:, ids["f"]] = panel_t * is_front
        W_tb[:, ids["b"]] = panel_t * (1.0 - is_front)
        W_tb /= np.maximum(W_tb.sum(axis=1, keepdims=True), 1e-8)

        eff_tb = _claim_piece(m, W_tb, t_drop)
        piece_masks["tabard"] = eff_tb.astype(np.float32)

    # 4. Wide hanging sleeves (draped bell-sleeve cloth hanging beneath upperarm/elbow/forearm)
    if "sleeves" in piece_specs:
        spec = piece_specs["sleeves"]
        ids = piece_bone_ids["sleeves"]
        drop_off = float(spec.get("drop_offset", 0.01))
        m_sl = np.zeros(n_v, dtype=np.float64)
        for side, uarm_bi, farm_bi, s_j, e_j, w_j in [
            ("r", uarm_r_bi, farm_r_bi, rj["r_shoulder"], rj["r_elbow"], rj["r_wrist"]),
            ("l", uarm_l_bi, farm_l_bi, rj["l_shoulder"], rj["l_elbow"], rj["l_wrist"]),
        ]:
            # Height of nearest point on the 2-segment arm chain (shoulder -> elbow -> wrist)
            ab1 = e_j - s_j
            t1 = np.clip(((V - s_j[None, :]) @ ab1) / max(float(ab1 @ ab1), 1e-8), 0.0, 1.0)
            p1 = s_j[None, :] + t1[:, None] * ab1[None, :]
            d1 = np.linalg.norm(V - p1, axis=1)
            ab2 = w_j - e_j
            t2 = np.clip(((V - e_j[None, :]) @ ab2) / max(float(ab2 @ ab2), 1e-8), 0.0, 1.0)
            p2 = e_j[None, :] + t2[:, None] * ab2[None, :]
            d2 = np.linalg.norm(V - p2, axis=1)
            axis_y = np.where(d2 <= d1, p2[:, 1], p1[:, 1])
            d_seg = np.minimum(d1, d2)

            side_arm_w = W_base[:, uarm_bi] + W_base[:, farm_bi]
            below_arm = _smoothstep(axis_y - drop_off, axis_y - drop_off - 0.09, V[:, 1])
            # Include wide hanging sleeve region under the arm (staying off the hand tip)
            near_hand = np.linalg.norm(V - w_j[None, :], axis=1) < 0.065
            ms = below_arm * _smoothstep(0.16, 0.42, side_arm_w) * (1.0 - _smoothstep(0.18, 0.30, d_seg))
            ms = np.where(near_hand, 0.0, ms)
            ms = _mesh_smooth_field(F, n_v, ms, iters=3, alpha=0.45)
            ms = np.clip(ms * _smoothstep(axis_y + 0.02, axis_y - 0.05, V[:, 1]), 0.0, 1.0)

            W_s = np.zeros((n_v, n_total), dtype=np.float64)
            t_hang = np.clip((axis_y - V[:, 1]) / 0.25, 0.0, 1.0)
            W_s[:, ids[side]] = 1.0
            eff_s = _claim_piece(ms, W_s, t_hang)
            m_sl = np.maximum(m_sl, eff_s)
        piece_masks["sleeves"] = m_sl.astype(np.float32)

    # 5. Long hair / beard / hood cowl smoothly bridging neck line
    if "long_hair_hood" in piece_specs:
        spec = piece_specs["long_hair_hood"]
        ids = piece_bone_ids["long_hair_hood"]
        below_m = float(spec.get("below_neck_m", 0.22))
        y_top = neck_y + 0.03
        y_bot = neck_y - below_m
        in_y = _smoothstep(y_top + 0.03, y_top - 0.03, V[:, 1]) * _smoothstep(y_bot - 0.04, y_bot + 0.04, V[:, 1])
        # Smooth front beard and back long hair/hood envelopes away from shoulder joints
        dx_abs = np.abs(V[:, 0] - pelvis_x)
        front_beard = _smoothstep(pelvis_z + 0.06, pelvis_z + 0.12, V[:, 2]) * (1.0 - _smoothstep(0.06, 0.13, dx_abs))
        back_hair = _smoothstep(pelvis_z - 0.05, pelvis_z - 0.11, V[:, 2]) * (1.0 - _smoothstep(0.08, 0.15, dx_abs))
        raw_m = in_y * np.maximum(front_beard, back_hair) * (1.0 - _smoothstep(0.06, 0.20, arm_weight))
        m = _mesh_smooth_field(F, n_v, raw_m, iters=3, alpha=0.45)
        m = np.clip(m * in_y * (1.0 - _smoothstep(0.10, 0.24, arm_weight)), 0.0, 1.0)

        t_drop = np.clip((y_top - V[:, 1]) / max(y_top - y_bot, 0.12), 0.0, 1.0)
        W_h = np.zeros((n_v, n_total), dtype=np.float64)
        w_hd = 1.0 - _smoothstep(0.05, 0.42, t_drop)
        w_hu = _smoothstep(0.05, 0.42, t_drop) * (1.0 - _smoothstep(0.45, 0.80, t_drop))
        w_hl = _smoothstep(0.45, 0.80, t_drop) * (1.0 - _smoothstep(0.80, 1.00, t_drop))
        w_s2 = _smoothstep(0.80, 1.00, t_drop)
        W_h[:, head_bi] = w_hd
        W_h[:, ids["upper"]] = w_hu
        W_h[:, ids["lower"]] = w_hl
        W_h[:, spine2_bi] = w_s2
        W_h /= np.maximum(W_h.sum(axis=1, keepdims=True), 1e-8)

        eff_h = _claim_piece(m, W_h, t_drop * 0.65)
        piece_masks["long_hair_hood"] = eff_h.astype(np.float32)

    # Combine remaining base skeleton weight (1 - claimed) with partitioned cloth weights
    W = np.zeros((n_v, n_total), dtype=np.float64)
    W[:, :n_base] = (1.0 - claimed)[:, None] * W_base
    W += W_cloth_accum

    # Final normalization & capped C0 top-K extraction
    W = np.clip(W, 0.0, None)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)
    k_eff = min(max_influences, n_total)
    sorted_idx = np.argsort(-W, axis=1)
    order = sorted_idx[:, :k_eff]
    top_w = np.take_along_axis(W, order, axis=1)
    if n_total > k_eff:
        w_next = np.minimum(W[np.arange(n_v), sorted_idx[:, k_eff]], 0.07)
        hinged = np.maximum(0.0, top_w - w_next[:, None])
        has_pos = hinged.sum(axis=1) > 1e-8
        top_w = np.where(has_pos[:, None], hinged, top_w)
    top_w = np.where(top_w > 0.01, top_w, 0.0)
    top_w /= np.maximum(top_w.sum(axis=1, keepdims=True), 1e-8)

    rig = ClothRig(
        bone_names=tuple(bone_names),
        bone_parents=tuple(bone_parents),
        rest_pivots=np.stack(rest_pivots, axis=0),
        cloth_bones=tuple(cloth_bones),
        pieces=tuple(pieces),
        looseness=np.clip(looseness, 0.0, 1.0).astype(np.float32),
        piece_masks=piece_masks,
    )
    return rig, order.astype(np.int32), top_w.astype(np.float32)


def extend_bone_transforms_with_cloth(
    R_body: np.ndarray,
    t_body: np.ndarray,
    cloth_rig: ClothRig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cone-clamped cloth bone transforms `(R_all, t_all)` for one posed frame.

    Every cloth bone stays locked to its parent's live pivot and rotates within its safe cone
    (front skirt strictly forward ahead of advancing thighs, back skirt & cape strictly backward,
    hair/hood smoothly bridging head to spine2).
    """
    n_base = len(R_body)
    if not cloth_rig.has_cloth:
        return R_body, t_body
    n_total = len(cloth_rig.bone_names)
    R_all = np.empty((n_total, 3, 3), dtype=np.float64)
    t_all = np.empty((n_total, 3), dtype=np.float64)
    R_all[:n_base] = R_body
    t_all[:n_base] = t_body

    # Extract pelvis-local leg swing angles (down vector (0,-1,0) rotated in pelvis space)
    R_pelvis = R_body[0]
    R_spine2 = R_body[2]
    R_head = R_body[3]
    down = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    def _thigh_fwd_rad(thigh_bi: int) -> float:
        R_rel = R_pelvis.T @ R_body[thigh_bi]
        v = R_rel @ down
        return math.atan2(float(v[2]), max(-float(v[1]), 1e-4))

    fwd_r = _thigh_fwd_rad(8)   # thigh_r
    fwd_l = _thigh_fwd_rad(11)  # thigh_l
    max_fwd = max(0.0, fwd_r, fwd_l)
    max_back = max(0.0, -fwd_r, -fwd_l)
    stride_amp = max(max_fwd, max_back)

    # Spine forward lean relative to pelvis (positive = leaning forward toward +Z)
    R_sp_rel = R_pelvis.T @ R_spine2
    up_sp = R_sp_rel @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    torso_fwd_lean = math.atan2(float(up_sp[2]), max(float(up_sp[1]), 1e-4))

    # Evaluate each cloth bone in topological parent order (all indices >= n_base)
    for offset, cb in enumerate(cloth_rig.cloth_bones):
        bi = n_base + offset
        par = cb.parent
        p_rest = cloth_rig.rest_pivots[bi]
        p_live = R_all[par] @ p_rest + t_all[par]
        cone_rad = math.radians(max(0.0, cb.cone_deg))
        gain = cb.follow_gain

        if cb.role in ("skirt_f", "tabard_f"):
            # Strictly forward (+Z = negative X rotation on downward vector) ahead of advancing leg
            ang = min(cone_rad, max(0.0, max_fwd * gain + 0.02 * stride_amp))
            R_b = R_all[par] @ _rot_x(-ang)
        elif cb.role in ("skirt_b", "tabard_b"):
            # Strictly backward (-Z = positive X rotation) accommodating trailing leg
            ang = min(cone_rad, max(0.0, max_back * gain + 0.02 * stride_amp))
            R_b = R_all[par] @ _rot_x(+ang)
        elif cb.role == "skirt_l":
            # Gentle outward left flare + shared stride pitch so skirt sides never shear against front/back
            net_pitch = max(-cone_rad * 0.65, min(cone_rad * 0.65, 0.42 * (max_back - max_fwd) * gain))
            out_ang = min(cone_rad, max(0.0, 0.16 * stride_amp * gain))
            R_b = R_all[par] @ _rot_x(net_pitch) @ _rot_z(+out_ang)
        elif cb.role == "skirt_r":
            net_pitch = max(-cone_rad * 0.65, min(cone_rad * 0.65, 0.42 * (max_back - max_fwd) * gain))
            out_ang = min(cone_rad, max(0.0, 0.16 * stride_amp * gain))
            R_b = R_all[par] @ _rot_x(net_pitch) @ _rot_z(-out_ang)
        elif cb.role == "cape_upper":
            # Blend smoothly between spine2 and pelvis so shoulder twist eases gently down the cape
            R_base_c = _slerp_rot(R_pelvis, R_spine2, 0.62)
            flare = min(cone_rad, max(0.0, 0.14 * max(0.0, torso_fwd_lean) + 0.10 * stride_amp) * gain)
            R_b = R_base_c @ _rot_x(+flare)
        elif cb.role == "cape_mid":
            # Relax torso twist further toward pelvis yaw so lower cape stays coherent with a closed robe
            R_base_c = _slerp_rot(R_pelvis, R_spine2, 0.30)
            flare = min(cone_rad, max(0.0, 0.20 * max(0.0, torso_fwd_lean) + 0.16 * stride_amp) * gain)
            R_b = R_base_c @ _rot_x(+flare)
        elif cb.role == "cape_lower":
            R_base_c = _slerp_rot(R_pelvis, R_spine2, 0.10)
            flare = min(cone_rad, max(0.0, 0.22 * max(0.0, torso_fwd_lean) + 0.20 * stride_amp) * gain)
            R_b = R_base_c @ _rot_x(+flare)
        elif cb.role in ("sleeve_r", "sleeve_l"):
            # Blend wide hanging sleeve gently from forearm toward gravity/spine2 within safe cone
            R_b = _slerp_rot(R_all[par], R_spine2, min(0.30, gain * 0.55))
        elif cb.role == "hair_upper":
            R_b = _slerp_rot(R_spine2, R_head, 0.65)
        elif cb.role == "hair_lower":
            R_b = _slerp_rot(R_spine2, R_head, 0.30)
        else:
            R_b = R_all[par].copy()

        R_all[bi] = R_b
        t_all[bi] = p_live - R_b @ p_rest

    return R_all, t_all


def smooth_cloth_clip_transforms(
    R_frames: np.ndarray,
    t_frames: np.ndarray,
    cloth_rig: ClothRig,
    *,
    looping: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply lightweight damped temporal follow-through to cloth bones across a clip sequence.

    Operates on each cloth bone's parent-local rotation so attachment pivots stay exact and
    looping clips wrap cleanly across frame 0.
    """
    if not cloth_rig.has_cloth or R_frames.shape[0] <= 1:
        return R_frames, t_frames
    nf, n_total = R_frames.shape[0], R_frames.shape[1]
    n_base = n_total - len(cloth_rig.cloth_bones)
    R_out = R_frames.copy()
    t_out = t_frames.copy()

    # Smooth each cloth bone in topological parent order
    passes = 2 if looping else 1
    for offset, cb in enumerate(cloth_rig.cloth_bones):
        bi = n_base + offset
        par = cb.parent
        # Target parent-local rotation per frame from static cone-clamped envelope
        R_loc_tgt = [R_out[fi, par].T @ R_out[fi, bi] for fi in range(nf)]
        alpha = max(0.25, min(1.0, 1.0 - cb.damping * 0.65))
        state = R_loc_tgt[0].copy()
        smoothed = [None] * nf
        for _ in range(passes):
            for fi in range(nf):
                state = _slerp_rot(state, R_loc_tgt[fi], alpha)
                smoothed[fi] = state.copy()
        p_rest = cloth_rig.rest_pivots[bi]
        for fi in range(nf):
            p_live = R_out[fi, par] @ p_rest + t_out[fi, par]
            R_w = R_out[fi, par] @ smoothed[fi]
            R_out[fi, bi] = R_w
            t_out[fi, bi] = p_live - R_w @ p_rest

    return R_out, t_out
