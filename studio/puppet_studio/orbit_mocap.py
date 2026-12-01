"""Generic glTF 2.0 / GLB & JSON humanoid mocap loader for orbit 2.5D puppets (`orbit_mocap.py`).

Reads standard humanoid bone tracks (Mixamo, UE5/MetaHuman, Unity/Biped, or plain JSON)
directly in pure Python + NumPy without Blender or external runtime dependencies, then
retargets them by bone direction onto a puppet's exact rest proportions (`joints_m`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np

from .orbit import ORBIT_PARTS, bone_local_frame, part_anchors_3d

_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# Canonical joint alias patterns (lowercased, punctuation-stripped substring/suffix matching).
# Ordered from most specific to most general; facial/finger/twist/ik bones are pre-filtered out.
_IGNORE_TOKENS = (
    "finger", "thumb", "index", "middle", "ring", "pinky", "metacarpal",
    "twist", "corrective", "ik_", "_ik", "facial", "eye", "jaw", "brow",
    "lip", "cheek", "ear", "nose", "tongue", "teeth", "cloth", "skirt",
    "hair", "cape", "cloak", "breast", "pectoral", "ball", "nub", "end",
    "target", "pole", "helper", "weapon", "sword", "shield", "helmet",
    "armor", "protection", "prop", "dyn", "jiggle",
)

_JOINT_PATTERNS: dict[str, tuple[str, ...]] = {
    "pelvis": ("pelvis", "hips", "hip_center", "mixamorig:hips"),
    "spine": ("spine_03", "spine_02", "spine2", "spine1", "chest", "upperchest", "spine_01", "spine"),
    "neck": ("neck_01", "neck", "neck1"),
    "head": ("head",),
    "l_shoulder": ("upperarm_l", "leftarm", "l_upperarm", "l upperarm", "upperarm.l", "arm_l", "leftupperarm", "upper_arm.l", "left_upper_arm"),
    "l_elbow": ("lowerarm_l", "leftforearm", "l_forearm", "l forearm", "forearm.l", "forearm_l", "leftlowerarm", "lower_arm.l", "left_lower_arm", "elbow_l"),
    "l_wrist": ("hand_l", "lefthand", "l_hand", "l hand", "hand.l", "wrist_l", "leftwrist", "left_hand"),
    "r_shoulder": ("upperarm_r", "rightarm", "r_upperarm", "r upperarm", "upperarm.r", "arm_r", "rightupperarm", "upper_arm.r", "right_upper_arm"),
    "r_elbow": ("lowerarm_r", "rightforearm", "r_forearm", "r forearm", "forearm.r", "forearm_r", "rightlowerarm", "lower_arm.r", "right_lower_arm", "elbow_r"),
    "r_wrist": ("hand_r", "righthand", "r_hand", "r hand", "hand.r", "wrist_r", "rightwrist", "right_hand"),
    "l_hip": ("thigh_l", "leftupleg", "l_thigh", "l thigh", "thigh.l", "upleg_l", "leftthigh", "left_thigh"),
    "l_knee": ("calf_l", "leftleg", "l_calf", "l calf", "calf.l", "shin_l", "leftshin", "lowerleg_l", "left_calf", "left_shin", "knee_l"),
    "l_ankle": ("foot_l", "leftfoot", "l_foot", "l foot", "foot.l", "ankle_l", "left_foot"),
    "l_toe": ("toe0_l", "l toe0", "l_toe", "lefttoebase", "bigtoe_01_l", "toe_l", "toe.l", "left_toe"),
    "r_hip": ("thigh_r", "rightupleg", "r_thigh", "r thigh", "thigh.r", "upleg_r", "rightthigh", "right_thigh"),
    "r_knee": ("calf_r", "rightleg", "r_calf", "r calf", "calf.r", "shin_r", "rightshin", "lowerleg_r", "right_calf", "right_shin", "knee_r"),
    "r_ankle": ("foot_r", "rightfoot", "r_foot", "r foot", "foot.r", "ankle_r", "right_foot"),
    "r_toe": ("toe0_r", "r toe0", "r_toe", "righttoebase", "bigtoe_01_r", "toe_r", "toe.r", "right_toe"),
}


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """glTF quaternion [x, y, z, w] -> 3x3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + u * (q1 - q0)
        return out / max(float(np.linalg.norm(out)), 1e-8)
    theta0 = math.acos(max(-1.0, min(1.0, dot)))
    s0 = math.sin((1.0 - u) * theta0)
    s1 = math.sin(u * theta0)
    out = (s0 * q0 + s1 * q1) / max(math.sin(theta0), 1e-8)
    return out / max(float(np.linalg.norm(out)), 1e-8)


def _trs_matrix(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    R = _quat_to_mat(q)
    M[:3, :3] = R * s[None, :]
    M[:3, 3] = t
    return M


def _load_gltf(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    if raw[:4] == b"glTF":
        json_len, json_type = struct.unpack_from("<II", raw, 12)
        if json_type != 0x4E4F534A:
            raise ValueError(f"{path}: invalid GLB JSON chunk")
        doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
        pos = 20 + json_len
        bin_blob = b""
        if pos + 8 <= len(raw):
            bin_len, bin_type = struct.unpack_from("<II", raw, pos)
            if bin_type == 0x004E4942:
                bin_blob = raw[pos + 8 : pos + 8 + bin_len]
        return doc, bin_blob
    doc = json.loads(raw.decode("utf-8"))
    bin_blob = b""
    if doc.get("buffers"):
        uri = doc["buffers"][0].get("uri", "")
        if uri and not uri.startswith("data:"):
            bin_blob = (path.parent / uri).read_bytes()
    return doc, bin_blob


def _read_accessor(doc: dict[str, Any], blob: bytes, acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMPONENT_DTYPE[acc["componentType"]])
    n_comp = _TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    elem_bytes = dtype.itemsize * n_comp
    if stride == 0 or stride == elem_bytes:
        arr = np.frombuffer(blob, dtype=dtype, count=count * n_comp, offset=offset)
        arr = arr.reshape((count, n_comp)) if n_comp > 1 else arr.reshape((count,))
    else:
        rows = []
        for i in range(count):
            rows.append(np.frombuffer(blob, dtype=dtype, count=n_comp, offset=offset + i * stride))
        arr = np.stack(rows, axis=0)
    return arr.astype(np.float64, copy=False)


def list_glb_clips(path: Path) -> list[str]:
    """Return animation clip names inside a `.glb` / `.gltf` file."""
    doc, _ = _load_gltf(path)
    return [str(a.get("name") or f"clip_{i}") for i, a in enumerate(doc.get("animations", []))]


def _match_humanoid_nodes(nodes: list[dict[str, Any]]) -> dict[str, int]:
    """Map canonical joint keys onto glTF node indices."""
    clean_names: list[tuple[int, str, str]] = []
    for i, node in enumerate(nodes):
        raw = str(node.get("name") or "")
        low = raw.lower().strip()
        if not low:
            continue
        if any(tok in low for tok in _IGNORE_TOKENS):
            continue
        # Strip leading rig namespace prefixes like "mixamorig:" or "skeleton_knight_ "
        norm = low.split(":")[-1].strip()
        clean_names.append((i, low, norm))

    found: dict[str, int] = {}
    used: set[int] = set()
    for joint, patterns in _JOINT_PATTERNS.items():
        hit: int | None = None
        for pat in patterns:
            # Prefer exact suffix match first, then substring
            for i, low, norm in clean_names:
                if i in used:
                    continue
                if norm == pat or norm.endswith("_" + pat) or norm.endswith(" " + pat) or norm.endswith(":" + pat):
                    hit = i
                    break
            if hit is not None:
                break
            for i, low, norm in clean_names:
                if i in used:
                    continue
                if pat in norm:
                    hit = i
                    break
            if hit is not None:
                break
        if hit is not None:
            found[joint] = hit
            used.add(hit)

    # Fallback: infer elbow/knee from parent/child chain if missing (e.g. "L Forearm" named differently)
    children_map = {i: list(n.get("children", [])) for i, n in enumerate(nodes)}
    parent_map: dict[int, int] = {}
    for p, chs in children_map.items():
        for c in chs:
            parent_map[c] = p
    for side in ("l", "r"):
        if f"{side}_elbow" not in found and f"{side}_shoulder" in found and f"{side}_wrist" in found:
            cur = parent_map.get(found[f"{side}_wrist"])
            if cur is not None and cur != found[f"{side}_shoulder"]:
                found[f"{side}_elbow"] = cur
        if f"{side}_knee" not in found and f"{side}_hip" in found and f"{side}_ankle" in found:
            cur = parent_map.get(found[f"{side}_ankle"])
            if cur is not None and cur != found[f"{side}_hip"]:
                found[f"{side}_knee"] = cur

    required = ("pelvis", "head", "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist", "l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle")
    missing = [k for k in required if k not in found]
    if missing:
        raise ValueError(f"Could not map humanoid joints {missing}; matched={list(found.keys())}")
    return found


def _eval_node_worlds(
    nodes: list[dict[str, Any]],
    parents: dict[int, int],
    topo: list[int],
    trs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> list[np.ndarray]:
    worlds: list[np.ndarray] = [np.eye(4, dtype=np.float64)] * len(nodes)
    for idx in topo:
        n = nodes[idx]
        if "matrix" in n:
            local = np.array(n["matrix"], dtype=np.float64).reshape((4, 4)).T
        else:
            t, q, s = trs[idx]
            local = _trs_matrix(t, q, s)
        p = parents.get(idx)
        worlds[idx] = local if p is None else (worlds[p] @ local)
    return worlds


def _sample_channel(times: np.ndarray, values: np.ndarray, t: float, path: str, interp: str) -> np.ndarray:
    if len(times) == 1 or t <= float(times[0]):
        v = values[0]
        return v[1] if interp == "CUBICSPLINE" and v.ndim == 2 else (values[1] if interp == "CUBICSPLINE" else v)
    if t >= float(times[-1]):
        idx = len(times) - 1
        return values[idx * 3 + 1] if interp == "CUBICSPLINE" else values[idx]
    i = int(np.searchsorted(times, t, side="right")) - 1
    i = max(0, min(len(times) - 2, i))
    if interp == "STEP":
        return values[i]
    t0, t1 = float(times[i]), float(times[i + 1])
    u = (t - t0) / max(t1 - t0, 1e-8)
    v0 = values[i * 3 + 1] if interp == "CUBICSPLINE" else values[i]
    v1 = values[(i + 1) * 3 + 1] if interp == "CUBICSPLINE" else values[i + 1]
    if path == "rotation":
        return _slerp(v0, v1, u)
    return v0 + u * (v1 - v0)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _align_world_axes(frames: list[dict[str, np.ndarray]]) -> np.ndarray:
    """Build an orthonormal 3x3 alignment matrix mapping source mocap coords -> character space (+Y up, +Z fwd, +X left)."""
    # Average up vector across frames, snapped to closest cardinal axis so ground stays level
    up_raw = np.mean([fr["head"] - fr["pelvis"] for fr in frames], axis=0)
    axis = int(np.argmax(np.abs(up_raw)))
    up_card = np.zeros(3, dtype=np.float64)
    up_card[axis] = 1.0 if up_raw[axis] >= 0 else -1.0

    # Prefer average hip-left (less twisted than shoulders in combat guard stances)
    left_raw = np.mean([fr["l_hip"] - fr["r_hip"] for fr in frames], axis=0)
    left_h = left_raw - np.dot(left_raw, up_card) * up_card
    if np.linalg.norm(left_h) < 1e-5:
        left_raw = np.mean([fr["l_shoulder"] - fr["r_shoulder"] for fr in frames], axis=0)
        left_h = left_raw - np.dot(left_raw, up_card) * up_card
    left = _norm(left_h)
    fwd = _norm(np.cross(left, up_card))

    # If the clip has clear locomotion travel, align +Z to travel direction
    disp = frames[-1]["pelvis"] - frames[0]["pelvis"]
    disp_h = disp - np.dot(disp, up_card) * up_card
    if np.linalg.norm(disp_h) > 0.25:
        travel = _norm(disp_h)
        # Only adopt travel direction when consistent with hip facing (not backward walk/strafe)
        if float(np.dot(travel, fwd)) > 0.5:
            fwd = travel
            left = _norm(np.cross(up_card, fwd))
    else:
        # Verify forward using toes if available (toes point +fwd)
        if "l_toe" in frames[0] and "r_toe" in frames[0]:
            toe_dir = np.mean(
                [0.5 * ((fr["l_toe"] - fr["l_ankle"]) + (fr["r_toe"] - fr["r_ankle"])) for fr in frames],
                axis=0,
            )
            toe_h = toe_dir - np.dot(toe_dir, up_card) * up_card
            if np.linalg.norm(toe_h) > 1e-4 and float(np.dot(toe_h, fwd)) < 0.0:
                fwd = -fwd
                left = -left
        # Snap to nearest horizontal cardinal axis if within 35 deg (keeps glTF authored +Z/-Z/+X/-X exact)
        horiz_axes = [i for i in range(3) if i != axis]
        best_c = None
        best_dot = 0.82  # cos(~35 deg)
        for ax in horiz_axes:
            for sgn in (1.0, -1.0):
                cand = np.zeros(3, dtype=np.float64)
                cand[ax] = sgn
                d = float(np.dot(fwd, cand))
                if d > best_dot:
                    best_dot = d
                    best_c = cand
        if best_c is not None:
            fwd = best_c
            left = _norm(np.cross(up_card, fwd))

    return np.stack([left, up_card, fwd], axis=0)


def _retarget_frame(
    src_pts: dict[str, np.ndarray],
    rest: dict[str, np.ndarray],
    rest_frames: dict[str, np.ndarray],
    src_height: float,
    pelvis_trend: np.ndarray,
    *,
    root_yaw: float = 0.0,
    weapon_hand: str = "l",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Transfer 3D bone directions from `src_pts` (already in +Y up, +Z fwd, +X left) onto `rest` proportions."""
    pelvis0 = 0.5 * (rest["r_hip"] + rest["l_hip"])
    tgt_height = float(rest["head"][1] - min(rest["r_ankle"][1], rest["l_ankle"][1]))
    scale = tgt_height / max(src_height, 1e-4)

    # Remove steady locomotion travel while preserving natural combat lunges (clamped within frame)
    pelvis_delta = (src_pts["pelvis"] - pelvis_trend) * scale
    dx = max(-0.22, min(0.22, float(pelvis_delta[0])))
    dz = max(-0.22, min(0.26, float(pelvis_delta[2])))
    pelvis = pelvis0 + np.array([dx, 0.0, dz], dtype=np.float64)

    # Torso orientation from pelvis->neck (up) and r_shoulder->l_shoulder (left)
    src_neck = src_pts.get("neck")
    if src_neck is None:
        src_neck = 0.5 * (src_pts["l_shoulder"] + src_pts["r_shoulder"])
    t_up = _norm(src_neck - src_pts["pelvis"])
    sh_vec = src_pts["l_shoulder"] - src_pts["r_shoulder"]
    t_left = sh_vec - np.dot(sh_vec, t_up) * t_up
    if np.linalg.norm(t_left) < 1e-4:
        t_left = np.array([1.0, 0.0, 0.0])
    t_left = _norm(t_left)
    t_fwd = _norm(np.cross(t_left, t_up))
    t_left = _norm(np.cross(t_up, t_fwd))
    R_torso_live = np.column_stack([t_left, t_up, t_fwd])

    # Rest torso frame
    rest_t_up = _norm(rest["neck"] - pelvis0)
    rest_t_left = _norm((rest["l_shoulder"] - rest["r_shoulder"]) - np.dot(rest["l_shoulder"] - rest["r_shoulder"], rest_t_up) * rest_t_up)
    rest_t_fwd = _norm(np.cross(rest_t_left, rest_t_up))
    R_torso_rest = np.column_stack([rest_t_left, rest_t_up, rest_t_fwd])
    R_torso = R_torso_live @ R_torso_rest.T

    # Pelvis / hip yaw from l_hip - r_hip
    hip_vec = src_pts["l_hip"] - src_pts["r_hip"]
    hip_h = np.array([hip_vec[0], 0.0, hip_vec[2]], dtype=np.float64)
    if np.linalg.norm(hip_h) > 1e-4:
        h_left = _norm(hip_h)
        h_fwd = _norm(np.cross(h_left, np.array([0.0, 1.0, 0.0])))
        R_hip = np.column_stack([h_left, np.array([0.0, 1.0, 0.0]), h_fwd])
    else:
        R_hip = R_torso

    j: dict[str, np.ndarray] = {
        "neck": pelvis + R_torso @ (rest["neck"] - pelvis0),
        "r_shoulder": pelvis + R_torso @ (rest["r_shoulder"] - pelvis0),
        "l_shoulder": pelvis + R_torso @ (rest["l_shoulder"] - pelvis0),
        "r_hip": pelvis + R_hip @ (rest["r_hip"] - pelvis0),
        "l_hip": pelvis + R_hip @ (rest["l_hip"] - pelvis0),
    }

    # Head direction: keep upright along torso spine if source rig places Head pivot near/below Neck
    head_len = float(np.linalg.norm(rest["head"] - rest["neck"]))
    raw_head_vec = src_pts["head"] - src_neck
    raw_head_dist = float(np.linalg.norm(raw_head_vec))
    if raw_head_dist < 0.03 * max(src_height, 1e-4):
        head_dir = t_up
    else:
        cand = raw_head_vec / raw_head_dist
        # Ensure head points upward relative to torso (dot >= 0.45) so inverted Neck1->Head offsets never flip the skull
        if float(np.dot(cand, t_up)) < 0.45:
            head_dir = _norm(t_up * 0.85 + t_fwd * 0.15)
        else:
            head_dir = _norm(cand * 0.65 + t_up * 0.35)
    j["head"] = j["neck"] + head_dir * head_len

    # Limb chains: exact rest lengths along exact live mocap bone directions
    def chain(a_key: str, b_key: str, c_key: str) -> None:
        len1 = float(np.linalg.norm(rest[b_key] - rest[a_key]))
        len2 = float(np.linalg.norm(rest[c_key] - rest[b_key]))
        d1 = _norm(src_pts[b_key] - src_pts[a_key])
        d2 = _norm(src_pts[c_key] - src_pts[b_key])
        j[b_key] = j[a_key] + d1 * len1
        j[c_key] = j[b_key] + d2 * len2

    chain("r_shoulder", "r_elbow", "r_wrist")
    chain("l_shoulder", "l_elbow", "l_wrist")
    chain("r_hip", "r_knee", "r_ankle")
    chain("l_hip", "l_knee", "l_ankle")

    for side in ("r", "l"):
        toe_len = float(np.linalg.norm(rest[f"{side}_toe"] - rest[f"{side}_ankle"]))
        if f"{side}_toe" in src_pts:
            td = _norm(src_pts[f"{side}_toe"] - src_pts[f"{side}_ankle"])
        else:
            td = _norm(np.array([R_hip[0, 2], -0.25, R_hip[2, 2]], dtype=np.float64))
        j[f"{side}_toe"] = j[f"{side}_ankle"] + td * toe_len

    # Ground pin: keep lowest ankle at rest ankle height (+ subtle vertical hip bounce from mocap)
    rest_low = min(float(rest["r_ankle"][1]), float(rest["l_ankle"][1]))
    cur_low = min(float(j["r_ankle"][1]), float(j["l_ankle"][1]))
    dy = rest_low - cur_low
    for k in j:
        j[k] = j[k] + np.array([0.0, dy, 0.0], dtype=np.float64)

    # Apply requested root_yaw around character center
    if abs(root_yaw) > 1e-4:
        R_yaw = _rot_y(root_yaw)
        pivot = np.array([pelvis0[0], 0.0, pelvis0[2]], dtype=np.float64)
        for k in j:
            j[k] = pivot + R_yaw @ (j[k] - pivot)
        R_torso = R_yaw @ R_torso
        R_hip = R_yaw @ R_hip

    # Build orthonormal part rotations mapping rest bone frame -> live bone frame
    live_anchors = part_anchors_3d(j)
    torso_fwd = R_torso[:, 2]
    hip_fwd = R_hip[:, 2]
    part_R: dict[str, np.ndarray] = {}
    for p in ORBIT_PARTS:
        if p == "torso":
            part_R[p] = R_torso
            continue
        pa, pb, _ = live_anchors[p]
        if p == "head":
            hint = torso_fwd
        elif p.startswith(("upperarm_", "forearm_")):
            side = p[-1]
            ua = _norm(j[f"{side}_elbow"] - j[f"{side}_shoulder"])
            fa = _norm(j[f"{side}_wrist"] - j[f"{side}_elbow"])
            # Elbow flexion plane points forward along the arm bend, blended with torso_fwd when arm is straight
            bend = fa - np.dot(fa, ua) * ua
            hint = _norm(torso_fwd + 0.65 * bend) if np.linalg.norm(bend) > 0.15 else torso_fwd
        else:
            side = p[-1]
            th = _norm(j[f"{side}_knee"] - j[f"{side}_hip"])
            sh = _norm(j[f"{side}_ankle"] - j[f"{side}_knee"])
            bend = th - sh
            hint = _norm(hip_fwd + 0.5 * bend) if np.linalg.norm(bend) > 0.15 else hip_fwd
        live_f = bone_local_frame(pa, pb, hint)
        # Rows of rest_frames[p] are (x, y, z)_rest; rows of live_f are (x, y, z)_live -> R = live_f.T @ rest_frames[p]
        part_R[p] = live_f.T @ rest_frames[p]

    # Attach 3D weapon cleanly to the chosen hand ("l" or "r")
    wh = "r" if str(weapon_hand).lower().startswith("r") else "l"
    wrist = j[f"{wh}_wrist"]
    elbow = j[f"{wh}_elbow"]
    fa_dir = _norm(wrist - elbow)
    fist = wrist + 0.16 * (wrist - elbow)
    # Natural sword hold: perpendicular-forward from forearm axis (tilted slightly forward along swing)
    w_up = _norm(torso_fwd * 0.55 + np.array([0.0, 0.72, 0.0]) + fa_dir * 0.45)
    # Make blade follow forearm rotation naturally
    R_fa = part_R[f"forearm_{wh}"]
    blade_dir = _norm(R_fa @ _norm(np.array([0.08 if wh == "l" else -0.08, 0.58, 0.81])))
    blade_flat = _norm(np.cross(blade_dir, w_up))
    if np.linalg.norm(blade_flat) < 1e-4:
        blade_flat = _norm(np.cross(blade_dir, np.array([0.0, 1.0, 0.0])))
    sword_3d = {
        "grip": fist,
        "dir": blade_dir,
        "flat": blade_flat,
        "len": 0.92,
        "pommel": -0.18,
    }
    return j, part_R, sword_3d


def load_mocap_clip(
    mocap_path: Path,
    rest_joints: dict[str, np.ndarray],
    *,
    clip_name: str | None = None,
    frames_count: int | None = None,
    fps: int = 16,
    root_yaw: float = 0.0,
    weapon_hand: str = "l",
) -> tuple[list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]], int, str]:
    """Load and retarget a `.glb` / `.gltf` humanoid animation onto `rest_joints`.

    Returns `(list_of_(j_pose, part_R, sword_3d), fps, resolved_clip_name)`.
    """
    doc, blob = _load_gltf(mocap_path)
    anims = doc.get("animations", [])
    if not anims:
        raise ValueError(f"{mocap_path}: contains no glTF animations")

    anim = None
    resolved_name = ""
    if clip_name:
        for i, a in enumerate(anims):
            nm = str(a.get("name") or f"clip_{i}")
            if nm == clip_name or nm.lower() == clip_name.lower():
                anim = a
                resolved_name = nm
                break
        if anim is None:
            avail = [str(a.get("name") or f"clip_{i}") for i, a in enumerate(anims)]
            raise ValueError(f"{mocap_path}: clip {clip_name!r} not found; available: {', '.join(avail[:20])}")
    else:
        anim = anims[0]
        resolved_name = str(anim.get("name") or mocap_path.stem)

    nodes = doc.get("nodes", [])
    joint_map = _match_humanoid_nodes(nodes)

    # Build topological order over all nodes
    parents: dict[int, int] = {}
    for p_idx, node in enumerate(nodes):
        for c_idx in node.get("children", []):
            parents[c_idx] = p_idx
    roots = [i for i in range(len(nodes)) if i not in parents]
    topo: list[int] = []
    stack = list(reversed(roots))
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        topo.append(cur)
        for c in reversed(nodes[cur].get("children", [])):
            stack.append(c)

    base_trs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for n in nodes:
        t = np.array(n.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        q = np.array(n.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
        s = np.array(n.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        base_trs.append((t, q, s))

    # Decode animation samplers once
    samplers_data: list[tuple[np.ndarray, np.ndarray, str]] = []
    t_min, t_max = 1e9, -1e9
    for samp in anim.get("samplers", []):
        times = _read_accessor(doc, blob, samp["input"])
        vals = _read_accessor(doc, blob, samp["output"])
        interp = str(samp.get("interpolation", "LINEAR"))
        samplers_data.append((times, vals, interp))
        if len(times) > 0:
            t_min = min(t_min, float(times[0]))
            t_max = max(t_max, float(times[-1]))
    if t_max <= t_min:
        t_min, t_max = 0.0, 1.0
    duration = t_max - t_min

    channels: list[tuple[int, str, int]] = []
    for ch in anim.get("channels", []):
        tgt = ch.get("target", {})
        if "node" in tgt and tgt.get("path") in ("translation", "rotation", "scale"):
            channels.append((int(tgt["node"]), str(tgt["path"]), int(ch["sampler"])))

    n_frames = frames_count or max(12, min(48, int(round(duration * fps))))
    sample_times = [t_min + duration * (i / max(1, n_frames)) for i in range(n_frames)]

    raw_frames: list[dict[str, np.ndarray]] = []
    for t in sample_times:
        trs = [(b[0].copy(), b[1].copy(), b[2].copy()) for b in base_trs]
        for node_idx, path, samp_idx in channels:
            times, vals, interp = samplers_data[samp_idx]
            val = _sample_channel(times, vals, t, path, interp)
            bt, bq, bs = trs[node_idx]
            if path == "translation":
                trs[node_idx] = (val, bq, bs)
            elif path == "rotation":
                trs[node_idx] = (bt, val, bs)
            elif path == "scale":
                trs[node_idx] = (bt, bq, val)
        worlds = _eval_node_worlds(nodes, parents, topo, trs)
        raw_frames.append({k: worlds[idx][:3, 3].copy() for k, idx in joint_map.items()})

    # Compute source coordinate alignment & height across the clip
    R_align = _align_world_axes(raw_frames)
    aligned = [{k: R_align @ v for k, v in fr.items()} for fr in raw_frames]
    f0 = aligned[0]
    src_height = float(f0["head"][1] - min(f0["r_ankle"][1], f0["l_ankle"][1]))

    # Linear locomotion trend from frame 0 -> frame N-1 strips steady root-motion walk travel
    # while preserving midpoint combat lunges & lateral hip sway.
    p_start = aligned[0]["pelvis"]
    p_end = aligned[-1]["pelvis"]
    denom = max(1, len(aligned) - 1)

    rest_anchors = part_anchors_3d(rest_joints)
    rest_frames = {p: bone_local_frame(*rest_anchors[p]) for p in ORBIT_PARTS}

    poses = [
        _retarget_frame(
            fr,
            rest_joints,
            rest_frames,
            src_height,
            p_start + (p_end - p_start) * (i / denom),
            root_yaw=root_yaw,
            weapon_hand=weapon_hand,
        )
        for i, fr in enumerate(aligned)
    ]
    return poses, fps, resolved_name
