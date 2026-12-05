#!/usr/bin/env python3
"""Structured 3D Mannequin & Framing Spec (`mannequin.json`), presets, scaffold importer, and gate renderer.

Serves as the single structured source of truth for both VDTM and Splat character framing:
  - Agents can author or edit `orbit/guide/mannequin.json` directly (joints, girth proportions,
    camera framing, and declarative `img2threejs`-style extra blockout primitives).
  - Humans can drag joints, tune body proportions, add antlers/wings/props, and inspect exact
    framing & H3 linear depth inside the embedded Three.js editor in Pipeline Lineage.
  - Both `mannequin_check.png` (fast 4-panel framing gate) and `orbit_guide.py` (`shaded.mp4`,
    `depth.mp4`, `cameras.json`) render from the exact same `mannequin_to_primitives()` geometry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .orbit_guide import (
    CAMERA_PATHS,
    DEFAULT_BACKDROP,
    DEFAULT_FRAMES,
    DEFAULT_PITCH,
    DEFAULT_SIZE,
    DEPTH_HALF_RANGE_M,
    FIGURE_FILL_FRAC,
    FIGURE_HEIGHT_M,
    HAND_MODES,
    relaxed_hand_capsules,
    LIGHTING_PRESETS,
    _encode_lossless_mp4,
    _norm,
    _rot_z,
    _write_guide_check,
    make_ortho_camera,
    prepare_reference_painting,
    project_point,
    render_frame_analytic,
    skeleton_to_metres,
)
from .templates import list_templates, load_template

MANNEQUIN_SPEC = "puppet-mannequin/1"
MANNEQUIN_REL = "orbit/guide/mannequin.json"
MANNEQUIN_CHECK_REL = "orbit/guide/mannequin_check.png"
MANNEQUIN_GATE_REL = "orbit/guide/mannequin_gate.json"

HUMANOID_BONES = (
    ("neck", "head"),
    ("r_shoulder", "l_shoulder"),
    ("r_hip", "l_hip"),
    ("r_shoulder", "r_elbow"),
    ("r_elbow", "r_wrist"),
    ("l_shoulder", "l_elbow"),
    ("l_elbow", "l_wrist"),
    ("r_hip", "r_knee"),
    ("r_knee", "r_ankle"),
    ("r_ankle", "r_toe"),
    ("l_hip", "l_knee"),
    ("l_knee", "l_ankle"),
    ("l_ankle", "l_toe"),
)

DEFAULT_PROPORTIONS: dict[str, float] = {
    "head_rx": 0.092,
    "head_ry": 0.112,
    "head_rz": 0.100,
    "neck": 0.042,
    "chest": 0.160,
    "waist": 0.132,
    "shoulder_bridge": 0.070,
    "pauldron": 0.068,
    "upperarm": 0.048,
    "forearm": 0.039,
    "fist": 0.040,
    "thigh": 0.074,
    "shin": 0.052,
    "foot": 0.040,
}

DEFAULT_FRAMING: dict[str, Any] = {
    "pitch_deg": float(DEFAULT_PITCH),
    "fill_frac": round(float(FIGURE_FILL_FRAC), 4),
    "frames": int(DEFAULT_FRAMES),
    "size": int(DEFAULT_SIZE),
    "path": "level",
    "lighting": "even",
    "target_offset": [0.0, 0.0, 0.0],
    "depth_half_range_m": float(DEPTH_HALF_RANGE_M),
}


def _base_humanoid_joints() -> dict[str, list[float]]:
    return {
        "head": [0.0, 1.58, 0.0],
        "neck": [0.0, 1.42, 0.0],
        "r_shoulder": [-0.195, 1.35, 0.0],
        "r_elbow": [-0.29, 1.09, -0.015],
        "r_wrist": [-0.375, 0.85, 0.035],
        "l_shoulder": [0.195, 1.35, 0.0],
        "l_elbow": [0.29, 1.09, -0.015],
        "l_wrist": [0.375, 0.85, 0.035],
        "r_hip": [-0.105, 0.895, 0.0],
        "r_knee": [-0.115, 0.475, 0.015],
        "r_ankle": [-0.115, 0.07, -0.015],
        "r_toe": [-0.115, 0.032, 0.115],
        "l_hip": [0.105, 0.895, 0.0],
        "l_knee": [0.115, 0.475, 0.015],
        "l_ankle": [0.115, 0.07, -0.015],
        "l_toe": [0.115, 0.032, 0.115],
    }


PRESETS: dict[str, dict[str, Any]] = {
    "humanoid-neutral": {
        "label": "Humanoid Neutral (A-pose, palm-inward hands)",
        "archetype": "humanoid",
        "height_m": 1.72,
        "hands": "relaxed",
        "hand_turn_deg": 0.0,
        "joints": _base_humanoid_joints(),
        "proportions": dict(DEFAULT_PROPORTIONS),
        "primitives": [],
    },
    "broad-brute": {
        "label": "Broad Brute / Heavy Armor",
        "archetype": "humanoid",
        "height_m": 1.88,
        "hands": "fists",
        "joints": {
            **_base_humanoid_joints(),
            "r_shoulder": [-0.25, 1.36, 0.0],
            "r_elbow": [-0.37, 1.07, -0.02],
            "r_wrist": [-0.45, 0.82, 0.05],
            "l_shoulder": [0.25, 1.36, 0.0],
            "l_elbow": [0.37, 1.07, -0.02],
            "l_wrist": [0.45, 0.82, 0.05],
            "r_hip": [-0.13, 0.88, 0.0],
            "l_hip": [0.13, 0.88, 0.0],
        },
        "proportions": {
            **DEFAULT_PROPORTIONS,
            "chest": 0.205,
            "waist": 0.165,
            "pauldron": 0.105,
            "upperarm": 0.064,
            "forearm": 0.052,
            "fist": 0.055,
            "thigh": 0.090,
            "shin": 0.062,
        },
        "primitives": [],
    },
    "slender-elf": {
        "label": "Slender Elf / Dryad (open hands)",
        "archetype": "humanoid",
        "height_m": 1.78,
        "hands": "open",
        "joints": {
            **_base_humanoid_joints(),
            "r_shoulder": [-0.165, 1.35, 0.0],
            "r_elbow": [-0.26, 1.10, -0.01],
            "r_wrist": [-0.37, 0.88, 0.03],
            "l_shoulder": [0.165, 1.35, 0.0],
            "l_elbow": [0.26, 1.10, -0.01],
            "l_wrist": [0.37, 0.88, 0.03],
        },
        "proportions": {
            **DEFAULT_PROPORTIONS,
            "head_rx": 0.086,
            "head_ry": 0.108,
            "chest": 0.128,
            "waist": 0.104,
            "pauldron": 0.052,
            "upperarm": 0.036,
            "forearm": 0.030,
            "thigh": 0.058,
            "shin": 0.042,
        },
        "primitives": [],
    },
    "crouched-goblin": {
        "label": "Crouched Goblin / Imp",
        "archetype": "humanoid",
        "height_m": 1.30,
        "hands": "fists",
        "joints": {
            "head": [0.0, 1.38, 0.16],
            "neck": [0.0, 1.24, 0.10],
            "r_shoulder": [-0.20, 1.18, 0.08],
            "r_elbow": [-0.30, 0.90, 0.04],
            "r_wrist": [-0.35, 0.64, 0.14],
            "l_shoulder": [0.20, 1.18, 0.08],
            "l_elbow": [0.30, 0.90, 0.04],
            "l_wrist": [0.35, 0.64, 0.14],
            "r_hip": [-0.11, 0.78, -0.04],
            "r_knee": [-0.15, 0.44, 0.12],
            "r_ankle": [-0.13, 0.08, -0.02],
            "r_toe": [-0.13, 0.02, 0.12],
            "l_hip": [0.11, 0.78, -0.04],
            "l_knee": [0.15, 0.44, 0.12],
            "l_ankle": [0.13, 0.08, -0.02],
            "l_toe": [0.13, 0.02, 0.12],
        },
        "proportions": {
            **DEFAULT_PROPORTIONS,
            "head_rx": 0.115,
            "head_ry": 0.125,
            "head_rz": 0.125,
            "chest": 0.135,
            "waist": 0.115,
        },
        "primitives": [],
    },
    "winged-biped": {
        "label": "Winged Biped / Gargoyle",
        "archetype": "winged_biped",
        "height_m": 1.72,
        "hands": "fists",
        "joints": _base_humanoid_joints(),
        "proportions": dict(DEFAULT_PROPORTIONS),
        "primitives": [
            {"id": "wing_r_arm", "kind": "capsule", "part": "torso", "a": [-0.12, 1.32, -0.10], "b": [-0.56, 1.66, -0.26], "r0": 0.042, "r1": 0.026},
            {"id": "wing_r_tip", "kind": "capsule", "part": "torso", "a": [-0.56, 1.66, -0.26], "b": [-0.72, 1.18, -0.22], "r0": 0.032, "r1": 0.018},
            {"id": "wing_r_mem", "kind": "ellipsoid", "part": "torso", "center": [-0.42, 1.28, -0.22], "radii": [0.24, 0.26, 0.03]},
            {"id": "wing_l_arm", "kind": "capsule", "part": "torso", "a": [0.12, 1.32, -0.10], "b": [0.56, 1.66, -0.26], "r0": 0.042, "r1": 0.026},
            {"id": "wing_l_tip", "kind": "capsule", "part": "torso", "a": [0.56, 1.66, -0.26], "b": [0.72, 1.18, -0.22], "r0": 0.032, "r1": 0.018},
            {"id": "wing_l_mem", "kind": "ellipsoid", "part": "torso", "center": [0.42, 1.28, -0.22], "radii": [0.24, 0.26, 0.03]},
        ],
    },
    "quadruped": {
        "label": "Quadruped Beast / Wolf",
        "archetype": "quadruped",
        "height_m": 1.15,
        "hands": "fists",
        "joints": {
            "head": [0.0, 0.92, 0.62],
            "neck": [0.0, 0.80, 0.42],
            "r_shoulder": [-0.14, 0.72, 0.30],
            "r_elbow": [-0.14, 0.40, 0.26],
            "r_wrist": [-0.14, 0.06, 0.32],
            "l_shoulder": [0.14, 0.72, 0.30],
            "l_elbow": [0.14, 0.40, 0.26],
            "l_wrist": [0.14, 0.06, 0.32],
            "r_hip": [-0.13, 0.70, -0.34],
            "r_knee": [-0.14, 0.40, -0.40],
            "r_ankle": [-0.13, 0.08, -0.36],
            "r_toe": [-0.13, 0.02, -0.26],
            "l_hip": [0.13, 0.70, -0.34],
            "l_knee": [0.14, 0.40, -0.40],
            "l_ankle": [0.13, 0.08, -0.36],
            "l_toe": [0.13, 0.02, -0.26],
        },
        "proportions": {
            **DEFAULT_PROPORTIONS,
            "head_rx": 0.10,
            "head_ry": 0.10,
            "head_rz": 0.15,
            "chest": 0.16,
            "waist": 0.13,
            "upperarm": 0.052,
            "forearm": 0.038,
            "fist": 0.042,
            "thigh": 0.065,
            "shin": 0.042,
        },
        "primitives": [
            {"id": "snout", "kind": "capsule", "part": "head", "a": [0.0, 0.90, 0.66], "b": [0.0, 0.86, 0.84], "r0": 0.065, "r1": 0.042},
            {"id": "tail", "kind": "capsule", "part": "torso", "a": [0.0, 0.70, -0.44], "b": [0.0, 0.48, -0.82], "r0": 0.048, "r1": 0.025},
        ],
    },
}


def list_presets() -> list[dict[str, str]]:
    return [{"id": k, "label": v["label"], "archetype": v["archetype"]} for k, v in PRESETS.items()]


def mannequin_from_preset(
    preset_id: str = "humanoid-neutral",
    *,
    pitch_deg: float = DEFAULT_PITCH,
    hands: str | None = None,
    spread_arms_deg: float = 0.0,
) -> dict[str, Any]:
    if preset_id not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_id}'; available: {', '.join(PRESETS)}")
    p = PRESETS[preset_id]
    joints = {k: list(v) for k, v in p["joints"].items()}
    if abs(spread_arms_deg) > 1e-4 and p["archetype"] != "quadruped":
        joints = _apply_arm_spread(joints, spread_arms_deg)
    framing = dict(DEFAULT_FRAMING)
    framing["pitch_deg"] = float(pitch_deg)
    return {
        "spec": MANNEQUIN_SPEC,
        "archetype": p["archetype"],
        "source": f"preset:{preset_id}",
        "height_m": float(p["height_m"]),
        "hands": hands or p["hands"],
        "joints": joints,
        "proportions": dict(p["proportions"]),
        "framing": framing,
        "primitives": [json.loads(json.dumps(x)) for x in p["primitives"]],
    }


def _apply_arm_spread(joints: dict[str, list[float]], spread_arms_deg: float) -> dict[str, list[float]]:
    out = {k: list(v) for k, v in joints.items()}
    for side, sgn in (("r", -1.0), ("l", 1.0)):
        sh_k = f"{side}_shoulder"
        if sh_k not in out:
            continue
        sh = np.asarray(out[sh_k], dtype=np.float64)
        R = _rot_z(sgn * spread_arms_deg)
        for jn in (f"{side}_elbow", f"{side}_wrist"):
            if jn in out:
                pt = sh + R @ (np.asarray(out[jn], dtype=np.float64) - sh)
                out[jn] = [round(float(x), 4) for x in pt]
    return out


def mannequin_from_template(
    template_id: str,
    *,
    pose_key: str = "paint",
    spread_arms_deg: float = 0.0,
    hands: str = "fists",
    pitch_deg: float = DEFAULT_PITCH,
) -> dict[str, Any]:
    """Build a structured `mannequin.json` directly from a `templates/<id>/template.json`."""
    tmpl = load_template(template_id)
    joints_np, scale = skeleton_to_metres(tmpl, pose_key=pose_key, spread_arms_deg=spread_arms_deg)
    widths = tmpl.get("widths", {})

    def w_m(key: str, default_px: float) -> float:
        val = widths.get(key, default_px)
        return float(val[0] if isinstance(val, (list, tuple)) else val) * scale

    head_w = widths.get("head", [52, 62])
    # 2D paint templates include hair/helmet margin in `widths.head`; trim to realistic skull volume
    # so the 3D mannequin guide doesn't produce an oversized bobblehead.
    raw_rx = (float(head_w[0]) if isinstance(head_w, (list, tuple)) else float(head_w)) * scale
    raw_ry = (float(head_w[1]) if isinstance(head_w, (list, tuple)) else float(head_w) * 1.18) * scale
    head_rx = min(0.102, raw_rx * 0.85)
    head_ry = min(0.120, raw_ry * 0.85)
    props = {
        **DEFAULT_PROPORTIONS,
        "head_rx": round(head_rx, 4),
        "head_ry": round(head_ry, 4),
        "head_rz": round(head_rx * 1.08, 4),
        "neck": round(max(0.036, w_m("neck", 20) * 0.95), 4),
        "pauldron": round(max(0.065, w_m("pauldron", 46) * 0.82), 4),
        "upperarm": round(max(0.036, w_m("upperarm", 28) * 0.85), 4),
        "forearm": round(max(0.030, w_m("forearm", 24) * 0.85), 4),
        "fist": round(max(0.038, w_m("fist", 26) * 0.82), 4),
        "thigh": round(max(0.062, w_m("thigh", 38) * 0.92), 4),
        "shin": round(max(0.044, w_m("shin", 32) * 0.86), 4),
    }
    framing = dict(DEFAULT_FRAMING)
    framing["pitch_deg"] = float(pitch_deg)
    return {
        "spec": MANNEQUIN_SPEC,
        "archetype": "humanoid",
        "source": f"template:{template_id}",
        "height_m": float(FIGURE_HEIGHT_M),
        "hands": hands,
        "joints": {k: [round(float(x), 4) for x in v] for k, v in joints_np.items()},
        "proportions": props,
        "framing": framing,
        "primitives": [],
    }


def mannequin_from_scaffold(
    scaffold_glb: Path,
    *,
    pitch_deg: float = DEFAULT_PITCH,
    hands: str = "open",
) -> dict[str, Any]:
    """Extract a structured `mannequin.json` from any rigged 24-bone scaffold GLB (replaces stick_fit.py).

    Scales the figure to 1.72m standing on y=0 centered on the hips (never skewed by held props),
    and adds crown/antler clearance primitives automatically when mesh silhouette rises above the skull.
    """
    CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    raw = Path(scaffold_glb).read_bytes()
    jl = struct.unpack("<I", raw[12:16])[0]
    g = json.loads(raw[20 : 20 + jl])
    blob = raw[20 + jl + 8 :]

    def acc(i: int) -> np.ndarray:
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

    pos = acc(g["meshes"][0]["primitives"][0]["attributes"]["POSITION"]).astype(np.float64)
    skin = g["skins"][0]
    jnodes = skin["joints"]
    ibm = acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    jpos = np.linalg.inv(ibm)[:, :3, 3]
    jnames = [g["nodes"][ni].get("name", f"b{i}") for i, ni in enumerate(jnodes)]
    by_name = {n.lower(): jpos[i] for i, n in enumerate(jnames)}

    def find_joint(*cands: str, fallback: np.ndarray) -> np.ndarray:
        for c in cands:
            if c.lower() in by_name:
                return by_name[c.lower()]
        return fallback

    lo, hi = pos.min(0), pos.max(0)
    k = FIGURE_HEIGHT_M / max(float(hi[1] - lo[1]), 1e-4)
    r_hip_raw = find_joint("RightUpLeg", "r_hip", fallback=np.array([-0.1, 0.9, 0.0]))
    l_hip_raw = find_joint("LeftUpLeg", "l_hip", fallback=np.array([0.1, 0.9, 0.0]))
    hip_mid = 0.5 * (r_hip_raw + l_hip_raw)
    origin = np.array([hip_mid[0], lo[1], hip_mid[2]], dtype=np.float64)

    def map_pt(pt: np.ndarray) -> list[float]:
        return [round(float(x), 4) for x in (pt - origin) * k]

    neck_p = find_joint("neck", "Neck", fallback=hip_mid + [0, 0.5, 0])
    head_p = find_joint("Head", "head", fallback=neck_p + [0, 0.14, 0])
    r_ank = find_joint("RightFoot", "r_ankle", fallback=r_hip_raw - [0, 0.8, 0])
    l_ank = find_joint("LeftFoot", "l_ankle", fallback=l_hip_raw - [0, 0.8, 0])
    joints = {
        "head": map_pt(head_p + np.array([0.0, 0.07, 0.0])),
        "neck": map_pt(neck_p),
        "r_shoulder": map_pt(find_joint("RightArm", "r_shoulder", fallback=neck_p + [-0.18, -0.05, 0])),
        "r_elbow": map_pt(find_joint("RightForeArm", "r_elbow", fallback=neck_p + [-0.28, -0.30, 0])),
        "r_wrist": map_pt(find_joint("RightHand", "r_wrist", fallback=neck_p + [-0.36, -0.54, 0])),
        "l_shoulder": map_pt(find_joint("LeftArm", "l_shoulder", fallback=neck_p + [0.18, -0.05, 0])),
        "l_elbow": map_pt(find_joint("LeftForeArm", "l_elbow", fallback=neck_p + [0.28, -0.30, 0])),
        "l_wrist": map_pt(find_joint("LeftHand", "l_wrist", fallback=neck_p + [0.36, -0.54, 0])),
        "r_hip": map_pt(r_hip_raw),
        "r_knee": map_pt(find_joint("RightLeg", "r_knee", fallback=0.5 * (r_hip_raw + r_ank))),
        "r_ankle": map_pt(r_ank),
        "r_toe": map_pt(find_joint("RightToeBase", "r_toe", fallback=r_ank + [0, -0.05, 0.12])),
        "l_hip": map_pt(l_hip_raw),
        "l_knee": map_pt(find_joint("LeftLeg", "l_knee", fallback=0.5 * (l_hip_raw + l_ank))),
        "l_ankle": map_pt(l_ank),
        "l_toe": map_pt(find_joint("LeftToeBase", "l_toe", fallback=l_ank + [0, -0.05, 0.12])),
    }

    # Check if crown/antlers extend notably above the head center and add blockout clearance primitives!
    pos_scaled = (pos - origin) * k
    head_y = joints["head"][1]
    crown_pts = pos_scaled[pos_scaled[:, 1] > head_y + 0.12]
    prims: list[dict[str, Any]] = []
    if len(crown_pts) > 60:
        cx_hi = float(np.percentile(crown_pts[:, 0], 98))
        cx_lo = float(np.percentile(crown_pts[:, 0], 2))
        cy_hi = float(np.percentile(crown_pts[:, 1], 99))
        cz_mid = float(np.median(crown_pts[:, 2]))
        if cx_hi > 0.14:
            prims.append({
                "id": "crown_l", "kind": "capsule", "part": "head",
                "a": [0.06, round(head_y + 0.08, 4), round(cz_mid, 4)],
                "b": [round(cx_hi, 4), round(cy_hi, 4), round(cz_mid, 4)],
                "r0": 0.020, "r1": 0.010,
            })
        if cx_lo < -0.14:
            prims.append({
                "id": "crown_r", "kind": "capsule", "part": "head",
                "a": [-0.06, round(head_y + 0.08, 4), round(cz_mid, 4)],
                "b": [round(cx_lo, 4), round(cy_hi, 4), round(cz_mid, 4)],
                "r0": 0.020, "r1": 0.010,
            })

    framing = dict(DEFAULT_FRAMING)
    framing["pitch_deg"] = float(pitch_deg)
    return {
        "spec": MANNEQUIN_SPEC,
        "archetype": "humanoid",
        "source": f"scaffold:{Path(scaffold_glb).name}",
        "height_m": round(float(hi[1] - lo[1]), 4),
        "hands": hands,
        "joints": joints,
        "proportions": dict(DEFAULT_PROPORTIONS),
        "framing": framing,
        "primitives": prims,
    }


STICK_KEYS = {"neck": "neck", "rsho": "r_shoulder", "relb": "r_elbow", "rwri": "r_wrist", "lsho": "l_shoulder", "lelb": "l_elbow",
              "lwri": "l_wrist", "rhip": "r_hip", "rkne": "r_knee", "rank": "r_ankle", "lhip": "l_hip", "lkne": "l_knee", "lank": "l_ankle"}


def mannequin_from_stick(
    stick_json: Path,
    rig_report: Path | None = None,
    *,
    pitch_deg: float = DEFAULT_PITCH,
    hands: str = "relaxed",
) -> dict[str, Any]:
    """A static NPC's mannequin from rusty-dagger static_rig.py's stick (02-guide/wip/orbit-guide/fit-static.json).

    The static route's scaffold is a short chain (Hips..Head and the hands, no arm or leg bones), so the scaffold import would guess
    the limbs. The stick has them all, in metres on the mesh's floor, with the hands where npc.json "hands" puts them and the figure
    already turned to the paintings' view (scaffold.json "view_yaw"), which is what the old Blender guide drew (npc-018, 2026-12-04).
    """
    st = json.loads(Path(stick_json).read_text(encoding="utf-8"))
    sj = {k: np.asarray(v, dtype=np.float64) for k, v in (st.get("joints") or {}).items()}
    missing = [k for k in STICK_KEYS if k not in sj]
    if missing:
        raise SystemExit(f"{stick_json}: stick lacks {', '.join(missing)}")
    rep = json.loads(Path(rig_report).read_text(encoding="utf-8")) if rig_report and Path(rig_report).is_file() else {}
    places = {k: np.asarray(v, dtype=np.float64) for k, v in (rep.get("joint_places") or {}).items()}
    height = float(rep.get("height_m") or 0) or float(max(v[1] for v in sj.values())) / 0.81   # the neck sits near 0.81 of the height
    # the toes point the way the hips face: rusty-dagger static_rig.py stands the stick as the clay stands (turned, feet apart) as
    # well as turning it to the paintings' view, so the view yaw alone no longer gives the feet's direction (npc-018, 2026-12-04)
    across = sj["lhip"] - sj["rhip"]
    fwd = np.cross(np.array([across[0], 0.0, across[2]]), np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(fwd) < 1e-6:
        yaw = math.radians(float(rep.get("view_yaw") or 0.0))
        fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    fwd = fwd / np.linalg.norm(fwd)
    k = FIGURE_HEIGHT_M / max(height, 1e-4)
    hip_mid = 0.5 * (sj["rhip"] + sj["lhip"])
    origin = np.array([hip_mid[0], 0.0, hip_mid[2]])

    def map_pt(pt: np.ndarray) -> list[float]:
        return [round(float(x), 4) for x in (pt - origin) * k]

    head = places.get("Head", sj["neck"] + [0, 0.1, 0])
    joints = {name: map_pt(sj[key]) for key, name in STICK_KEYS.items()}
    joints["head"] = map_pt(head + np.array([0.0, 0.07, 0.0]))
    for side in ("r", "l"):
        ank = sj[f"{side}ank"]
        joints[f"{side}_toe"] = map_pt(ank + np.array([0.0, -0.05, 0.0]) + 0.12 * fwd)
    framing = dict(DEFAULT_FRAMING)
    framing["pitch_deg"] = float(pitch_deg)
    return {
        "spec": MANNEQUIN_SPEC,
        "archetype": "humanoid",
        "source": f"stick:{Path(stick_json).name}" + (f" view_yaw {rep.get('view_yaw')}" if rep.get("view_yaw") else ""),
        "height_m": round(height, 4),
        "hands": hands,
        "joints": joints,
        "proportions": dict(DEFAULT_PROPORTIONS),
        "framing": framing,
        "primitives": [],
    }


def _short_chain(scaffold_glb: Path) -> bool:
    """True for static_rig.py's short chain: a skin with no arm bones."""
    raw = Path(scaffold_glb).read_bytes()
    g = json.loads(raw[20 : 20 + struct.unpack("<I", raw[12:16])[0]])
    names = {g["nodes"][j].get("name", "") for sk in g.get("skins", []) for j in sk["joints"]}
    return "LeftArm" not in names and "LeftForeArm" not in names


def validate_mannequin(doc: dict[str, Any]) -> dict[str, Any]:
    """Normalize & validate a mannequin.json dict, filling defaults cleanly."""
    out = {
        "spec": MANNEQUIN_SPEC,
        "archetype": str(doc.get("archetype") or "humanoid"),
        "source": str(doc.get("source") or "manual"),
        "height_m": float(doc.get("height_m") or FIGURE_HEIGHT_M),
        "hands": str(doc.get("hands") or "fists"),
        # Relaxed hands only: degrees the hand is turned about the forearm, palm toward the back.
        "hand_turn_deg": max(-90.0, min(90.0, float(doc.get("hand_turn_deg") or 0.0))),
        "joints": {},
        "proportions": dict(DEFAULT_PROPORTIONS),
        "framing": dict(DEFAULT_FRAMING),
        "primitives": [],
    }
    if out["hands"] not in HAND_MODES:
        out["hands"] = "fists"
    base_j = _base_humanoid_joints()
    raw_j = doc.get("joints") or {}
    for k, v in base_j.items():
        val = raw_j.get(k, v)
        out["joints"][k] = [round(float(val[0]), 4), round(float(val[1]), 4), round(float(val[2]), 4)]
    for k, v in raw_j.items():
        if k not in out["joints"] and isinstance(v, (list, tuple)) and len(v) == 3:
            out["joints"][k] = [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
    for k, v in (doc.get("proportions") or {}).items():
        out["proportions"][k] = round(max(0.005, float(v)), 4)
    fr = doc.get("framing") or {}
    out["framing"]["pitch_deg"] = float(np.clip(float(fr.get("pitch_deg", DEFAULT_PITCH)), 0.0, 45.0))
    out["framing"]["fill_frac"] = float(np.clip(float(fr.get("fill_frac", FIGURE_FILL_FRAC)), 0.65, 0.95))
    out["framing"]["frames"] = max(8, int(fr.get("frames", DEFAULT_FRAMES)))
    out["framing"]["size"] = max(256, int(fr.get("size", DEFAULT_SIZE)))
    out["framing"]["path"] = fr.get("path", "level") if fr.get("path") in CAMERA_PATHS else "level"
    out["framing"]["lighting"] = fr.get("lighting", "even") if fr.get("lighting") in LIGHTING_PRESETS else "even"
    to = fr.get("target_offset", [0.0, 0.0, 0.0])
    out["framing"]["target_offset"] = [round(float(to[0]), 4), round(float(to[1]), 4), round(float(to[2]), 4)]
    out["framing"]["depth_half_range_m"] = float(fr.get("depth_half_range_m", DEPTH_HALF_RANGE_M))

    for i, prim in enumerate(doc.get("primitives") or []):
        if not isinstance(prim, dict):
            continue
        kind = str(prim.get("kind", "capsule"))
        pid = str(prim.get("id") or f"prim_{i}")
        part = str(prim.get("part") or "torso")
        if kind == "capsule" and len(prim.get("a", [])) == 3 and len(prim.get("b", [])) == 3:
            out["primitives"].append({
                "id": pid, "kind": "capsule", "part": part,
                "a": [round(float(x), 4) for x in prim["a"]],
                "b": [round(float(x), 4) for x in prim["b"]],
                "r0": round(max(0.004, float(prim.get("r0", 0.03))), 4),
                "r1": round(max(0.004, float(prim.get("r1", prim.get("r0", 0.03)))), 4),
            })
        elif kind == "ellipsoid" and len(prim.get("center", [])) == 3 and len(prim.get("radii", [])) == 3:
            out["primitives"].append({
                "id": pid, "kind": "ellipsoid", "part": part,
                "center": [round(float(x), 4) for x in prim["center"]],
                "radii": [round(max(0.004, float(x)), 4) for x in prim["radii"]],
            })
    return out


def mannequin_to_primitives(doc: dict[str, Any]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Convert structured `mannequin.json` into analytic primitives for `orbit_guide.render_frame_analytic`."""
    d = validate_mannequin(doc)
    j = {k: np.asarray(v, dtype=np.float64) for k, v in d["joints"].items()}
    p = d["proportions"]
    hands = d["hands"]
    is_quad = d["archetype"] == "quadruped"

    prims: list[dict[str, Any]] = []

    def add_cap(part: str, a: np.ndarray, b: np.ndarray, r0: float, r1: float | None = None):
        prims.append({
            "kind": "capsule", "part": part,
            "a": a.astype(np.float64), "b": b.astype(np.float64),
            "r0": float(r0), "r1": float(r0 if r1 is None else r1),
        })

    def add_ell(part: str, center: np.ndarray, radii: tuple[float, float, float]):
        prims.append({
            "kind": "ellipsoid", "part": part,
            "center": center.astype(np.float64),
            "radii": np.array(radii, dtype=np.float64),
        })

    pelvis = 0.5 * (j["r_hip"] + j["l_hip"])
    chest = 0.5 * (j["r_shoulder"] + j["l_shoulder"])

    # Head & neck
    add_ell("head", j["head"], (p["head_rx"], p["head_ry"], p["head_rz"]))
    add_cap("torso", j["neck"], j["head"] - _norm(j["head"] - j["neck"]) * (p["head_ry"] * 0.45), p["neck"], p["neck"] * 0.9)

    # Torso & shoulders
    if is_quad:
        add_cap("torso", pelvis, chest, p["waist"], p["chest"])
        add_cap("torso", chest, j["neck"], p["chest"] * 0.85, p["neck"] * 1.2)
    else:
        add_cap("torso", pelvis + np.array([0.0, -0.02, 0.0]), chest + np.array([0.0, -0.04, 0.0]), p["waist"], p["chest"])
        add_cap("torso", j["r_shoulder"], j["l_shoulder"], p["shoulder_bridge"], p["shoulder_bridge"])
        for side, sgn in (("r", -1.0), ("l", 1.0)):
            rp = p["pauldron"]
            add_ell("torso", j[f"{side}_shoulder"] + np.array([sgn * 0.012, 0.004, 0.0]), (rp * 0.90, rp * 0.78, rp * 0.82))

    # Arms / front legs
    for side in ("r", "l"):
        sh, el, wr = j[f"{side}_shoulder"], j[f"{side}_elbow"], j[f"{side}_wrist"]
        ua_start = sh if is_quad else sh + 0.18 * (el - sh)
        add_cap(f"upperarm_{side}", ua_start, el, p["upperarm"] * 1.05, p["upperarm"] * 0.88)
        add_cap(f"forearm_{side}", el, wr, p["forearm"] * 1.02, p["forearm"] * 0.82)
        fa_dir = _norm(wr - el)
        if hands == "fists" or is_quad:
            rf = p["fist"]
            add_ell(f"forearm_{side}", wr + fa_dir * (rf * 0.9), (rf, rf * 1.02, rf))
        elif hands == "relaxed":
            # Five-fingered hands, palms to the body. Marked so a reference painted over this
            # mannequin can colour them as skin.
            for a, b, r0, r1 in relaxed_hand_capsules(
                el, wr, 1.0 if side == "l" else -1.0, float(d["height_m"]) / 1.72, float(d.get("hand_turn_deg", 0.0)),
            ):
                add_cap(f"forearm_{side}", a, b, r0, r1)
                prims[-1]["hand"] = True
        else:
            add_cap(f"forearm_{side}", wr, wr + fa_dir * 0.085, p["forearm"] * 0.88, p["forearm"] * 0.65)

    # Legs / hind legs (flat-footed sole resting level on floor plane + ankle-to-heel bridge)
    for side in ("r", "l"):
        hp, kn, ak, to = j[f"{side}_hip"], j[f"{side}_knee"], j[f"{side}_ankle"], j[f"{side}_toe"]
        add_cap(f"thigh_{side}", hp + np.array([0.0, -0.02, 0.0]), kn, p["thigh"], p["thigh"] * 0.74)
        add_cap(f"shin_{side}", kn, ak, p["shin"], p["shin"] * 0.72)
        if is_quad:
            add_cap(f"shin_{side}", ak + np.array([0.0, -0.012, -0.02]), to + np.array([0.0, 0.014, 0.0]), p["foot"], p["foot"] * 0.78)
        else:
            r_heel = p["foot"]
            r_toe = p["foot"] * 0.78
            sole_y = float(min(ak[1] - r_heel, to[1] - r_toe))
            heel_pt = np.array([ak[0], sole_y + r_heel, ak[2] - 0.02], dtype=np.float64)
            toe_pt = np.array([to[0], sole_y + r_toe, to[2]], dtype=np.float64)
            add_cap(f"shin_{side}", ak, heel_pt, p["shin"] * 0.72, r_heel * 0.92)
            add_cap(f"shin_{side}", heel_pt, toe_pt, r_heel, r_toe)

    # Declarative img2threejs-style extra blockout primitives (antlers, wings, shields, staves, skirts)
    for ep in d["primitives"]:
        if ep["kind"] == "capsule":
            add_cap(ep["part"], np.asarray(ep["a"], dtype=np.float64), np.asarray(ep["b"], dtype=np.float64), ep["r0"], ep["r1"])
        elif ep["kind"] == "ellipsoid":
            add_ell(ep["part"], np.asarray(ep["center"], dtype=np.float64), tuple(ep["radii"]))

    return j, prims


def compute_mannequin_framing(doc: dict[str, Any], prims: list[dict[str, Any]]) -> tuple[np.ndarray, float, float]:
    """Return `(target_xyz, ortho_scale, figure_height_m)` that guarantees zero clipping across all 360° orbit views."""
    # Collect representative (center, radius) spheres covering every primitive.
    spheres: list[tuple[np.ndarray, float]] = []
    y_min = 1e9
    y_max = -1e9
    z_min = 1e9
    z_max = -1e9
    for p in prims:
        if p["kind"] == "ellipsoid":
            c = np.asarray(p["center"], dtype=np.float64)
            r = np.asarray(p["radii"], dtype=np.float64)
            y_min = min(y_min, float(c[1] - r[1]))
            y_max = max(y_max, float(c[1] + r[1]))
            z_min = min(z_min, float(c[2] - r[2]))
            z_max = max(z_max, float(c[2] + r[2]))
            spheres.append((c, float(np.max(r))))
        else:
            a = np.asarray(p["a"], dtype=np.float64)
            b = np.asarray(p["b"], dtype=np.float64)
            r0, r1 = float(p["r0"]), float(p["r1"])
            y_min = min(y_min, float(a[1]) - r0, float(b[1]) - r1)
            y_max = max(y_max, float(a[1]) + r0, float(b[1]) + r1)
            z_min = min(z_min, float(a[2]) - r0, float(b[2]) - r1)
            z_max = max(z_max, float(a[2]) + r0, float(b[2]) + r1)
            spheres.append((a, r0))
            spheres.append((b, r1))

    fig_h = max(0.5, y_max - y_min)
    fr = doc.get("framing", {})
    fill = float(fr.get("fill_frac", FIGURE_FILL_FRAC))
    pitch_deg = float(fr.get("pitch_deg", DEFAULT_PITCH))
    off = np.asarray(fr.get("target_offset", [0.0, 0.0, 0.0]), dtype=np.float64)
    z_mid = 0.5 * (z_min + z_max) if doc.get("archetype") == "quadruped" else 0.0
    target = np.array([0.0, y_min + 0.5 * fig_h, z_mid], dtype=np.float64) + off

    # Check projected extents across 12 azimuths at the configured elevation pitch so wide
    # wings, antlers, or horizontal quadruped bodies never clip at any turntable angle.
    max_half_extent = 0.5 * fig_h
    for az_deg in range(0, 360, 30):
        cam = make_ortho_camera(float(az_deg), pitch_deg, target, 1.0)
        right = np.asarray(cam["right"], dtype=np.float64)
        up = np.asarray(cam["up"], dtype=np.float64)
        for c, rad in spheres:
            rel = c - target
            u = abs(float(np.dot(rel, right))) + rad
            v = abs(float(np.dot(rel, up))) + rad
            if u > max_half_extent:
                max_half_extent = u
            if v > max_half_extent:
                max_half_extent = v

    ortho_scale = (2.0 * max_half_extent) / fill
    return target, float(ortho_scale), float(fig_h)


def render_mannequin_gate(
    doc: dict[str, Any],
    out_png: Path,
    out_gate_json: Path | None = None,
    *,
    tile_size: int = 384,
) -> dict[str, Any]:
    """Render fast 4-panel framing & H3 depth gate sheet (`mannequin_check.png`) and compute metrics."""
    d = validate_mannequin(doc)
    joints, prims = mannequin_to_primitives(d)
    target, ortho_scale, fig_h = compute_mannequin_framing(d, prims)
    fr = d["framing"]
    pitch = float(fr["pitch_deg"])
    lighting = str(fr["lighting"])

    views = [
        ("Front (0°)", 0.0, pitch, "shaded"),
        ("Side (-90°)", -90.0, pitch, "shaded"),
        ("Back (-180°)", -180.0, pitch, "shaded"),
        ("H3 Linear Depth (0°)", 0.0, pitch, "depth"),
    ]

    sheet = Image.new("RGB", (tile_size * 4, tile_size), (22, 26, 34))
    clipped_pixels = 0
    max_fill_y = 0.0
    max_fill_x = 0.0

    for idx, (label, az, el, mode) in enumerate(views):
        cam = make_ortho_camera(az, el, target, ortho_scale)
        shaded, depth_u8, _, _ = render_frame_analytic(prims, cam, tile_size, lighting=lighting, backdrop=(28, 33, 44))
        fg = depth_u8 > 0
        if np.any(fg):
            ys, xs = np.nonzero(fg)
            max_fill_y = max(max_fill_y, float(ys.max() - ys.min() + 1) / tile_size)
            max_fill_x = max(max_fill_x, float(xs.max() - xs.min() + 1) / tile_size)
            border_hit = int(fg[0, :].sum() + fg[-1, :].sum() + fg[:, 0].sum() + fg[:, -1].sum())
            clipped_pixels += border_hit

        if mode == "depth":
            tile_im = Image.fromarray(np.stack([depth_u8, depth_u8, depth_u8], axis=-1), "RGB")
        else:
            tile_im = Image.fromarray(shaded, "RGB")

        dr = ImageDraw.Draw(tile_im)
        # Safe-framing guide box matching fill_frac
        pad = int(round(0.5 * (1.0 - float(fr["fill_frac"])) * tile_size))
        dr.rectangle([pad, pad, tile_size - 1 - pad, tile_size - 1 - pad], outline=(78, 205, 196), width=1)

        if mode == "shaded":
            proj = {k: project_point(v, cam, tile_size) for k, v in joints.items()}
            for a, b in HUMANOID_BONES:
                if a in proj and b in proj:
                    dr.line([proj[a][:2], proj[b][:2]], fill=(250, 95, 85), width=2)
            for x, y, _ in proj.values():
                dr.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 232, 80), outline=(15, 18, 24))

        dr.rectangle([0, 0, tile_size, 24], fill=(12, 15, 22))
        dr.text((8, 6), f"{label} · pitch {pitch:.0f}°", fill=(235, 242, 255))
        sheet.paste(tile_im, (idx * tile_size, 0))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)

    # Quantitative clearance & symmetry checks
    pelvis = 0.5 * (joints["r_hip"] + joints["l_hip"])
    r_clear = float(np.linalg.norm(joints["r_wrist"][[0, 2]] - pelvis[[0, 2]])) - d["proportions"]["waist"] - d["proportions"]["forearm"]
    l_clear = float(np.linalg.norm(joints["l_wrist"][[0, 2]] - pelvis[[0, 2]])) - d["proportions"]["waist"] - d["proportions"]["forearm"]
    arm_clear_cm = round(min(r_clear, l_clear) * 100.0, 2)

    sym_errs = []
    for base in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        rp, lp = joints[f"r_{base}"], joints[f"l_{base}"]
        mirrored_r = np.array([-rp[0], rp[1], rp[2]])
        sym_errs.append(float(np.linalg.norm(mirrored_r - lp)))
    sym_cm = round(max(sym_errs) * 100.0, 2) if sym_errs else 0.0

    warnings: list[str] = []
    if clipped_pixels > 0:
        warnings.append(f"silhouette touches frame border ({clipped_pixels} px)")
    if d["archetype"] != "quadruped" and arm_clear_cm < 1.0:
        warnings.append(f"wrists very close to waist ({arm_clear_cm:.1f} cm clearance)")
    if max_fill_y > 0.96 or max_fill_x > 0.96:
        warnings.append("tight framing margin (>96% canvas fill)")

    gate = {
        "spec": MANNEQUIN_SPEC,
        "archetype": d["archetype"],
        "source": d["source"],
        "figure_height_m": round(fig_h, 4),
        "ortho_scale": round(ortho_scale, 4),
        "pitch_deg": pitch,
        "fill_y_pct": round(max_fill_y * 100.0, 1),
        "fill_x_pct": round(max_fill_x * 100.0, 1),
        "clipped_pixels": int(clipped_pixels),
        "arm_torso_clearance_cm": arm_clear_cm,
        "symmetry_error_cm": sym_cm,
        "primitive_count": len(prims),
        "extra_primitives": len(d["primitives"]),
        "warnings": warnings,
        "gate": "pass" if not warnings else "warn",
    }
    if out_gate_json is not None:
        out_gate_json.parent.mkdir(parents=True, exist_ok=True)
        out_gate_json.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return gate


def build_orbit_guide_from_mannequin(
    mannequin_path: Path,
    guide_dir: Path,
    *,
    front_painting: Path | None = None,
    back_painting: Path | None = None,
    frames_override: int | None = None,
    size_override: int | None = None,
    backdrop: tuple[int, int, int] = DEFAULT_BACKDROP,
    encode_video: bool = True,
) -> dict[str, Any]:
    """Render full `shaded.mp4`, `depth.mp4`, `cameras.json`, and `guide_check.png` directly from `mannequin.json`."""
    d = validate_mannequin(json.loads(Path(mannequin_path).read_text(encoding="utf-8")))
    joints, prims = mannequin_to_primitives(d)
    target, ortho_scale, fig_h = compute_mannequin_framing(d, prims)
    fr = d["framing"]
    frames = int(frames_override or fr["frames"])
    size = int(size_override or fr["size"])
    pitch_deg = float(fr["pitch_deg"])
    path = str(fr["path"])
    lighting = str(fr["lighting"])

    guide_dir.mkdir(parents=True, exist_ok=True)
    shaded_dir = guide_dir / "shaded"
    depth_dir = guide_dir / "depth"
    shaded_dir.mkdir(exist_ok=True)
    depth_dir.mkdir(exist_ok=True)

    cams: list[dict[str, Any]] = []
    for f in range(frames):
        u = f * 72.0 / max(1, frames - 1)
        az = -5.0 * u
        el = pitch_deg if path == "level" else pitch_deg * abs(math.sin(math.pi * u / 36.0))
        cam = make_ortho_camera(az, el, target, ortho_scale)
        cam["frame"] = f
        shaded, depth_u8, _, _ = render_frame_analytic(prims, cam, size, lighting=lighting, backdrop=backdrop)
        Image.fromarray(shaded, "RGB").save(shaded_dir / f"{f:03d}.png")
        Image.fromarray(depth_u8, "L").save(depth_dir / f"{f:03d}.png")
        cams.append(cam)

    if encode_video:
        _encode_lossless_mp4(shaded_dir, guide_dir / "shaded.mp4")
        _encode_lossless_mp4(depth_dir, guide_dir / "depth.mp4")

    refs: dict[str, str] = {}
    back_f = frames // 2
    if front_painting is not None and front_painting.is_file():
        refs["front"] = prepare_reference_painting(
            front_painting, guide_dir / "ref_front.png", size=size, backdrop=backdrop,
            match_depth=depth_dir / "000.png",
        ).name
    if back_painting is not None and back_painting.is_file():
        refs["back"] = prepare_reference_painting(
            back_painting, guide_dir / "ref_back.png", size=size, backdrop=backdrop,
            match_depth=depth_dir / f"{back_f:03d}.png",
        ).name

    cameras_doc = {
        "spec": "puppet-orbit-guide/1",
        "mannequin_source": d["source"],
        "archetype": d["archetype"],
        "size": size,
        "frames": frames,
        "path": path,
        "pitch_deg": pitch_deg,
        "lighting": lighting,
        "hands": d["hands"],
        "backdrop": list(backdrop),
        "figure_height_m": round(fig_h, 5),
        "target": [round(float(x), 6) for x in target],
        "ortho_scale": round(float(ortho_scale), 6),
        "joints_m": {k: [round(float(x), 5) for x in v] for k, v in joints.items()},
        "refs": refs,
        "cameras": cams,
    }
    (guide_dir / "cameras.json").write_text(json.dumps(cameras_doc, indent=2) + "\n", encoding="utf-8")
    _write_guide_check(guide_dir, cameras_doc, joints, cams)

    sha = hashlib.sha256((guide_dir / "cameras.json").read_bytes()).hexdigest()[:16]
    summary = {
        "status": "ok",
        "guide_dir": str(guide_dir),
        "mannequin": str(mannequin_path),
        "frames": frames,
        "size": size,
        "pitch_deg": pitch_deg,
        "path": path,
        "lighting": lighting,
        "hands": d["hands"],
        "refs": refs,
        "guide_sha": sha,
    }
    (guide_dir / "guide.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Puppet Studio 3D Mannequin & Framing stage worker")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build", help="Generate or update orbit/guide/mannequin.json + framing gate sheet")
    p_b.add_argument("char_dir", type=Path)
    p_b.add_argument("--preset", default=None, help=f"Built-in preset ({', '.join(PRESETS)})")
    p_b.add_argument("--template", default=None, help="Existing template ID under templates/")
    p_b.add_argument("--from-scaffold", nargs="?", const="auto", default=None, help="Import joints from a rigged scaffold.glb (omit path to auto-detect under char_dir)")
    p_b.add_argument("--from-stick", nargs="?", const="auto", default=None, help="Import a static NPC's limbs from static_rig.py's stick (02-guide/wip/orbit-guide/fit-static.json; the default when the scaffold is the short chain)")
    p_b.add_argument("--pitch", type=float, default=DEFAULT_PITCH)
    p_b.add_argument("--hands", choices=HAND_MODES, default=None)
    p_b.add_argument("--spread-arms", type=float, default=0.0)
    p_b.add_argument("--hand-turn", type=float, default=None, help="Relaxed hands: degrees the hand is turned about the forearm, palm toward the back (0 = palm flat to the thigh)")

    p_g = sub.add_parser("gate", help="Re-render mannequin_check.png & gate metrics from existing mannequin.json")
    p_g.add_argument("char_dir", type=Path)

    p_r = sub.add_parser("render-guide", help="Render full orbit-guide (shaded.mp4 + depth.mp4 + cameras.json) from mannequin.json")
    p_r.add_argument("char_dir", type=Path)
    p_r.add_argument("--frames", type=int, default=None)
    p_r.add_argument("--size", type=int, default=None)
    p_r.add_argument("--backdrop", default=None, help="Optional R,G,B backdrop override (e.g. 128,128,128 or 255,0,255)")
    p_r.add_argument("--dagger-guide", action="store_true", help="Also mirror shaded.mp4 & depth.mp4 into rusty-dagger 02-guide/wip/orbit-guide/<size>/ layout")
    p_r.add_argument("--no-video", action="store_true")

    sub.add_parser("presets", help="List available mannequin presets and templates")

    args = ap.parse_args(argv)
    if args.cmd == "presets":
        print(json.dumps({"presets": list_presets(), "templates": list_templates()}, indent=2))
        return 0

    char_dir = args.char_dir.resolve()
    m_path = char_dir / MANNEQUIN_REL
    check_path = char_dir / MANNEQUIN_CHECK_REL
    gate_path = char_dir / MANNEQUIN_GATE_REL

    if args.cmd == "build":
        t0 = time.monotonic()
        from .parametric_proxy import build_rusty_human_mannequin, load_rusty_human_config

        if (
            load_rusty_human_config(char_dir) is not None
            and not args.from_scaffold
            and not args.template
            and not args.preset
        ):
            res = build_rusty_human_mannequin(char_dir, pitch_deg=args.pitch)
            res["seconds"] = round(time.monotonic() - t0, 2)
            print(json.dumps(res, indent=2))
            return 0
        if args.from_scaffold:
            if args.from_scaffold == "auto":
                scaf = next((p for p in (char_dir / "rig/scaffold.glb", char_dir / "02-guide/scaffold/scaffold.glb", char_dir / "orbit/vdtm/proxy.glb") if p.is_file()), None)
                if scaf is None:
                    raise SystemExit(f"No scaffold.glb found under {char_dir}")
            else:
                scaf = Path(args.from_scaffold)
            doc = mannequin_from_scaffold(scaf, pitch_deg=args.pitch, hands=args.hands or "open")
        elif args.template:
            doc = mannequin_from_template(args.template, spread_arms_deg=args.spread_arms, hands=args.hands or "fists", pitch_deg=args.pitch)
        elif args.preset:
            doc = mannequin_from_preset(args.preset, pitch_deg=args.pitch, hands=args.hands, spread_arms_deg=args.spread_arms)
        elif (char_dir / "rig/scaffold.glb").is_file():
            doc = mannequin_from_scaffold(char_dir / "rig/scaffold.glb", pitch_deg=args.pitch, hands=args.hands or "open")
        elif (char_dir / "02-guide/scaffold/scaffold.glb").is_file():
            scaf = char_dir / "02-guide/scaffold/scaffold.glb"
            stick = char_dir / "02-guide/wip/orbit-guide/fit-static.json"
            if args.from_stick or (_short_chain(scaf) and stick.is_file()):   # a static NPC: the limbs come from the stick
                doc = mannequin_from_stick(Path(args.from_stick) if args.from_stick and args.from_stick != "auto" else stick,
                                           char_dir / "02-guide/scaffold/scaffold.json", pitch_deg=args.pitch, hands=args.hands or "relaxed")
            else:
                doc = mannequin_from_scaffold(scaf, pitch_deg=args.pitch, hands=args.hands or "open")
        elif (char_dir / "generation.json").is_file():
            gen = json.loads((char_dir / "generation.json").read_text(encoding="utf-8"))
            tid = (gen.get("template") or {}).get("id")
            if tid and tid in list_templates():
                doc = mannequin_from_template(tid, spread_arms_deg=args.spread_arms, hands=args.hands or "fists", pitch_deg=args.pitch)
            else:
                doc = mannequin_from_preset("humanoid-neutral", pitch_deg=args.pitch, hands=args.hands, spread_arms_deg=args.spread_arms)
        else:
            doc = mannequin_from_preset("humanoid-neutral", pitch_deg=args.pitch, hands=args.hands, spread_arms_deg=args.spread_arms)

        if args.hand_turn is not None:
            doc["hand_turn_deg"] = float(args.hand_turn)
            doc = validate_mannequin(doc)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        gate = render_mannequin_gate(doc, check_path, gate_path)
        print(json.dumps({"status": "ok", "mannequin": str(m_path), "seconds": round(time.monotonic() - t0, 2), "gate": gate}, indent=2))
        return 0

    if args.cmd == "gate":
        if not m_path.is_file():
            raise SystemExit(f"mannequin.json not found at {m_path}")
        doc = validate_mannequin(json.loads(m_path.read_text(encoding="utf-8")))
        m_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        gate = render_mannequin_gate(doc, check_path, gate_path)
        print(json.dumps({"status": "ok", "mannequin": str(m_path), "gate": gate}, indent=2))
        return 0

    if args.cmd == "render-guide":
        from .parametric_proxy import load_rusty_human_config, render_rusty_human_guide

        front = next((p for p in (
            char_dir / "01-concept/wip/cut/front-cut.png",
            char_dir / "01-concept/approved/front.png",
            char_dir / "source.png",
            char_dir / "orbit/guide/ref_front.png",
        ) if p.is_file()), None)
        bd = DEFAULT_BACKDROP
        if args.backdrop:
            parts = [int(x.strip()) for x in str(args.backdrop).split(",")]
            if len(parts) == 3:
                bd = (parts[0], parts[1], parts[2])
        elif args.dagger_guide:
            bd = (128, 128, 128)
        if load_rusty_human_config(char_dir) is not None:
            res = render_rusty_human_guide(
                char_dir,
                frames_override=args.frames,
                size_override=args.size,
                backdrop=bd,
                encode_video=not args.no_video,
                front_painting=front,
            )
            print(json.dumps(res, indent=2))
            return 0
        if not m_path.is_file():
            raise SystemExit(f"mannequin.json not found at {m_path}; run `mannequin build` first.")
        back = next((p for p in (
            char_dir / "01-concept/wip/cut/back-cut.png",
            char_dir / "01-concept/approved/back.png",
        ) if p.is_file()), None)
        res = build_orbit_guide_from_mannequin(
            m_path, char_dir / "orbit/guide",
            front_painting=front, back_painting=back,
            frames_override=args.frames, size_override=args.size,
            backdrop=bd, encode_video=not args.no_video,
        )
        if args.dagger_guide:
            import shutil
            sz = int(res["size"])
            dg_root = char_dir / "02-guide/wip/orbit-guide" / str(sz)
            (dg_root / "stick-L11").mkdir(parents=True, exist_ok=True)
            (dg_root / "stick").mkdir(parents=True, exist_ok=True)
            if (char_dir / "orbit/guide/shaded.mp4").is_file():
                shutil.copy2(char_dir / "orbit/guide/shaded.mp4", dg_root / "stick-L11/shaded.mp4")
            if (char_dir / "orbit/guide/depth.mp4").is_file():
                shutil.copy2(char_dir / "orbit/guide/depth.mp4", dg_root / "stick/depth.mp4")
            shutil.copy2(char_dir / "orbit/guide/cameras.json", dg_root / "cameras.json")
            res["dagger_guide_dir"] = str(dg_root)
        print(json.dumps(res, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
