"""Per-part bone-local 3D view-bank animator and sprite-sheet baker (`orbit_bake.py`).

Drives one 3D skeleton through reusable 3D clips (`walk`, `idle`, `attack`, `recoil`, `turn360`),
selects each rigid part's sprite by camera direction in that bone's local 3D frame (with angular
hysteresis and occlusion filtering), sorts all parts and an optional 3D-oriented weapon dynamically
by live 3D depth, and bakes either:
  - standard `puppet-studio` transparent RGBA sprite sheets (`sheet.png`, `sheet.json`,
    `sheet-manifest.json`, `frames/`) ready for `tales puppet export-sheet`
  - modular wardrobe/head mixes (swapping part banks from shared-guide orbit runs)
  - optional preview MP4s for visual review.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
from PIL import Image

from .orbit import (
    FACING_NAMES,
    FACING_YAWS,
    ORBIT_DIR,
    bone_local_frame,
    entry_anchor_attached,
    part_anchors_3d,
)
from .orbit_guide import ORBIT_PARTS, make_ortho_camera, project_point
from .segment import border_chroma_key, key_green_pockets

CLIPS = ("walk", "idle", "attack", "recoil", "turn360")
CLIP_DEFAULTS = {
    "walk": {"frames": 16, "fps": 12, "loop": True},
    "idle": {"frames": 16, "fps": 12, "loop": True},
    "attack": {"frames": 18, "fps": 16, "loop": False},
    "recoil": {"frames": 14, "fps": 14, "loop": False},
    "turn360": {"frames": 48, "fps": 24, "loop": True},
}
OUTFIT_DEFAULT_PARTS = (
    "torso",
    "upperarm_r", "forearm_r",
    "upperarm_l", "forearm_l",
    "thigh_r", "shin_r",
    "thigh_l", "shin_l",
)


# --- 3D math & FK ----------------------------------------------------------------------------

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


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _swing_fwd(deg: float) -> np.ndarray:
    return _rot_x(-deg)


def _ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def pose_skeleton_3d(
    rest: dict[str, np.ndarray],
    p: dict[str, float],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Hierarchical 3D FK pose evaluator returning `(posed_joints, part_rotations, sword_3d)`."""
    pelvis0 = 0.5 * (rest["r_hip"] + rest["l_hip"])
    root_shift = np.array([p.get("root_x", 0.0), p.get("bob_y", 0.0), p.get("root_z", 0.0)], dtype=np.float64)
    R_root = _rot_y(p.get("root_yaw", 0.0))
    pelvis = pelvis0 + root_shift

    R_torso = R_root @ _rot_y(p.get("torso_yaw", 0.0)) @ _rot_x(p.get("torso_pitch", 0.0)) @ _rot_z(p.get("torso_roll", 0.0))
    R_head = R_torso @ _rot_y(p.get("head_yaw", 0.0)) @ _rot_x(p.get("head_pitch", 0.0))

    j: dict[str, np.ndarray] = {
        "neck": pelvis + R_torso @ (rest["neck"] - pelvis0),
        "r_shoulder": pelvis + R_torso @ (rest["r_shoulder"] - pelvis0),
        "l_shoulder": pelvis + R_torso @ (rest["l_shoulder"] - pelvis0),
        "r_hip": pelvis + R_root @ (rest["r_hip"] - pelvis0),
        "l_hip": pelvis + R_root @ (rest["l_hip"] - pelvis0),
    }
    j["head"] = j["neck"] + R_head @ (rest["head"] - rest["neck"])

    part_R: dict[str, np.ndarray] = {"torso": R_torso, "head": R_head}
    for side, sgn in (("r", -1.0), ("l", 1.0)):
        R_ua = (
            R_torso
            @ _rot_y(p.get(f"arm_{side}_yaw", 0.0))
            @ _swing_fwd(p.get(f"arm_{side}_fwd", 0.0))
            @ _rot_z(sgn * p.get(f"arm_{side}_out", 0.0))
        )
        R_fa = (
            R_ua
            @ _swing_fwd(p.get(f"elbow_{side}_flex", 0.0))
            @ _rot_y(p.get(f"forearm_{side}_twist", 0.0))
            @ _rot_z(sgn * p.get(f"elbow_{side}_out", 0.0))
        )
        j[f"{side}_elbow"] = j[f"{side}_shoulder"] + R_ua @ (rest[f"{side}_elbow"] - rest[f"{side}_shoulder"])
        j[f"{side}_wrist"] = j[f"{side}_elbow"] + R_fa @ (rest[f"{side}_wrist"] - rest[f"{side}_elbow"])
        part_R[f"upperarm_{side}"] = R_ua
        part_R[f"forearm_{side}"] = R_fa

    for side, sgn in (("r", -1.0), ("l", 1.0)):
        R_th = R_root @ _swing_fwd(p.get(f"thigh_{side}_fwd", 0.0)) @ _rot_z(sgn * p.get(f"thigh_{side}_out", 0.0))
        R_sh = R_th @ _swing_fwd(-p.get(f"knee_{side}_bend", 0.0))
        j[f"{side}_knee"] = j[f"{side}_hip"] + R_th @ (rest[f"{side}_knee"] - rest[f"{side}_hip"])
        j[f"{side}_ankle"] = j[f"{side}_knee"] + R_sh @ (rest[f"{side}_ankle"] - rest[f"{side}_knee"])
        j[f"{side}_toe"] = j[f"{side}_ankle"] + R_sh @ (rest[f"{side}_toe"] - rest[f"{side}_ankle"])
        part_R[f"thigh_{side}"] = R_th
        part_R[f"shin_{side}"] = R_sh

    rest_low = min(float(rest["r_ankle"][1]), float(rest["l_ankle"][1]))
    cur_low = min(float(j["r_ankle"][1]), float(j["l_ankle"][1]))
    if p.get("ground_pin", 1.0) > 0.5:
        dy = (rest_low - cur_low) + p.get("bob_y", 0.0)
        shift = np.array([0.0, dy, 0.0], dtype=np.float64)
        for k in j:
            j[k] = j[k] + shift

    R_wep = part_R["forearm_l"] @ _rot_x(p.get("sword_pitch", 0.0)) @ _rot_y(p.get("sword_yaw", 0.0)) @ _rot_z(p.get("sword_roll", 0.0))
    l_fist = j["l_wrist"] + 0.16 * (j["l_wrist"] - j["l_elbow"])
    blade_dir_0 = _norm(np.array([0.12, 0.72, 0.68]))
    blade_flat_0 = _norm(np.cross(blade_dir_0, np.array([0.0, 0.0, 1.0])))
    sword_3d = {
        "grip": l_fist,
        "dir": R_wep @ blade_dir_0,
        "flat": R_wep @ blade_flat_0,
        "len": 0.92,
        "pommel": -0.18,
    }
    return j, part_R, sword_3d


# --- Built-in 3D clips -----------------------------------------------------------------------

def sample_clip_pose(clip: str, u: float, root_yaw: float = 0.0) -> dict[str, float]:
    """Return 3D FK pose parameters for normalized phase `u` in [0, 1)."""
    if clip == "walk":
        s = math.sin(2.0 * math.pi * u)
        c = math.cos(2.0 * math.pi * u)
        return {
            "root_yaw": root_yaw,
            "torso_yaw": -9.0 * s,
            "torso_pitch": 4.0 + 2.0 * abs(s),
            "head_yaw": 7.0 * s,
            "arm_r_out": -10.0, "arm_r_fwd": -28.0 * s + 4.0, "elbow_r_flex": 12.0 + 14.0 * max(0.0, -s),
            "arm_l_out": -6.0, "arm_l_fwd": 26.0 * s + 10.0, "elbow_l_flex": 18.0 + 12.0 * max(0.0, s),
            "thigh_r_out": -4.0, "thigh_r_fwd": 28.0 * s, "knee_r_bend": 6.0 + 38.0 * max(0.0, c),
            "thigh_l_out": -4.0, "thigh_l_fwd": -28.0 * s, "knee_l_bend": 6.0 + 38.0 * max(0.0, -c),
            "bob_y": -0.025 * abs(s),
            "sword_pitch": -18.0 + 8.0 * s,
        }
    if clip == "idle":
        s = math.sin(2.0 * math.pi * u)
        return {
            "root_yaw": root_yaw,
            "torso_yaw": 3.0 * s, "torso_pitch": 4.0 + 1.5 * s,
            "head_yaw": -2.5 * s, "head_pitch": -1.5 * s,
            "arm_r_out": -8.0, "arm_r_fwd": 8.0 + 3.0 * s, "elbow_r_flex": 14.0,
            "arm_l_out": -4.0, "arm_l_fwd": 12.0 - 3.0 * s, "elbow_l_flex": 16.0,
            "thigh_r_out": -3.0, "thigh_r_fwd": 6.0, "knee_r_bend": 12.0,
            "thigh_l_out": -3.0, "thigh_l_fwd": -4.0, "knee_l_bend": 10.0,
            "bob_y": -0.012 * (0.5 + 0.5 * s),
            "sword_pitch": -14.0 + 3.0 * s,
        }
    if clip == "attack":
        base = {
            "root_yaw": root_yaw,
            "torso_yaw": -10.0, "torso_pitch": 6.0, "torso_roll": 0.0,
            "head_yaw": 10.0, "head_pitch": -3.0,
            "arm_r_out": -6.0, "arm_r_fwd": 12.0, "arm_r_yaw": 0.0, "elbow_r_flex": 20.0,
            "arm_l_out": 4.0, "arm_l_fwd": 16.0, "arm_l_yaw": 0.0, "elbow_l_flex": 18.0,
            "thigh_r_fwd": 14.0, "knee_r_bend": 18.0, "thigh_r_out": -2.0,
            "thigh_l_fwd": -10.0, "knee_l_bend": 16.0, "thigh_l_out": -2.0,
            "root_z": 0.0, "bob_y": -0.02,
            "sword_pitch": -10.0, "sword_yaw": 0.0, "sword_roll": 0.0,
        }
        windup = {
            "root_yaw": root_yaw,
            "torso_yaw": 44.0, "torso_pitch": -12.0, "torso_roll": -8.0,
            "head_yaw": -38.0, "head_pitch": 6.0,
            "arm_r_out": 10.0, "arm_r_fwd": 46.0, "arm_r_yaw": -20.0, "elbow_r_flex": 34.0,
            "arm_l_out": 52.0, "arm_l_fwd": -68.0, "arm_l_yaw": 26.0, "elbow_l_flex": 42.0,
            "thigh_r_fwd": 22.0, "knee_r_bend": 26.0, "thigh_r_out": 0.0,
            "thigh_l_fwd": -20.0, "knee_l_bend": 22.0, "thigh_l_out": 0.0,
            "root_z": -0.10, "bob_y": -0.04,
            "sword_pitch": -52.0, "sword_yaw": -20.0, "sword_roll": 25.0,
        }
        strike = {
            "root_yaw": root_yaw,
            "torso_yaw": -42.0, "torso_pitch": 18.0, "torso_roll": 8.0,
            "head_yaw": 38.0, "head_pitch": -8.0,
            "arm_r_out": 14.0, "arm_r_fwd": -38.0, "arm_r_yaw": 12.0, "elbow_r_flex": 25.0,
            "arm_l_out": 8.0, "arm_l_fwd": 78.0, "arm_l_yaw": -10.0, "elbow_l_flex": 6.0,
            "thigh_r_fwd": -18.0, "knee_r_bend": 14.0, "thigh_r_out": 0.0,
            "thigh_l_fwd": 32.0, "knee_l_bend": 30.0, "thigh_l_out": 0.0,
            "root_z": 0.16, "bob_y": -0.06,
            "sword_pitch": 44.0, "sword_yaw": -18.0, "sword_roll": -25.0,
        }

        def lerp_d(a, b, t):
            return {k: a[k] + (b[k] - a[k]) * t for k in a}

        if u < 0.12:
            return base
        if u < 0.46:
            return lerp_d(base, windup, _ease_in_out((u - 0.12) / 0.34))
        if u < 0.56:
            return lerp_d(windup, strike, _ease_out_cubic((u - 0.46) / 0.10))
        if u < 0.70:
            return lerp_d(strike, base, 0.08 * ((u - 0.56) / 0.14))
        return lerp_d(lerp_d(strike, base, 0.08), base, _ease_in_out((u - 0.70) / 0.30))
    if clip == "recoil":
        t = _ease_out_cubic(u / 0.28) if u < 0.28 else (1.0 - _ease_in_out((u - 0.28) / 0.72))
        return {
            "root_yaw": root_yaw,
            "torso_yaw": 16.0 * t, "torso_pitch": -18.0 * t,
            "head_yaw": -12.0 * t, "head_pitch": -14.0 * t,
            "arm_r_out": -4.0 + 18.0 * t, "arm_r_fwd": 10.0 - 28.0 * t, "elbow_r_flex": 18.0 + 20.0 * t,
            "arm_l_out": 2.0 + 22.0 * t, "arm_l_fwd": 14.0 - 32.0 * t, "elbow_l_flex": 18.0 + 24.0 * t,
            "thigh_r_fwd": 10.0 * t, "knee_r_bend": 12.0 + 18.0 * t,
            "thigh_l_fwd": -12.0 * t, "knee_l_bend": 10.0 + 16.0 * t,
            "root_z": -0.10 * t, "bob_y": -0.04 * t,
            "sword_pitch": -25.0 * t,
        }
    if clip == "turn360":
        return sample_clip_pose("walk", (u * 2.0) % 1.0, root_yaw=root_yaw + 360.0 * u)
    raise ValueError(f"Unknown orbit clip {clip!r}; expected one of {CLIPS}")


# --- View Bank Loader (with Modular Outfit / Head Swaps) -------------------------------------

def _premultiply(im: Image.Image) -> Image.Image:
    arr = np.asarray(im.convert("RGBA"), dtype=np.float32)
    a = arr[..., 3:4] / 255.0
    pm = np.concatenate([arr[..., :3] * a, arr[..., 3:4]], axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(pm, "RGBA")


def load_weapon_sprite(weapon_path: Path, grip_x: float = 0.5, grip_y: float = 0.81) -> tuple[Image.Image, tuple[float, float]]:
    """Chroma-key a standalone weapon PNG and compute normalized grip coordinates inside its tight crop."""
    raw = Image.open(weapon_path).convert("RGBA")
    rgba = key_green_pockets(border_chroma_key(raw), edge_px=2)
    arr = np.asarray(rgba)
    ys, xs = np.nonzero(arr[..., 3] > 20)
    if len(ys) == 0:
        raise ValueError(f"Weapon image {weapon_path} is empty after chroma-keying.")
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    crop = rgba.crop((x0, y0, x1, y1))
    gx = (grip_x * raw.width - x0) / crop.width
    gy = (grip_y * raw.height - y0) / crop.height
    return _premultiply(crop), (gx, gy)


class OrbitViewBank:
    """Loaded 24-angle part view bank, supporting modular per-part bank overrides (outfits / heads)."""

    def __init__(self, bank_dir: Path, overrides: dict[str, Path] | None = None):
        self.bank_dir = bank_dir
        self.manifest = json.loads((bank_dir / "manifest.json").read_text())
        self.size = int(self.manifest["size"])
        self.pitch_deg = float(self.manifest["pitch_deg"])
        self.target = np.array(self.manifest["target"], dtype=np.float64)
        self.ortho_scale = float(self.manifest["ortho_scale"])
        self.rest_joints = {k: np.array(v, dtype=np.float64) for k, v in self.manifest["joints_m"].items()}
        self.rest_anchors = part_anchors_3d(self.rest_joints)
        self.rest_frames = {p: bone_local_frame(*self.rest_anchors[p]) for p in ORBIT_PARTS}

        self.images: dict[str, Image.Image] = {}
        self.entries: dict[str, list[dict[str, Any]]] = {}
        self.clean_entries: dict[str, list[dict[str, Any]]] = {}

        override_manifests: dict[Path, dict[str, Any]] = {}
        for p in ORBIT_PARTS:
            src_dir = bank_dir
            src_manifest = self.manifest
            if overrides and p in overrides:
                src_dir = overrides[p]
                if src_dir not in override_manifests:
                    override_manifests[src_dir] = json.loads((src_dir / "manifest.json").read_text())
                src_manifest = override_manifests[src_dir]

            raw = src_manifest["parts"][p]
            tagged = []
            for e in raw:
                key = f"{src_dir}::{e['file']}"
                if key not in self.images:
                    self.images[key] = _premultiply(Image.open(src_dir / e["file"]))
                tagged.append({**e, "_img_key": key})
            self.entries[p] = tagged
            max_vis = max((e["visibility"] for e in tagged), default=0.0)
            if p in ("torso", "head"):
                clean = tagged
            elif p.startswith("forearm"):
                clean = [
                    e for e in tagged
                    if e["visibility"] >= max(0.45, 0.62 * max_vis)
                    and e.get("torso_overlap", 0.0) <= 0.45
                    and entry_anchor_attached(e, margin_px=2.0)
                ]
                if len(clean) < 6:
                    clean = [e for e in tagged if e["visibility"] >= max(0.35, 0.50 * max_vis) and entry_anchor_attached(e, margin_px=4.0)]
            elif p.startswith("upperarm"):
                clean = [
                    e for e in tagged
                    if e["visibility"] >= max(0.45, 0.62 * max_vis) and e.get("torso_overlap", 0.0) <= 0.45
                ]
                if len(clean) < 6:
                    clean = [e for e in tagged if e["visibility"] >= max(0.35, 0.50 * max_vis)]
            elif p.startswith("shin"):
                clean = [
                    e for e in tagged
                    if e["visibility"] >= max(0.55, 0.70 * max_vis) and entry_anchor_attached(e, margin_px=2.0)
                ]
                if len(clean) < 6:
                    clean = [e for e in tagged if e["visibility"] >= max(0.45, 0.55 * max_vis) and entry_anchor_attached(e, margin_px=4.0)]
            else:
                clean = [
                    e for e in tagged
                    if e["visibility"] >= max(0.45, 0.60 * max_vis) and entry_anchor_attached(e, margin_px=4.0)
                ]
            self.clean_entries[p] = clean or tagged

    def select_best(
        self,
        part: str,
        d_live: np.ndarray,
        *,
        prev_frame: int | None = None,
        hysteresis: float = 0.025,
        allow_mirror_pair: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        """Select best view-bank entry for live bone-local camera vector `d_live`."""
        best_score = -1e9
        best_entry = self.clean_entries[part][0]
        best_flip = False

        def scan(entries: list[dict[str, Any]], flip: bool, penalty: float) -> None:
            nonlocal best_score, best_entry, best_flip
            for e in entries:
                lv = np.asarray(e["local_view"], dtype=np.float64)
                if flip:
                    lv = np.array([-lv[0], lv[1], lv[2]], dtype=np.float64)
                score = float(np.dot(d_live, lv)) - penalty
                if not flip and prev_frame is not None and e["frame"] == prev_frame:
                    score += hysteresis
                if score > best_score:
                    best_score = score
                    best_entry = e
                    best_flip = flip

        scan(self.clean_entries[part], flip=False, penalty=0.0)
        if allow_mirror_pair and part.endswith(("_r", "_l")):
            other = part[:-2] + ("_l" if part.endswith("_r") else "_r")
            scan(self.clean_entries[other], flip=True, penalty=0.04)
        return best_entry, best_flip


# --- Compositing & Frame Rendering -----------------------------------------------------------

def _over_premultiplied(canvas_pm: np.ndarray, src_pm: np.ndarray) -> np.ndarray:
    a = src_pm[..., 3:4] / 255.0
    out = src_pm + canvas_pm * (1.0 - a)
    return out


def _warp_part_pm(
    canvas_pm: np.ndarray,
    sprite_pm: Image.Image,
    anchor_local: tuple[float, float],
    src_angle: float,
    src_len: float,
    dst_anchor: tuple[float, float],
    dst_angle: float,
    dst_len: float,
    canvas_scale: float,
    scale_along_limits: tuple[float, float],
    flip_x: bool = False,
) -> np.ndarray:
    if flip_x:
        sprite_pm = sprite_pm.transpose(Image.FLIP_LEFT_RIGHT)
        anchor_local = (sprite_pm.width - anchor_local[0], anchor_local[1])
        src_angle = math.pi - src_angle

    s_along = dst_len / max(src_len * canvas_scale, 4.0)
    s_along = max(scale_along_limits[0], min(scale_along_limits[1], s_along))
    su = canvas_scale * s_along
    sv = canvas_scale

    cs, ss = math.cos(-src_angle), math.sin(-src_angle)
    cd, sd = math.cos(dst_angle), math.sin(dst_angle)
    F = np.array([[cd, -sd], [sd, cd]]) @ np.diag([su, sv]) @ np.array([[cs, -ss], [ss, cs]])
    Finv = np.linalg.inv(F)
    off = np.array(anchor_local) - Finv @ np.array(dst_anchor)
    coeffs = (Finv[0, 0], Finv[0, 1], off[0], Finv[1, 0], Finv[1, 1], off[1])

    h, w = canvas_pm.shape[:2]
    warped = sprite_pm.transform((w, h), Image.AFFINE, coeffs, resample=Image.BICUBIC)
    return _over_premultiplied(canvas_pm, np.asarray(warped, dtype=np.float32))


def _warp_weapon_pm(
    canvas_pm: np.ndarray,
    weapon_pm: Image.Image,
    grip_uv: tuple[float, float],
    sword_3d: dict[str, Any],
    cam: dict[str, Any],
    size: int,
) -> np.ndarray:
    grip = sword_3d["grip"]
    tip = grip + sword_3d["dir"] * sword_3d["len"]
    gx, gy, _ = project_point(grip, cam, size)
    tx, ty, _ = project_point(tip, cam, size)
    ang = math.atan2(ty - gy, tx - gx)
    proj_len = math.hypot(tx - gx, ty - gy)
    px_per_m = size / float(cam["ortho_scale"])
    full_blade_px = sword_3d["len"] * px_per_m
    src_gx = grip_uv[0] * weapon_pm.width
    src_gy = grip_uv[1] * weapon_pm.height
    base_scale = full_blade_px / max(src_gy, 10.0)
    fore = max(0.24, min(1.15, proj_len / max(full_blade_px, 1.0)))
    v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
    flat_vis = abs(float(np.dot(sword_3d["flat"], v_to_cam)))
    width_scale = 0.42 + 0.58 * flat_vis

    su = base_scale * fore
    sv = base_scale * width_scale
    src_ang = -math.pi / 2.0
    cs, ss = math.cos(-src_ang), math.sin(-src_ang)
    cd, sd = math.cos(ang), math.sin(ang)
    F = np.array([[cd, -sd], [sd, cd]]) @ np.diag([su, sv]) @ np.array([[cs, -ss], [ss, cs]])
    Finv = np.linalg.inv(F)
    off = np.array([src_gx, src_gy]) - Finv @ np.array([gx, gy])
    coeffs = (Finv[0, 0], Finv[0, 1], off[0], Finv[1, 0], Finv[1, 1], off[1])
    h, w = canvas_pm.shape[:2]
    warped = weapon_pm.transform((w, h), Image.AFFINE, coeffs, resample=Image.BICUBIC)
    return _over_premultiplied(canvas_pm, np.asarray(warped, dtype=np.float32))


def render_pose(
    bank: OrbitViewBank,
    pose_params: dict[str, float],
    *,
    cam_az_deg: float = 0.0,
    size: int = 320,
    ortho_pad: float = 1.18,
    prev_choices: dict[str, int] | None = None,
    weapon: tuple[Image.Image, tuple[float, float]] | None = None,
) -> tuple[Image.Image, dict[str, int], tuple[float, float]]:
    """Render one transparent straight-alpha RGBA frame from the view bank.

    Returns `(rgba_image, active_part_frames, foot_anchor_xy)`.
    """
    cam = make_ortho_camera(cam_az_deg, bank.pitch_deg, bank.target, bank.ortho_scale * ortho_pad)
    v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
    j_pose, part_R, sword_3d = pose_skeleton_3d(bank.rest_joints, pose_params)
    anchors_pose = part_anchors_3d(j_pose)
    canvas_scale = (size / bank.size) / ortho_pad

    draw_items = []
    new_choices: dict[str, int] = {}
    for p in ORBIT_PARTS:
        pa, pb, _ = anchors_pose[p]
        ax, ay, az = project_point(pa, cam, size)
        bx, by, bz = project_point(pb, cam, size)
        mid_z = 0.5 * (az + bz)
        if p == "head":
            mid_z += 0.03
        elif p == "torso":
            mid_z -= 0.01
        elif p.startswith("forearm"):
            mid_z += 0.02

        d_live = bank.rest_frames[p] @ (part_R[p].T @ v_to_cam)
        prev_f = prev_choices.get(p) if prev_choices else None
        entry, flip_x = bank.select_best(p, d_live, prev_frame=prev_f)
        new_choices[p] = int(entry["frame"])
        draw_items.append((mid_z, "part", p, entry, flip_x, (ax, ay), (bx, by)))

    if weapon is not None:
        grip = sword_3d["grip"]
        mid_b = grip + sword_3d["dir"] * (0.35 * sword_3d["len"])
        _, _, zg = project_point(grip, cam, size)
        _, _, zm = project_point(mid_b, cam, size)
        draw_items.append((0.65 * zg + 0.35 * zm - 0.01, "weapon", "weapon", None, False, None, None))

    draw_items.sort(key=lambda it: it[0])
    canvas_pm = np.zeros((size, size, 4), dtype=np.float32)
    for _, kind, p, entry, flip_x, a_px, b_px in draw_items:
        if kind == "weapon" and weapon is not None:
            canvas_pm = _warp_weapon_pm(canvas_pm, weapon[0], weapon[1], sword_3d, cam, size)
        else:
            sprite_pm = bank.images[entry["_img_key"]]
            ax, ay = a_px
            bx, by = b_px
            dst_ang = math.atan2(by - ay, bx - ax)
            dst_len = math.hypot(bx - ax, by - ay)
            limits = (0.96, 1.04) if p in ("torso", "head") else (0.76, 1.22)
            canvas_pm = _warp_part_pm(
                canvas_pm, sprite_pm, tuple(entry["anchor_local"]), float(entry["angle_rad"]),
                float(entry["length_px"]), (ax, ay), dst_ang, dst_len, canvas_scale, limits, flip_x=flip_x,
            )

    # Unpremultiply cleanly to straight RGBA
    a = canvas_pm[..., 3:4]
    safe_a = np.where(a > 1e-3, a, 1.0)
    rgb = np.where(a > 1e-3, canvas_pm[..., :3] * (255.0 / safe_a), 0.0)
    out = np.concatenate([rgb, a], axis=-1).clip(0, 255).astype(np.uint8)

    # Footpoint anchor: midpoint between ground projection of rest feet
    feet_3d = np.array([
        0.5 * (bank.rest_joints["r_ankle"][0] + bank.rest_joints["l_ankle"][0]),
        0.0,
        0.5 * (bank.rest_joints["r_ankle"][2] + bank.rest_joints["l_ankle"][2]),
    ], dtype=np.float64)
    fx, fy, _ = project_point(feet_3d, cam, size)
    return Image.fromarray(out, "RGBA"), new_choices, (fx, fy)


# --- Sprite-Sheet Packing & Baking -----------------------------------------------------------

def bake_orbit_sheet(
    char_dir: Path,
    *,
    clip: str = "walk",
    facing: str = "all8",
    height: int = 160,
    frames_count: int | None = None,
    fps: int | None = None,
    bank_dir: Path | None = None,
    outfit_bank: Path | None = None,
    outfit_parts: tuple[str, ...] = OUTFIT_DEFAULT_PARTS,
    head_bank: Path | None = None,
    weapon_path: Path | None = None,
    out_dir: Path | None = None,
    preview_mp4: Path | None = None,
) -> dict[str, Any]:
    """Bake an orbit view-bank animation into standard `puppet-studio` transparent RGBA sprite sheet + JSON-Hash."""
    if clip not in CLIPS:
        raise ValueError(f"Unknown clip {clip!r}; expected one of {CLIPS}")
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    overrides: dict[str, Path] = {}
    if outfit_bank is not None:
        ob = (outfit_bank / ORBIT_DIR / "bank") if (outfit_bank / ORBIT_DIR / "bank").exists() else outfit_bank
        for p in outfit_parts:
            overrides[p] = ob
    if head_bank is not None:
        hb = (head_bank / ORBIT_DIR / "bank") if (head_bank / ORBIT_DIR / "bank").exists() else head_bank
        overrides["head"] = hb

    bank = OrbitViewBank(b_dir, overrides=overrides or None)
    weapon = load_weapon_sprite(weapon_path) if weapon_path is not None else None

    spec_def = CLIP_DEFAULTS[clip]
    n_frames = frames_count or int(spec_def["frames"])
    use_fps = fps or int(spec_def["fps"])

    if facing == "all8":
        facings_to_render = list(zip(FACING_NAMES, FACING_YAWS))
    elif facing in FACING_NAMES:
        i = FACING_NAMES.index(facing)
        facings_to_render = [(FACING_NAMES[i], FACING_YAWS[i])]
    else:
        raise ValueError(f"facing must be 'all8' or one of {FACING_NAMES}, not {facing!r}")

    # Render at crisp supersampled resolution, then tight-crop union and scale to target `height`
    render_sz = max(256, int(round(height * 1.6)))
    raw_frames: list[tuple[str, int, Image.Image, tuple[float, float]]] = []
    for fname, az in facings_to_render:
        prev: dict[str, int] = {}
        for fi in range(n_frames):
            u = fi / float(n_frames)
            pose = sample_clip_pose(clip, u)
            im, prev, anchor = render_pose(bank, pose, cam_az_deg=az, size=render_sz, prev_choices=prev, weapon=weapon)
            raw_frames.append((fname, fi, im, anchor))

    # Tight union bbox across all rendered frames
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

    # Shelf-pack uniform grid into `sheet.png` + `sheet.json` + `frames/`
    target_dir = out_dir or (char_dir / "baked" / f"orbit_{clip}_{facing}")
    if target_dir.exists():
        shutil.rmtree(target_dir)
    frames_out = target_dir / "frames"
    frames_out.mkdir(parents=True)

    cols = n_frames if facing == "all8" else min(8, len(raw_frames))
    rows = math.ceil(len(raw_frames) / cols)
    sheet = Image.new("RGBA", (cols * fw, rows * fh), (0, 0, 0, 0))
    tp_frames: dict[str, Any] = {}
    manifest_frames: list[dict[str, Any]] = []
    clip_ranges: dict[str, list[int]] = {}
    per_facing_frames: dict[str, list[tuple[int, Image.Image, float, float]]] = {}
    anchor_px = [0, fh - 1]

    for idx, (fname, fi, im, (fx, fy)) in enumerate(raw_frames):
        cropped = im.crop((x0, y0, x1, y1)).resize((fw, fh), Image.LANCZOS)
        frame_name = f"{char_dir.name}/{clip}_{fname}/f_{fi:04d}.png"
        cropped.save(frames_out / f"f_{idx:04d}.png")
        col, row = idx % cols, idx // cols
        sheet.alpha_composite(cropped, (col * fw, row * fh))
        ax_f = (fx - x0) * scale
        ay_f = (fy - y0) * scale
        ax_norm = round(max(0.0, min(1.0, ax_f / fw)), 5)
        ay_norm = round(max(0.0, min(1.0, ay_f / fh)), 5)
        if idx == 0:
            anchor_px = [int(round(ax_f)), min(fh - 1, max(0, int(round(ay_f))))]
        frame_entry = {
            "image": "sheet.png",
            "frame": {"x": col * fw, "y": row * fh, "w": fw, "h": fh},
            "rotated": False,
            "trimmed": False,
            "spriteSourceSize": {"x": 0, "y": 0, "w": fw, "h": fh},
            "sourceSize": {"w": fw, "h": fh},
            "anchor": {"x": ax_norm, "y": ay_norm},
            "pivot": {"x": ax_norm, "y": ay_norm},
            "empty": False,
        }
        tp_frames[frame_name] = frame_entry
        manifest_frames.append(frame_entry)
        clip_key = f"{clip}_{fname}" if facing == "all8" else clip
        clip_ranges.setdefault(clip_key, []).append(idx)
        per_facing_frames.setdefault(fname, []).append((fi, cropped, ax_norm, ay_norm))

    sheet.save(target_dir / "sheet.png")
    (target_dir / "sheet.json").write_text(json.dumps({
        "frames": tp_frames,
        "meta": {
            "app": "puppet-studio-orbit",
            "image": "sheet.png",
            "format": "RGBA8888",
            "size": {"w": sheet.width, "h": sheet.height},
            "scale": "1",
        },
    }, indent=2) + "\n")

    manifest = {
        "spec": "puppet-orbit-sheet/1",
        "character": char_dir.name,
        "clip": clip,
        "facing": facing,
        "fps": use_fps,
        "loop": bool(spec_def["loop"]),
        "frame_size": [fw, fh],
        "columns": cols,
        "rows": rows,
        "frame_count": len(raw_frames),
        "anchor": anchor_px,
        "frames": manifest_frames,
        "animations": {
            k: {"frames": v, "fps": use_fps, "loop": bool(spec_def["loop"])}
            for k, v in clip_ranges.items()
        },
        "overrides": {k: str(v) for k, v in overrides.items()},
    }
    (target_dir / "sheet-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # When baking all 8 directions into default baked/, also write per-facing clip folders
    # `baked/<clip>_<facing>/` so `tales puppet export-sheet --clips walk_s,walk_sw,...` works directly!
    per_facing_dirs: list[str] = []
    if facing == "all8" and out_dir is None:
        for fname, items in per_facing_frames.items():
            fdir = char_dir / "baked" / f"{clip}_{fname}"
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
                "spec": "puppet-orbit-sheet/1",
                "clip": f"{clip}_{fname}",
                "fps": use_fps,
                "loop": bool(spec_def["loop"]),
                "frame_size": [fw, fh],
                "frames": f_frames,
            }, indent=2) + "\n")
            per_facing_dirs.append(str(fdir))

    if preview_mp4 is not None:
        _encode_preview_mp4(raw_frames, facings_to_render, n_frames, use_fps, preview_mp4)

    return {
        "status": "ok",
        "out_dir": str(target_dir),
        "sheet": str(target_dir / "sheet.png"),
        "frame_size": [fw, fh],
        "frame_count": len(raw_frames),
        "animations": list(clip_ranges.keys()),
        "per_facing_dirs": per_facing_dirs,
        "preview_mp4": str(preview_mp4) if preview_mp4 else None,
    }


def _encode_preview_mp4(
    raw_frames: list[tuple[str, int, Image.Image, tuple[float, float]]],
    facings: list[tuple[str, float]],
    n_frames: int,
    fps: int,
    out_mp4: Path,
) -> None:
    tmp = out_mp4.with_suffix(".preview_frames")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    by_facing = {fname: [] for fname, _ in facings}
    for fname, _, im, _ in raw_frames:
        by_facing[fname].append(im)

    n_f = len(facings)
    cols = 4 if n_f >= 4 else n_f
    rows = math.ceil(n_f / cols)
    cell = raw_frames[0][2].width
    for fi in range(n_frames * 2):  # 2 loops for smooth playback
        k = fi % n_frames
        canvas = Image.new("RGBA", (cols * cell, rows * cell), (36, 40, 48, 255))
        for idx, (fname, _) in enumerate(facings):
            canvas.alpha_composite(by_facing[fname][k], ((idx % cols) * cell, (idx // cols) * cell))
        canvas.convert("RGB").save(tmp / f"{fi:04d}.png")
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y",
            "-framerate", str(fps),
            "-i", str(tmp / "%04d.png"),
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    shutil.rmtree(tmp, ignore_errors=True)
