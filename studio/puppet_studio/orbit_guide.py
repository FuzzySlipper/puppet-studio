"""Native 3D capsule orbit guide renderer for puppet-studio (zero Blender dependency).

Renders a template's 3D skeleton directly into:
  - `shaded.mp4`: matte clay capsule mannequin under controllable studio lighting
  - `depth.mp4`: exact linear view-depth map matching H3 Fun ControlNet Union (40..255 on fg, 0 bg)
  - `cameras.json`: exact orthographic camera basis, 3D joints in metres, and projected 2D joints
  - `ref_front.png` (+ optional `ref_back.png`): chroma-keyed painting(s) framed to match the guide
  - `guide_check.png`: 8-direction visual check sheet with analytical 3D joint overlays

Compared to external Blender scripts, this runs in a few seconds on CPU, reads proportions and
widths directly from `template.json`, renders compact spherical fists (fixing the hanging paddle
hand distortion), and shares exact 3D capsule geometry with post-H3 part segmentation.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .segment import border_chroma_key, key_green_pockets

ORBIT_PARTS = (
    "torso",
    "head",
    "upperarm_r",
    "forearm_r",
    "upperarm_l",
    "forearm_l",
    "thigh_r",
    "shin_r",
    "thigh_l",
    "shin_l",
)
ORBIT_PART_ID = {name: i + 1 for i, name in enumerate(ORBIT_PARTS)}

LIGHTING_PRESETS = ("even", "top-soft", "keyfill", "flat")
CAMERA_PATHS = ("level", "rise2")
HAND_MODES = ("fists", "open", "relaxed")


def relaxed_hand_capsules(
    elbow: np.ndarray,
    wrist: np.ndarray,
    side_sign: float,
    scale: float = 1.0,
    turn_deg: float = 0.0,
) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """A five-fingered hand hanging relaxed from the wrist, as `(a, b, r0, r1)` tapered capsules.

    The palm faces the body and the thumb points forward, fingers a little splayed and curled:
    the pose a hand takes at rest, and one that animates without turning the forearm. A guide's
    hands are only followed when they agree with the reference painting, so the painting is made
    over this same mannequin. `side_sign` is +1 for the figure's left hand (+X) and -1 for its
    right; `scale` is the figure's height over 1.72 m. `turn_deg` turns the hand about the
    forearm so the palm faces further backward (most hands at rest sit 20 to 40 degrees round, and
    painters draw them so); set it to what the reference painting shows.
    `studio/web/mannequin-editor/editor.js` mirrors this function line for line."""
    def unit(v: np.ndarray) -> np.ndarray:
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def turn(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
        a = math.radians(deg)
        k = unit(axis)
        return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * float(k @ v) * (1.0 - math.cos(a))

    wrist = np.asarray(wrist, dtype=np.float64)
    d = unit(wrist - np.asarray(elbow, dtype=np.float64))        # along the fingers
    n = np.array([-side_sign, 0.0, 0.0])                         # the palm faces the body
    n = unit(n - d * float(n @ d))
    c = np.cross(n, d)                                           # across the palm toward the thumb,
    # which points forward. Left and right hands are mirror images, so for one of them this axis is
    # flipped, and every turn about it or about the palm normal has to flip with it: `mirror` is
    # +1 or -1 accordingly. Without it one hand curls its fingers away from the body.
    mirror = 1.0 if c[2] >= 0.0 else -1.0
    c = unit(c * mirror)
    if turn_deg:
        # Same turn seen from above for both hands: thumbs swing in toward the body, palms back.
        n = turn(n, d, turn_deg * side_sign)
        c = turn(c, d, turn_deg * side_sign)
    caps: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    palm = 0.092 * scale
    # (offset across the palm, finger length, splay in degrees): index, middle, ring, little
    for off, length, splay in ((0.030, 0.074, 5.0), (0.010, 0.082, 1.5), (-0.010, 0.076, -2.5), (-0.028, 0.060, -7.0)):
        knuckle = wrist + d * palm + c * off * scale
        caps.append((wrist + c * off * 0.45 * scale + d * 0.012 * scale, knuckle, 0.0155 * scale, 0.0125 * scale))
        fd = turn(turn(d, n, splay * mirror), c, -14.0 * mirror)      # splayed a little, curled toward the palm
        mid = knuckle + fd * length * 0.55 * scale
        caps.append((knuckle, mid, 0.0098 * scale, 0.0086 * scale))
        caps.append((mid, mid + turn(fd, c, -18.0 * mirror) * length * 0.45 * scale, 0.0086 * scale, 0.0072 * scale))
    base = wrist + d * 0.028 * scale + c * 0.034 * scale
    td = unit(d * 0.72 + c * 0.60 + n * 0.25)
    tmid = base + td * 0.038 * scale
    caps.append((wrist + c * 0.012 * scale, base, 0.016 * scale, 0.014 * scale))
    caps.append((base, tmid, 0.0125 * scale, 0.011 * scale))
    caps.append((tmid, tmid + turn(td, n, -12.0 * mirror) * 0.030 * scale, 0.011 * scale, 0.0092 * scale))
    return caps

DEFAULT_SIZE = 1088
DEFAULT_FRAMES = 73
DEFAULT_PITCH = 25.0
DEFAULT_BACKDROP = (0, 220, 0)
FIGURE_HEIGHT_M = 1.72
FIGURE_FILL_FRAC = 1898.0 / 2176.0  # matches H3 orbit training/control framing
DEPTH_HALF_RANGE_M = 0.45  # linear depth mapping: [target - R .. target + R] -> [40 .. 255]


# --- 3D geometry helpers ---------------------------------------------------------------------

def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def make_ortho_camera(
    az_deg: float,
    el_deg: float,
    target: np.ndarray,
    ortho_scale: float,
    distance: float = 5.0,
) -> dict[str, Any]:
    """Orthographic camera in character space (x = figure's left, y = up, z = front).

    `az_deg = 0` looks from +Z at the figure's front; `-90` looks at the figure's right side (-X),
    `-180` behind (-Z), `-270` left side (+X) — matching H3 orbit turn convention.
    """
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    v_to_cam = _norm(np.array([
        math.sin(az) * math.cos(el),
        math.sin(el),
        math.cos(az) * math.cos(el),
    ], dtype=np.float64))
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = _norm(np.cross(world_up, v_to_cam))
    up = _norm(np.cross(v_to_cam, right))
    loc = target + v_to_cam * distance
    return {
        "azimuth_deg": round(float(az_deg), 4),
        "elevation_deg": round(float(el_deg), 3),
        "location": [round(float(x), 6) for x in loc],
        "target": [round(float(x), 6) for x in target],
        "right": [round(float(x), 6) for x in right],
        "up": [round(float(x), 6) for x in up],
        "v_to_cam": [round(float(x), 6) for x in v_to_cam],
        "ortho_scale": round(float(ortho_scale), 6),
    }


def project_point(pt: np.ndarray, cam: dict[str, Any], size: int) -> tuple[float, float, float]:
    """Project character-space 3D point -> (px, py_down, depth_toward_cam_m)."""
    loc = np.asarray(cam["location"], dtype=np.float64)
    tgt = np.asarray(cam["target"], dtype=np.float64)
    right = np.asarray(cam["right"], dtype=np.float64)
    up = np.asarray(cam["up"], dtype=np.float64)
    v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
    ortho = float(cam["ortho_scale"])
    rel = pt - loc
    u = float(np.dot(rel, right)) / ortho + 0.5
    v = 0.5 - float(np.dot(rel, up)) / ortho
    depth = float(np.dot(pt - tgt, v_to_cam))
    return u * size, v * size, depth


def skeleton_to_metres(
    template: dict[str, Any],
    pose_key: str = "paint",
    spread_arms_deg: float = 0.0,
) -> tuple[dict[str, np.ndarray], float]:
    """Scale a template's 3D skeleton to `FIGURE_HEIGHT_M` standing on y=0 centered at hip x/z.

    Returns (joints_m, metres_per_template_px).
    """
    skel = template["skeleton"]
    base = {**skel["paint"], **(skel.get(pose_key, {}) if pose_key != "paint" else {})}
    head_r = float(skel.get("head_radius", 64.0))
    min_y = min(float(p[1]) for p in base.values())
    max_y = float(base["head"][1]) + head_r
    scale = FIGURE_HEIGHT_M / max(max_y - min_y, 1.0)

    hip_x = 0.5 * (float(base["r_hip"][0]) + float(base["l_hip"][0]))
    hip_z = 0.5 * (float(base["r_hip"][2]) + float(base["l_hip"][2]))
    origin = np.array([hip_x, min_y, hip_z], dtype=np.float64)

    joints = {
        k: (np.array(v, dtype=np.float64) - origin) * scale
        for k, v in base.items()
    }
    if abs(spread_arms_deg) > 1e-4:
        for side, sgn in (("r", -1.0), ("l", 1.0)):
            sh = joints[f"{side}_shoulder"]
            R = _rot_z(sgn * spread_arms_deg)
            for jname in (f"{side}_elbow", f"{side}_wrist"):
                joints[jname] = sh + R @ (joints[jname] - sh)
    return joints, scale


def build_primitives(
    joints: dict[str, np.ndarray],
    widths: dict[str, Any],
    scale: float,
    hands: str = "fists",
) -> list[dict[str, Any]]:
    """Build smooth 3D analytic primitives (tapered capsules + ellipsoids) from template skeleton & widths.

    Each primitive carries its semantic `part` name (`ORBIT_PARTS`) so the guide renderer and
    post-H3 depth-aware segmenter share the exact same 3D model.
    """
    if hands not in HAND_MODES:
        raise ValueError(f"hands must be one of {HAND_MODES}, not {hands!r}")

    def w_m(key: str, default_px: float) -> float:
        val = widths.get(key, default_px)
        if isinstance(val, (list, tuple)):
            return float(val[0]) * scale
        return float(val) * scale

    j = joints
    pelvis = 0.5 * (j["r_hip"] + j["l_hip"])
    chest = 0.5 * (j["r_shoulder"] + j["l_shoulder"])
    head_w = widths.get("head", [58, 70])
    head_rx = (float(head_w[0]) if isinstance(head_w, (list, tuple)) else float(head_w)) * scale
    head_ry = (float(head_w[1]) if isinstance(head_w, (list, tuple)) else float(head_w) * 1.18) * scale
    head_rz = head_rx * 1.08

    # Compact limb radii faithful to natural stylized anatomy (slightly trimmed vs 2D mannequin outline)
    r_ua = max(0.036, w_m("upperarm", 28) * 0.85)
    r_fa = max(0.030, w_m("forearm", 24) * 0.85)
    r_fist = max(0.038, w_m("fist", 26) * 0.82)
    r_th = max(0.062, w_m("thigh", 38) * 0.92)
    r_sh = max(0.044, w_m("shin", 32) * 0.86)
    r_neck = max(0.036, w_m("neck", 20) * 0.95)
    r_pauldron = max(0.065, w_m("pauldron", 46) * 0.82)

    prims: list[dict[str, Any]] = []

    def add_cap(part: str, a: np.ndarray, b: np.ndarray, r0: float, r1: float | None = None):
        prims.append({
            "kind": "capsule",
            "part": part,
            "a": a.astype(np.float64),
            "b": b.astype(np.float64),
            "r0": float(r0),
            "r1": float(r0 if r1 is None else r1),
        })

    def add_ell(part: str, center: np.ndarray, radii: tuple[float, float, float]):
        prims.append({
            "kind": "ellipsoid",
            "part": part,
            "center": center.astype(np.float64),
            "radii": np.array(radii, dtype=np.float64),
        })

    # Head & neck
    add_ell("head", j["head"], (head_rx, head_ry, head_rz))
    add_cap("torso", j["neck"], j["head"] - np.array([0.0, head_ry * 0.65, 0.0]), r_neck, r_neck * 0.9)

    # Torso: one clean tapered ribcage-to-pelvis capsule + shoulder bridge + rounded shoulder caps
    add_cap("torso", pelvis + np.array([0.0, -0.02, 0.0]), chest + np.array([0.0, -0.04, 0.0]), 0.128, 0.155)
    add_cap("torso", j["r_shoulder"], j["l_shoulder"], 0.068, 0.068)
    # Subtle shoulder-joint deltoid/pauldron volume anchored on torso
    for side, sgn in (("r", -1.0), ("l", 1.0)):
        add_ell("torso", j[f"{side}_shoulder"] + np.array([sgn * 0.012, 0.004, 0.0]), (r_pauldron * 0.90, r_pauldron * 0.78, r_pauldron * 0.82))

    # Arms + compact fists (or forearm-aligned open hands — never hanging sticks!)
    for side in ("r", "l"):
        sh = j[f"{side}_shoulder"]
        el = j[f"{side}_elbow"]
        wr = j[f"{side}_wrist"]
        ua_start = sh + 0.18 * (el - sh)
        add_cap(f"upperarm_{side}", ua_start, el, r_ua * 1.05, r_ua * 0.88)
        add_cap(f"forearm_{side}", el, wr, r_fa * 1.02, r_fa * 0.82)
        fa_dir = _norm(wr - el)
        if hands == "fists":
            # Compact clenched spherical fist seated cleanly at the end of the wrist
            fist_c = wr + fa_dir * (r_fist * 0.95)
            add_ell(f"forearm_{side}", fist_c, (r_fist, r_fist * 1.05, r_fist))
        elif hands == "relaxed":
            for a, b, r0, r1 in relaxed_hand_capsules(el, wr, 1.0 if side == "l" else -1.0):
                add_cap(f"forearm_{side}", a, b, r0, r1)
        else:
            # Relaxed compact open hand aligned along the forearm axis (not dangling vertically!)
            palm_end = wr + fa_dir * 0.085
            add_cap(f"forearm_{side}", wr, palm_end, r_fa * 0.88, r_fa * 0.65)

    # Legs + grounded feet
    for side in ("r", "l"):
        hp = j[f"{side}_hip"]
        kn = j[f"{side}_knee"]
        ak = j[f"{side}_ankle"]
        to = j[f"{side}_toe"]
        add_cap(f"thigh_{side}", hp + np.array([0.0, -0.02, 0.0]), kn, r_th, r_th * 0.74)
        add_cap(f"shin_{side}", kn, ak, r_sh, r_sh * 0.72)
        foot_heel = ak + np.array([0.0, -0.012, -0.02])
        foot_tip = to + np.array([0.0, 0.014, 0.0])
        add_cap(f"shin_{side}", foot_heel, foot_tip, r_sh * 0.78, r_sh * 0.60)

    return prims


# --- Vectorized Analytic Orthographic Ray-Caster ---------------------------------------------

def _shade_normals(
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    cam: dict[str, Any],
    lighting: str,
) -> np.ndarray:
    """Shade camera-space unit normals into matte clay luminance in [0..1]."""
    if lighting == "flat":
        return np.full_like(nx, 0.68, dtype=np.float32)

    # Convert camera-space normal back to world character space so lights stay FIXED in the room!
    right = np.asarray(cam["right"], dtype=np.float32)
    up = np.asarray(cam["up"], dtype=np.float32)
    v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float32)
    wx = nx * right[0] + ny * up[0] + nz * v_to_cam[0]
    wy = nx * right[1] + ny * up[1] + nz * v_to_cam[1]
    wz = nx * right[2] + ny * up[2] + nz * v_to_cam[2]

    def sun(ldir: tuple[float, float, float], energy: float, wrap: float = 0.25) -> np.ndarray:
        L = np.array(ldir, dtype=np.float32)
        L /= float(np.linalg.norm(L))
        ndotl = wx * L[0] + wy * L[1] + wz * L[2]
        return energy * np.clip((ndotl + wrap) / (1.0 + wrap), 0.0, 1.0)

    # Albedo base matching neutral light-grey clay (~0.68 linear -> ~0.84 sRGB)
    albedo = 0.68
    if lighting == "even":
        # Even ambient dome + gentle overhead sun + soft camera-facing wrap (back/front lum > 0.92)
        hemi = 0.56 + 0.14 * np.clip(0.5 * wy + 0.5, 0.0, 1.0)
        light = hemi + sun((0.0, 1.0, 0.12), 0.34, wrap=0.35) + 0.08 * np.clip(nz, 0.0, 1.0)
    elif lighting == "top-soft":
        hemi = 0.44 + 0.16 * np.clip(0.5 * wy + 0.5, 0.0, 1.0)
        light = hemi + sun((0.15, 1.0, 0.25), 0.52, wrap=0.25)
    elif lighting == "keyfill":
        # Classic L11 world-fixed 3-point rig (key front-left-top, fill front-right, backfill rear)
        hemi = 0.18
        light = (
            hemi
            + sun((0.55, 0.72, 0.55), 0.78, wrap=0.15)
            + sun((-0.65, 0.35, 0.55), 0.32, wrap=0.25)
            + sun((0.0, 0.45, -0.85), 0.30, wrap=0.25)
        )
    else:
        raise ValueError(f"Unknown lighting preset {lighting!r}; expected one of {LIGHTING_PRESETS}")

    linear = np.clip(albedo * light, 0.0, 1.0)
    # Standard sRGB transfer curve
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(np.maximum(linear, 1e-7), 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def render_frame_analytic(
    prims: list[dict[str, Any]],
    cam: dict[str, Any],
    size: int,
    lighting: str = "even",
    backdrop: tuple[int, int, int] = DEFAULT_BACKDROP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ray-cast all 3D capsules & ellipsoids analytically for one orthographic camera.

    Returns (shaded_rgb_u8, depth_u8, part_id_u8, alpha_f32), all shape `(size, size[, 3])`.
    """
    tgt = np.asarray(cam["target"], dtype=np.float64)
    right = np.asarray(cam["right"], dtype=np.float64)
    up = np.asarray(cam["up"], dtype=np.float64)
    v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
    ortho = float(cam["ortho_scale"])
    # Rotation matrix mapping world vector (p - tgt) -> camera (u, v, z_near)
    R_wc = np.stack([right, up, v_to_cam], axis=0)  # 3x3
    px_per_m = size / ortho

    zbuf = np.full((size, size), -1e9, dtype=np.float32)
    nx_buf = np.zeros((size, size), dtype=np.float32)
    ny_buf = np.zeros((size, size), dtype=np.float32)
    nz_buf = np.zeros((size, size), dtype=np.float32)
    pid_buf = np.zeros((size, size), dtype=np.uint8)
    cov_buf = np.zeros((size, size), dtype=np.float32)  # smooth 1px analytic edge coverage

    # Pixel coordinates in camera metres (u right, v up)
    xs_m = ((np.arange(size, dtype=np.float32) + 0.5) / size - 0.5) * ortho
    ys_m = (0.5 - (np.arange(size, dtype=np.float32) + 0.5) / size) * ortho
    px_size_m = float(ortho / size)

    def bbox_for_sphere(c_cam: np.ndarray, rad: float) -> tuple[int, int, int, int]:
        pad = rad + 2.0 * px_size_m
        x0 = max(0, int(math.floor(((c_cam[0] - pad) / ortho + 0.5) * size)))
        x1 = min(size, int(math.ceil(((c_cam[0] + pad) / ortho + 0.5) * size)))
        y0 = max(0, int(math.floor((0.5 - (c_cam[1] + pad) / ortho) * size)))
        y1 = min(size, int(math.ceil((0.5 - (c_cam[1] - pad) / ortho) * size)))
        return x0, x1, y0, y1

    def commit_hit(
        x0: int, x1: int, y0: int, y1: int,
        mask: np.ndarray,
        z_hit: np.ndarray,
        hnx: np.ndarray, hny: np.ndarray, hnz: np.ndarray,
        pid: int,
        cov: np.ndarray,
    ) -> None:
        sub_z = zbuf[y0:y1, x0:x1]
        win = mask & (z_hit > sub_z)
        if not np.any(win):
            return
        sub_z[win] = z_hit[win]
        nx_buf[y0:y1, x0:x1][win] = hnx[win]
        ny_buf[y0:y1, x0:x1][win] = hny[win]
        nz_buf[y0:y1, x0:x1][win] = hnz[win]
        pid_buf[y0:y1, x0:x1][win] = pid
        sub_c = cov_buf[y0:y1, x0:x1]
        sub_c[win] = np.maximum(sub_c[win], cov[win])

    def draw_sphere(c_cam: np.ndarray, rad: float, pid: int) -> None:
        x0, x1, y0, y1 = bbox_for_sphere(c_cam, rad)
        if x1 <= x0 or y1 <= y0:
            return
        dx = xs_m[x0:x1][None, :] - np.float32(c_cam[0])
        dy = ys_m[y0:y1][:, None] - np.float32(c_cam[1])
        d2 = dx * dx + dy * dy
        r2 = np.float32(rad * rad)
        d = np.sqrt(d2)
        # Smooth 1.2px analytic coverage at outer sphere silhouette
        cov = np.clip((rad + 0.6 * px_size_m - d) / (1.2 * px_size_m), 0.0, 1.0).astype(np.float32)
        mask = cov > 0.0
        if not np.any(mask):
            return
        dz = np.sqrt(np.maximum(r2 - d2, 0.0)).astype(np.float32)
        z_hit = np.float32(c_cam[2]) + dz
        inv_r = np.float32(1.0 / max(rad, 1e-6))
        hnx = (dx * inv_r).astype(np.float32)
        hny = (dy * inv_r).astype(np.float32)
        hnz = (dz * inv_r).astype(np.float32)
        nlen = np.sqrt(hnx * hnx + hny * hny + hnz * hnz) + 1e-6
        commit_hit(x0, x1, y0, y1, mask, z_hit, hnx / nlen, hny / nlen, hnz / nlen, pid, cov)

    for prim in prims:
        pid = ORBIT_PART_ID[prim["part"]]
        if prim["kind"] == "ellipsoid":
            c_cam = R_wc @ (prim["center"] - tgt)
            radii = prim["radii"]
            max_r = float(radii.max())
            x0, x1, y0, y1 = bbox_for_sphere(c_cam, max_r)
            if x1 <= x0 or y1 <= y0:
                continue
            # Ellipsoid is axis-aligned in world space -> transform ray P(z) = tgt + R_wc^T @ (u, v, z) into ellipsoid space
            # Let M = diag(1/rx, 1/ry, 1/rz) @ R_wc^T  (camera vector -> unit-sphere space)
            M = (R_wc.T / radii[:, None]).astype(np.float32)  # 3x3
            # Origin offset in camera space: p_cam - c_cam = (dx, dy, dz)
            dx = xs_m[x0:x1][None, :] - np.float32(c_cam[0])
            dy = ys_m[y0:y1][:, None] - np.float32(c_cam[1])
            # q(dz) = M[:,0]*dx + M[:,1]*dy + M[:,2]*dz = q0 + dz * m2
            q0x = M[0, 0] * dx + M[0, 1] * dy
            q0y = M[1, 0] * dx + M[1, 1] * dy
            q0z = M[2, 0] * dx + M[2, 1] * dy
            m2 = M[:, 2]
            a_q = float(np.dot(m2, m2))
            b_q = q0x * m2[0] + q0y * m2[1] + q0z * m2[2]
            c_q = q0x * q0x + q0y * q0y + q0z * q0z - 1.0
            disc = b_q * b_q - a_q * c_q
            # Signed distance proxy in pixels for smooth AA silhouette
            # disc == 0 on silhouette; |grad_disc| ~ 2 * a_q / avg_radius
            grad_scale = max(1e-5, 2.0 * a_q * px_size_m / max(float(radii.min()), 0.02))
            cov = np.clip(0.5 + disc / (1.4 * grad_scale), 0.0, 1.0).astype(np.float32)
            mask = cov > 0.0
            if not np.any(mask):
                continue
            dz = (-b_q + np.sqrt(np.maximum(disc, 0.0))) / a_q
            z_hit = np.float32(c_cam[2]) + dz
            # Outward unit normal in unit-sphere space is q_hit; transform to camera space via M^T
            qx = q0x + dz * m2[0]
            qy = q0y + dz * m2[1]
            qz = q0z + dz * m2[2]
            hnx = M[0, 0] * qx + M[1, 0] * qy + M[2, 0] * qz
            hny = M[0, 1] * qx + M[1, 1] * qy + M[2, 1] * qz
            hnz = M[0, 2] * qx + M[1, 2] * qy + M[2, 2] * qz
            nlen = np.sqrt(hnx * hnx + hny * hny + hnz * hnz) + 1e-6
            commit_hit(x0, x1, y0, y1, mask, z_hit, hnx / nlen, hny / nlen, hnz / nlen, pid, cov)
        else:
            # Tapered 3D capsule (exact frustum cone + two endpoint spheres)
            a_cam = R_wc @ (prim["a"] - tgt)
            b_cam = R_wc @ (prim["b"] - tgt)
            r0, r1 = float(prim["r0"]), float(prim["r1"])
            # Always draw both smooth spherical caps
            draw_sphere(a_cam, r0, pid)
            draw_sphere(b_cam, r1, pid)

            ab = b_cam - a_cam
            L = float(np.linalg.norm(ab))
            if L < 1e-5:
                continue
            D = ab / L
            k = (r1 - r0) / L
            # Tight 2D bbox covering the capsule body
            rmax = max(r0, r1) + 2.0 * px_size_m
            ux0, ux1 = min(a_cam[0], b_cam[0]) - rmax, max(a_cam[0], b_cam[0]) + rmax
            vy0, vy1 = min(a_cam[1], b_cam[1]) - rmax, max(a_cam[1], b_cam[1]) + rmax
            x0 = max(0, int(math.floor((ux0 / ortho + 0.5) * size)))
            x1 = min(size, int(math.ceil((ux1 / ortho + 0.5) * size)))
            y0 = max(0, int(math.floor((0.5 - vy1 / ortho) * size)))
            y1 = min(size, int(math.ceil((0.5 - vy0 / ortho) * size)))
            if x1 <= x0 or y1 <= y0:
                continue

            Dx, Dy, Dz = np.float32(D[0]), np.float32(D[1]), np.float32(D[2])
            A_q = float((1.0 - D[2] * D[2]) - (k * D[2]) ** 2)
            if A_q <= 1e-5:
                # Capsule pointing almost straight at the camera: endpoint spheres already cover it completely
                continue

            dx = xs_m[x0:x1][None, :] - np.float32(a_cam[0])
            dy = ys_m[y0:y1][:, None] - np.float32(a_cam[1])
            s0 = dx * Dx + dy * Dy
            # |q0_perp|^2 = |q0|^2 - s0^2
            q0_perp2 = dx * dx + dy * dy - s0 * s0
            r_s0 = np.float32(r0) + np.float32(k) * s0
            B_q = -(s0 * Dz) - np.float32(k) * Dz * r_s0
            C_q = q0_perp2 - r_s0 * r_s0
            disc = B_q * B_q - np.float32(A_q) * C_q

            # Smooth coverage on frustum silhouette
            grad_scale = max(1e-5, 2.0 * A_q * max(r0, r1) * px_size_m)
            cov = np.clip(0.5 + disc / (1.4 * grad_scale), 0.0, 1.0).astype(np.float32)
            mask = cov > 0.0
            if not np.any(mask):
                continue

            dz = (-B_q + np.sqrt(np.maximum(disc, 0.0))) / np.float32(A_q)
            s = s0 + dz * Dz
            # Valid tangent frustum interval matching endpoint spheres smoothly
            s_min = np.float32(-r0 * k)
            s_max = np.float32(L - r1 * k)
            in_seg = mask & (s >= s_min) & (s <= s_max)
            if not np.any(in_seg):
                continue

            z_hit = np.float32(a_cam[2]) + dz
            r_at_s = np.float32(r0) + np.float32(k) * s
            # Outward normal: (q - s*D) - k * r(s) * D
            coeff = s + np.float32(k) * r_at_s
            hnx = dx - coeff * Dx
            hny = dy - coeff * Dy
            hnz = dz - coeff * Dz
            nlen = np.sqrt(hnx * hnx + hny * hny + hnz * hnz) + 1e-6
            commit_hit(x0, x1, y0, y1, in_seg, z_hit, hnx / nlen, hny / nlen, hnz / nlen, pid, cov)

    fg = pid_buf > 0
    alpha = np.where(fg, cov_buf, 0.0).astype(np.float32)

    # Shaded RGB composited over flat chroma backdrop
    lum = np.zeros((size, size), dtype=np.float32)
    if np.any(fg):
        lum[fg] = _shade_normals(nx_buf[fg], ny_buf[fg], nz_buf[fg], cam, lighting)
    fg_rgb = np.stack([lum, lum, lum], axis=-1) * 255.0
    bg = np.array(backdrop, dtype=np.float32)[None, None, :]
    shaded = np.rint(fg_rgb * alpha[..., None] + bg * (1.0 - alpha[..., None])).clip(0, 255).astype(np.uint8)

    # Exact linear depth encoding matching H3 Fun ControlNet Union (40..255 on fg, 0 on bg)
    depth_u8 = np.zeros((size, size), dtype=np.uint8)
    if np.any(fg):
        d_norm = np.clip((zbuf[fg] + DEPTH_HALF_RANGE_M) / (2.0 * DEPTH_HALF_RANGE_M), 0.0, 1.0)
        depth_u8[fg] = np.rint(40.0 + 215.0 * d_norm).clip(40, 255).astype(np.uint8)

    return shaded, depth_u8, pid_buf, alpha


# --- High-level guide generation -------------------------------------------------------------

def prepare_reference_painting(
    painting: Path,
    out_path: Path,
    size: int = DEFAULT_SIZE,
    backdrop: tuple[int, int, int] = DEFAULT_BACKDROP,
    fill_frac: float = 0.85,
    match_depth: Path | np.ndarray | None = None,
) -> Path:
    """Chroma-key a painting onto a square `size x size` canvas framed to match the orbit guide.

    When `match_depth` (e.g. `guide/depth/000.png` for front or `036.png` for back) is supplied,
    the cropped painting is placed into that guide frame's exact vertical span (`gy0..gy1`) and
    horizontal centre so frame 0 of the orbit starts flush on the 3D guide rather than floating
    15-20 px above it.
    """
    im = Image.open(painting).convert("RGBA")
    rgba = key_green_pockets(border_chroma_key(im), edge_px=2)
    arr = np.asarray(rgba)
    ys, xs = np.nonzero(arr[..., 3] > 20)
    if len(ys) == 0:
        raise ValueError(f"Reference painting {painting} is empty after chroma-keying.")
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    crop = rgba.crop((x0, y0, x1, y1))

    guide_box: tuple[int, int, int, int] | None = None
    if match_depth is not None:
        if isinstance(match_depth, (str, Path)):
            p_md = Path(match_depth)
            if p_md.is_file():
                d_im = Image.open(p_md).convert("L")
                if d_im.size != (size, size):
                    d_im = d_im.resize((size, size), Image.NEAREST)
                d_arr = np.asarray(d_im)
            else:
                d_arr = None
        else:
            d_arr = np.asarray(match_depth)
            if d_arr.ndim == 3:
                d_arr = d_arr[..., 0]
            if d_arr.shape != (size, size):
                d_arr = np.asarray(Image.fromarray(d_arr.astype(np.uint8)).resize((size, size), Image.NEAREST))
        if d_arr is not None:
            gys, gxs = np.nonzero(d_arr > 0)
            if len(gys) > 0:
                guide_box = (int(gys.min()), int(gys.max()) + 1, int(gxs.min()), int(gxs.max()) + 1)

    if guide_box is not None:
        gy0, gy1, gx0, gx1 = guide_box
        guide_h = max(1, gy1 - gy0)
        target_h = guide_h
        target_w = max(1, round(crop.width * (target_h / crop.height)))
        if target_w > round(size * 0.94):
            scale = (size * 0.94) / target_w
            target_w = round(target_w * scale)
            target_h = round(target_h * scale)
            oy = gy0 + (guide_h - target_h) // 2
        else:
            oy = gy0
        gcx = 0.5 * (gx0 + gx1)
        ox = int(round(gcx - 0.5 * target_w))
        ox = max(0, min(size - target_w, ox))
        oy = max(0, min(size - target_h, oy))
    else:
        target_h = round(size * fill_frac)
        target_w = max(1, round(crop.width * (target_h / crop.height)))
        if target_w > round(size * 0.92):
            scale = (size * 0.92) / target_w
            target_w = round(target_w * scale)
            target_h = round(target_h * scale)
        ox = (size - target_w) // 2
        oy = (size - target_h) // 2

    resized = crop.resize((target_w, target_h), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (*backdrop, 255))
    canvas.alpha_composite(resized, (ox, oy))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path)
    return out_path


def _encode_lossless_mp4(png_dir: Path, out_mp4: Path, fps: int = 24) -> None:
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y",
            "-framerate", str(fps),
            "-i", str(png_dir / "%03d.png"),
            "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p",
            str(out_mp4),
        ],
        check=True,
    )


def build_orbit_guide(
    template: dict[str, Any],
    guide_dir: Path,
    *,
    front_painting: Path | None = None,
    back_painting: Path | None = None,
    size: int = DEFAULT_SIZE,
    frames: int = DEFAULT_FRAMES,
    pitch_deg: float = DEFAULT_PITCH,
    path: str = "level",
    lighting: str = "even",
    hands: str = "fists",
    backdrop: tuple[int, int, int] = DEFAULT_BACKDROP,
    spread_arms_deg: float = 0.0,
    pose_key: str = "paint",
    encode_video: bool = True,
) -> dict[str, Any]:
    """Render a complete native 3D stick-figure orbit guide (shaded + depth + cameras + ref_front).

    Deterministic, pure CPU (~3-6 s for 73 frames at 1088px), zero Blender dependency.
    """
    if "skeleton" not in template:
        raise ValueError(f"Template '{template.get('id', '?')}' has no 3D `skeleton` block.")
    if path not in CAMERA_PATHS:
        raise ValueError(f"path must be one of {CAMERA_PATHS}, not {path!r}")
    if lighting not in LIGHTING_PRESETS:
        raise ValueError(f"lighting must be one of {LIGHTING_PRESETS}, not {lighting!r}")

    guide_dir.mkdir(parents=True, exist_ok=True)
    shaded_dir = guide_dir / "shaded"
    depth_dir = guide_dir / "depth"
    shaded_dir.mkdir(exist_ok=True)
    depth_dir.mkdir(exist_ok=True)

    joints, scale = skeleton_to_metres(template, pose_key=pose_key, spread_arms_deg=spread_arms_deg)
    prims = build_primitives(joints, template.get("widths", {}), scale, hands=hands)

    # Exact figure vertical bounds across all primitives
    y_min = min(
        float(p["center"][1] - p["radii"][1]) if p["kind"] == "ellipsoid"
        else min(float(p["a"][1]) - p["r0"], float(p["b"][1]) - p["r1"])
        for p in prims
    )
    y_max = max(
        float(p["center"][1] + p["radii"][1]) if p["kind"] == "ellipsoid"
        else max(float(p["a"][1]) + p["r0"], float(p["b"][1]) + p["r1"])
        for p in prims
    )
    fig_h = max(0.5, y_max - y_min)
    target = np.array([0.0, y_min + 0.5 * fig_h, 0.0], dtype=np.float64)
    ortho_scale = fig_h / FIGURE_FILL_FRAC

    cams: list[dict[str, Any]] = []
    for f in range(frames):
        u = f * 72.0 / max(1, frames - 1)
        az = -5.0 * u
        if path == "level":
            el = float(pitch_deg)
        else:
            # rise2: 0° at front and back, smoothly rising to +pitch_deg at both sides
            el = float(pitch_deg) * abs(math.sin(math.pi * u / 36.0))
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
    if front_painting is not None:
        ref_f = prepare_reference_painting(
            front_painting, guide_dir / "ref_front.png", size=size, backdrop=backdrop,
            match_depth=depth_dir / "000.png",
        )
        refs["front"] = ref_f.name
    if back_painting is not None:
        ref_b = prepare_reference_painting(
            back_painting, guide_dir / "ref_back.png", size=size, backdrop=backdrop,
            match_depth=depth_dir / f"{back_f:03d}.png",
        )
        refs["back"] = ref_b.name

    cameras_doc = {
        "spec": "puppet-orbit-guide/1",
        "template_id": template.get("id"),
        "size": size,
        "frames": frames,
        "path": path,
        "pitch_deg": pitch_deg,
        "lighting": lighting,
        "hands": hands,
        "backdrop": list(backdrop),
        "spread_arms_deg": spread_arms_deg,
        "pose_key": pose_key,
        "figure_height_m": round(fig_h, 5),
        "target": [round(float(x), 6) for x in target],
        "ortho_scale": round(float(ortho_scale), 6),
        "scale_from_template": round(float(scale), 7),
        "joints_m": {k: [round(float(x), 5) for x in v] for k, v in joints.items()},
        "widths": template.get("widths", {}),
        "refs": refs,
        "cameras": cams,
    }
    (guide_dir / "cameras.json").write_text(json.dumps(cameras_doc, indent=2) + "\n")

    # 8-direction diagnostic contact sheet with analytical projected skeleton
    _write_guide_check(guide_dir, cameras_doc, joints, cams)

    sha = hashlib.sha256((guide_dir / "cameras.json").read_bytes()).hexdigest()[:16]
    summary = {
        "status": "ok",
        "guide_dir": str(guide_dir),
        "frames": frames,
        "size": size,
        "pitch_deg": pitch_deg,
        "path": path,
        "lighting": lighting,
        "hands": hands,
        "refs": refs,
        "guide_sha": sha,
    }
    (guide_dir / "guide.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _write_guide_check(
    guide_dir: Path,
    doc: dict[str, Any],
    joints: dict[str, np.ndarray],
    cams: list[dict[str, Any]],
) -> None:
    n = len(cams)
    sample_idx = [round(i * (n - 1) / 8) for i in range(8)] if n >= 8 else list(range(n))
    tile = 240
    has_ref = (guide_dir / "ref_front.png").exists()
    cols = len(sample_idx) + (1 if has_ref else 0)
    sheet = Image.new("RGB", (tile * cols, tile), (28, 30, 36))
    col = 0
    if has_ref:
        ref = Image.open(guide_dir / "ref_front.png").resize((tile, tile), Image.LANCZOS)
        sheet.paste(ref, (0, 0))
        ImageDraw.Draw(sheet).text((8, 8), "REF front", fill=(0, 0, 0))
        col = 1

    bones = (
        ("neck", "head"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
        ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
        ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
        ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
        ("r_shoulder", "l_shoulder"), ("r_hip", "l_hip"),
    )
    for f in sample_idx:
        im = Image.open(guide_dir / "shaded" / f"{f:03d}.png").resize((tile, tile), Image.LANCZOS)
        draw = ImageDraw.Draw(im)
        cam = cams[f]
        proj = {k: project_point(v, cam, tile) for k, v in joints.items()}
        for a, b in bones:
            draw.line([proj[a][:2], proj[b][:2]], fill=(240, 45, 45), width=2)
        for x, y, _ in proj.values():
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 240, 60))
        draw.text((8, 8), f"f={f:02d} {cam['azimuth_deg']:.0f}d", fill=(0, 0, 0))
        sheet.paste(im, (col * tile, 0))
        col += 1
    sheet.save(guide_dir / "guide_check.png")
