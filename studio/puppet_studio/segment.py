"""Pose-locked segmentation into an editable label map (`part_labels.png`),
connected-component orphan pixel-island detection, direct brush reassignment,
and joint-underfilled part cropping.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from . import ALL_PARTS, LEG_PARTS, PART_ID_TO_NAME, PART_NAME_TO_ID, PART_NAMES, PART_Z


def lerp(a: list[float], b: list[float], t: float) -> list[float]:
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]


def apply_body_zones(labels: np.ndarray, pose_json: dict[str, Any], zones: list[list[list[float]]]) -> np.ndarray:
    """Give template body zones (wings, a cape's span) to body_legs: head or limb labels inside a
    zone polygon move to the body, except the head itself and limb pixels below the shoulders."""
    from PIL import ImageDraw

    h, w = labels.shape
    mask_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_img)
    for zone in zones:
        draw.polygon([tuple(p) for p in zone], fill=255)
    zone = np.array(mask_img) > 0
    j = pose_json["joints"]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    head_centre = [j["nose"][0] - 8, j["nose"][1] - 14]
    head_reach = 0.75 * abs(j["neck"][1] - j["nose"][1]) + 40
    own_head = np.hypot(xx - head_centre[0], yy - head_centre[1]) <= head_reach
    shoulder_y = min(j["r_shoulder"][1], j["l_shoulder"][1]) - 10
    out = labels.copy()
    body = PART_NAME_TO_ID["body_legs"]
    head = PART_NAME_TO_ID["head"]
    limbs = np.isin(labels, [PART_NAME_TO_ID[n] for n in PART_NAMES if n.startswith(("upperarm", "forearm"))])
    move = zone & (((labels == head) & ~own_head) | (limbs & (yy < shoulder_y)))
    out[move] = body
    return out


def key_green_pockets(img_rgba: Image.Image, edge_px: int = 2) -> Image.Image:
    """Clear pure chroma-green pockets the border flood fill can't reach (between ribs,
    under a raised arm) and pull green spill out of pixels next to transparency.

    Only strict chroma green counts (G at least 120 and 60 above R and B), so olive or
    moss-green skin is kept; spill is pulled only within `edge_px` of a transparent
    pixel, so a green-skinned figure's interior keeps its colour.
    """
    arr = np.array(img_rgba.convert("RGBA")).astype(np.int16)
    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    pocket = (a > 0) & (g >= 120) & (g - np.maximum(r, b) > 60)
    a = np.where(pocket, 0, a)
    clear = a == 0
    near = clear.copy()
    for _ in range(edge_px):
        grown = near.copy()
        grown[1:, :] |= near[:-1, :]
        grown[:-1, :] |= near[1:, :]
        grown[:, 1:] |= near[:, :-1]
        grown[:, :-1] |= near[:, 1:]
        near = grown
    cap = np.maximum(r, b) + 12
    g = np.where(near & ~clear & (g > cap), cap, g)
    out = np.stack([r, g, b, a], axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def border_chroma_key(img_rgba: Image.Image) -> Image.Image:
    """Remove solid background strictly via border flood-fill so interior
    skin/armor tones (e.g. olive-green goblins) are never eroded.
    Preserves existing alpha if the image is already transparently matted.
    """
    arr = np.array(img_rgba.convert("RGBA"), dtype=np.float32)
    h, w, _ = arr.shape
    if (arr[:, :, 3] < 20).mean() > 0.05:
        return img_rgba.convert("RGBA")
    border = np.concatenate(
        [arr[0, :, :3], arr[-1, :, :3], arr[:, 0, :3], arr[:, -1, :3]], axis=0
    )
    bg = np.median(border, axis=0)

    dist = np.linalg.norm(arr[:, :, :3] - bg, axis=2)
    bg_is_green = (bg[1] > bg[0] + 45) and (bg[1] > bg[2] + 45)
    cand = (
        (
            (arr[:, :, 1] > arr[:, :, 0] + 22)
            & (arr[:, :, 1] > arr[:, :, 2] + 22)
            & (dist < 145)
        )
        if bg_is_green
        else (dist < 16)
    )

    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if cand[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if cand[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and cand[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    out = arr.copy()
    out[visited, 3] = 0.0
    # 1-pixel fringe cleanup around the flood-filled background boundary.
    near_bg = np.zeros_like(visited)
    near_bg[1:, :] |= visited[:-1, :]
    near_bg[:-1, :] |= visited[1:, :]
    near_bg[:, 1:] |= visited[:, :-1]
    near_bg[:, :-1] |= visited[:, 1:]
    fringe = near_bg & (~visited)
    if bg_is_green:
        g_ex = out[:, :, 1] - np.maximum(out[:, :, 0], out[:, :, 2])
        out[fringe & (g_ex > 10), 3] = 0.0
        spill = fringe & (g_ex > 0) & (out[:, :, 3] > 0)
        out[spill, 1] = np.minimum(
            out[spill, 1], np.maximum(out[spill, 0], out[spill, 2])
        )
    else:
        out[fringe & (dist < 62), 3] = 0.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")


def _dist_to_segment(
    px: np.ndarray, py: np.ndarray, ax: float, ay: float, bx: float, by: float
) -> np.ndarray:
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy + 1e-6
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / denom, 0.0, 1.0)
    dx = px - (ax + t * vx)
    dy = py - (ay + t * vy)
    return np.sqrt(dx * dx + dy * dy)


def segment_from_pose(rgba: Image.Image, pose_json: dict[str, Any], legs: bool = False) -> np.ndarray:
    """Compute initial uint8 label map (`0` = transparent background, `1..6` = PART_NAMES,
    `7..10` = LEG_PARTS when `legs`) from pose skeleton bone capsules. Without `legs` the
    legs belong to body_legs."""
    arr = np.array(rgba.convert("RGBA"))
    h, w, _ = arr.shape
    fg = arr[:, :, 3] > 20
    j = pose_json["joints"]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    hip_mid = lerp(j["r_hip"], j["l_hip"], 0.5)
    head_top = [j["nose"][0], max(0.0, j["nose"][1] - 0.10 * h)]
    r_hand_tip = lerp(j["r_elbow"], j["r_wrist"], 1.32)
    l_hand_tip = lerp(j["l_elbow"], j["l_wrist"], 1.32)

    d_head = (
        _dist_to_segment(xx, yy, j["neck"][0], j["neck"][1] - 12, head_top[0], head_top[1])
        * 0.85
    )
    torso = [
        _dist_to_segment(xx, yy, j["neck"][0], j["neck"][1], hip_mid[0], hip_mid[1]) * 0.72,
        _dist_to_segment(xx, yy, j["r_shoulder"][0], j["r_shoulder"][1], j["l_shoulder"][0], j["l_shoulder"][1]) * 0.90,
    ]
    leg_bones = []
    for side in ("r", "l"):
        hip, knee, ankle = j[f"{side}_hip"], j[f"{side}_knee"], j[f"{side}_ankle"]
        # The shin runs on past the ankle to take the foot.
        foot = lerp(knee, ankle, 1.18) if legs else ankle
        leg_bones.append(_dist_to_segment(xx, yy, hip[0], hip[1], knee[0], knee[1]) * 0.80)
        leg_bones.append(_dist_to_segment(xx, yy, knee[0], knee[1], foot[0], foot[1]) * 0.80)
    if legs:
        # A skirt, tabard or loincloth between the legs stays with the body when they move.
        knee_mid = lerp(j["r_knee"], j["l_knee"], 0.5)
        torso.append(_dist_to_segment(xx, yy, hip_mid[0], hip_mid[1], *lerp(hip_mid, knee_mid, 0.55)) * 0.86)
    d_body = np.minimum.reduce(torso if legs else torso + leg_bones)
    d_ua_r = (
        _dist_to_segment(
            xx, yy, j["r_shoulder"][0], j["r_shoulder"][1], j["r_elbow"][0], j["r_elbow"][1]
        )
        * 0.95
    )
    d_fa_r = (
        _dist_to_segment(
            xx, yy, j["r_elbow"][0], j["r_elbow"][1], r_hand_tip[0], r_hand_tip[1]
        )
        * 0.92
    )
    d_ua_l = (
        _dist_to_segment(
            xx, yy, j["l_shoulder"][0], j["l_shoulder"][1], j["l_elbow"][0], j["l_elbow"][1]
        )
        * 0.95
    )
    d_fa_l = (
        _dist_to_segment(
            xx, yy, j["l_elbow"][0], j["l_elbow"][1], l_hand_tip[0], l_hand_tip[1]
        )
        * 0.92
    )

    stack = np.stack([d_body, d_head, d_ua_r, d_fa_r, d_ua_l, d_fa_l] + (leg_bones if legs else []), axis=0)
    raw_idx = np.argmin(stack, axis=0)  # 0..5 (0..9 with legs: thigh_r, shin_r, thigh_l, shin_l)
    labels = np.zeros((h, w), dtype=np.uint8)
    labels[fg] = (raw_idx[fg] + 1).astype(np.uint8)
    return labels


def _connected_components_4(mask: np.ndarray) -> list[tuple[int, tuple[int, int, int, int], list[tuple[int, int]]]]:
    """Fast 4-connected component finder over a boolean 2D mask (zero scipy dependency)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    visited = np.zeros((h, w), dtype=bool)
    comps: list[tuple[int, tuple[int, int, int, int], list[tuple[int, int]]]] = []
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        pts: list[tuple[int, int]] = []
        min_x = max_x = sx
        min_y = max_y = sy
        while q:
            y, x = q.popleft()
            pts.append((y, x))
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        comps.append((len(pts), (min_x, min_y, max_x + 1, max_y + 1), pts))
    comps.sort(key=lambda c: c[0], reverse=True)
    return comps


def audit_label_map(labels: np.ndarray, min_orphan_px: int = 12) -> list[dict[str, Any]]:
    """Detect disconnected orphan pixel islands inside any part mask
    (for example, right-hand knuckles accidentally assigned to `body_legs`).
    """
    h, w = labels.shape
    orphans: list[dict[str, Any]] = []
    for pname in ALL_PARTS:
        pid = PART_NAME_TO_ID[pname]
        comps = _connected_components_4(labels == pid)
        if len(comps) <= 1:
            continue
        primary_area = comps[0][0]
        for area, bbox, pts in comps[1:]:
            if area < min_orphan_px:
                continue
            # Find the most frequent touching neighbor part around this island.
            neighbor_counts: dict[int, int] = {}
            for y, x in pts:
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w:
                        nl = int(labels[ny, nx])
                        if nl != 0 and nl != pid:
                            neighbor_counts[nl] = neighbor_counts.get(nl, 0) + 1
            suggested = None
            if neighbor_counts:
                best_id = max(neighbor_counts.items(), key=lambda kv: kv[1])[0]
                suggested = PART_ID_TO_NAME.get(best_id)
            orphans.append(
                {
                    "part": pname,
                    "area_px": int(area),
                    "primary_area_px": int(primary_area),
                    "bbox": [int(v) for v in bbox],
                    "suggested_part": suggested,
                }
            )
    return orphans


def auto_heal_orphans(labels: np.ndarray, max_heal_px: int = 2500) -> tuple[np.ndarray, int]:
    """Reassign disconnected secondary islands (up to `max_heal_px`) to their
    most frequent touching neighbor part (or clear tiny isolated specks).
    """
    healed = labels.copy()
    h, w = healed.shape
    changed = 0
    for pname in ALL_PARTS:
        pid = PART_NAME_TO_ID[pname]
        comps = _connected_components_4(healed == pid)
        if len(comps) <= 1:
            continue
        for area, _bbox, pts in comps[1:]:
            if area > max_heal_px:
                continue
            neighbor_counts: dict[int, int] = {}
            for y, x in pts:
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w:
                        nl = int(healed[ny, nx])
                        if nl != 0 and nl != pid:
                            neighbor_counts[nl] = neighbor_counts.get(nl, 0) + 1
            if neighbor_counts:
                best_id = max(neighbor_counts.items(), key=lambda kv: kv[1])[0]
                for y, x in pts:
                    healed[y, x] = best_id
                changed += 1
    return healed, changed


def apply_brush_strokes(
    labels: np.ndarray,
    rgba: Image.Image,
    target_part: str,
    strokes: list[dict[str, float]],
) -> np.ndarray:
    """Apply direct human part-reassignment brush strokes onto `part_labels.png`
    (only over foreground pixels `alpha > 20`, or erasing when `target_part == 'erase'`).
    """
    out = labels.copy()
    arr = np.array(rgba.convert("RGBA"))
    fg = arr[:, :, 3] > 20
    h, w = out.shape
    pid = 0 if target_part == "erase" else PART_NAME_TO_ID[target_part]
    for st in strokes:
        cx = float(st["x"])
        cy = float(st["y"])
        rad = max(1.0, float(st.get("radius", 18.0)))
        x0 = max(0, int(np.floor(cx - rad)))
        x1 = min(w, int(np.ceil(cx + rad)) + 1)
        y0 = max(0, int(np.floor(cy - rad)))
        y1 = min(h, int(np.ceil(cy + rad)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        circle = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad * rad
        if pid == 0:
            out[y0:y1, x0:x1][circle] = 0
        else:
            apply_mask = circle & fg[y0:y1, x0:x1]
            out[y0:y1, x0:x1][apply_mask] = pid
    return out


# --- Backfill: smeared colour where a part is covered --------------------------------------------
#
# The painting shows nothing of a part where another part covers it, so moving the cover shows a
# hole. Each part gets pixels there, coloured by smearing its own edge colours inward, and drawn
# only where something hides them at rest, so the rest pose looks exactly as painted:
#
# - In front of a part (a near arm over the body): the part's own texture gets pixels under it.
# - Behind a part (the far arm behind the body): those pixels go in the part's *underlay*, a second
#   node that moves with the part and draws just behind what covers it at rest. Moving the far arm
#   then shows body, not background, where the arm used to be.
#
# A part reaches under its neighbours three ways:
#
# - grow: a short way past its cut edge, wherever it touches the neighbour;
# - bridge: across a limb lying over it, where the part shows on both sides of the limb (across
#   the limb's bone): the body under an arm held over it;
# - extend: a limb continues along its own bone: the far arm behind the body at the shoulder, an
#   upper arm under its forearm at the elbow.
#
# None reaches past a limb that merely hangs near the part, which would leave a smear in the air
# once the limb moves.

GROW_REACH = 0.25  # past a part's cut edge, in arm lengths (mean upper-arm bone)
BRIDGE_REACH = 0.6  # across a covering limb, in that limb's bone lengths
EXTEND_REACH = 0.3  # along a limb's own bone, in its bone lengths
SEAM_REACH = 0.06  # with See-through layers, the fill past a part's cut that isn't in them, in arm lengths
UNDERLAY = "__under"  # an underlay part is named <part>__under
OPAQUE = 250  # fill only under opaque paint, so a soft outer edge stays as painted
UNDERLAY_GAP = 0.5  # an underlay draws this far (in z) behind the nearest part it hides under
# A smeared underlay stays hidden behind the body until its part turns; what then shows is the
# smear swung out past the body's outline. Only near the hinge does it fill a gap opening there,
# so it is kept within this many arm lengths of the hinge (a tabard-coloured wedge flapped
# under the dread knight's raised arm from 0.4 down).
UNDERLAY_HINGE_REACH = 0.3

PART_BONES = {
    "head": ("neck", "nose"),
    "upperarm_r": ("r_shoulder", "r_elbow"),
    "forearm_r": ("r_elbow", "r_wrist"),
    "upperarm_l": ("l_shoulder", "l_elbow"),
    "forearm_l": ("l_elbow", "l_wrist"),
    "thigh_r": ("r_hip", "r_knee"),
    "shin_r": ("r_knee", "r_ankle"),
    "thigh_l": ("l_hip", "l_knee"),
    "shin_l": ("l_knee", "l_ankle"),
}


def _bone(joints: dict[str, Any], part: str) -> tuple[np.ndarray, float] | None:
    """A part's bone as (unit direction, length in pixels), or None without one."""
    ends = PART_BONES.get(part)
    if ends is None or ends[0] not in joints or ends[1] not in joints:
        return None
    a = np.asarray(joints[ends[0]][:2], dtype=np.float64)
    b = np.asarray(joints[ends[1]][:2], dtype=np.float64)
    length = float(np.hypot(*(b - a)))
    if length < 1.0:
        return None
    return (b - a) / length, length


def _shift(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """`a` moved by (dx, dy) pixels, zeros shifted in: out[y, x] = a[y - dy, x - dx]."""
    h, w = a.shape[:2]
    out = np.zeros_like(a)
    if abs(dx) >= w or abs(dy) >= h:
        return out
    out[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)] = a[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    return out


def _swept(mask: np.ndarray, direction: np.ndarray, reach: float) -> np.ndarray:
    """Every pixel `mask` covers when slid 1..`reach` pixels along `direction`."""
    out = np.zeros_like(mask)
    for step in range(1, int(reach) + 1):
        out |= _shift(mask, int(round(direction[0] * step)), int(round(direction[1] * step)))
    return out


def _grown(mask: np.ndarray, reach: float) -> np.ndarray:
    """`mask` grown by about `reach` pixels in every direction."""
    if not mask.any() or reach < 1:
        return mask.copy()
    r = int(reach)
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - r), min(mask.shape[0], ys.max() + r + 1)
    x0, x1 = max(0, xs.min() - r), min(mask.shape[1], xs.max() + r + 1)
    im = Image.fromarray(mask[y0:y1, x0:x1].astype(np.uint8) * 255)
    for _ in range(r):
        im = im.filter(ImageFilter.MaxFilter(3))
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = np.array(im) > 0
    return out


def _smear(rgb: np.ndarray, known: np.ndarray, domain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Colours for `domain`, grown ring by ring from the `known` pixels: each new pixel takes
    the mean of its already-coloured neighbours. Returns the colours and which pixels got one."""
    ys, xs = np.nonzero(domain)
    y0, y1 = max(0, ys.min() - 2), min(domain.shape[0], ys.max() + 3)
    x0, x1 = max(0, xs.min() - 2), min(domain.shape[1], xs.max() + 3)
    have = known[y0:y1, x0:x1].copy()
    todo = domain[y0:y1, x0:x1] & ~have
    col = np.where(have[..., None], rgb[y0:y1, x0:x1].astype(np.float32), 0.0)
    while todo.any():
        total = np.zeros_like(col)
        count = np.zeros(have.shape, dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    total += _shift(col, dx, dy)
                    count += _shift(have, dx, dy)
        new = todo & (count > 0)
        if not new.any():
            break  # the rest of the domain touches none of the part
        col[new] = total[new] / count[new][:, None]
        have |= new
        todo &= ~new
    out_col = np.zeros(rgb.shape, dtype=np.float32)
    out_have = np.zeros(known.shape, dtype=bool)
    out_col[y0:y1, x0:x1] = col
    out_have[y0:y1, x0:x1] = have
    return out_col, out_have


def _arm_length(joints: dict[str, Any], height: int) -> float:
    lengths = [b[1] for b in (_bone(joints, "upperarm_r"), _bone(joints, "upperarm_l")) if b]
    return float(np.mean(lengths)) if lengths else 0.12 * height


def _reach(own: np.ndarray, part: str, others: list[str], painted: dict[str, np.ndarray],
           joints: dict[str, Any], grow: float) -> np.ndarray:
    """Where smear may fill for `part`: past its cut, along its own bone, and across limbs lying over it."""
    reach = _grown(own, grow)
    bone = _bone(joints, part)
    if bone is not None:
        along, length = bone
        reach |= _swept(own, along, EXTEND_REACH * length) | _swept(own, -along, EXTEND_REACH * length)
    for q in others:
        q_bone = _bone(joints, q)
        if q_bone is not None:
            (ux, uy), length = q_bone
            across = np.array([-uy, ux])
            bridge = BRIDGE_REACH * length
            reach |= painted[q] & _swept(own, across, bridge) & _swept(own, -across, bridge)
    return reach


def backfill_parts(
    arr: np.ndarray,
    labels: np.ndarray,
    masks: dict[str, np.ndarray],
    joints: dict[str, Any],
    z_order: dict[str, float] | None = None,
    seethrough: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per part: `front` (pixels it gets under parts in front of it), `under` (its underlay's
    pixels, under parts behind it), `under_z` (where the underlay draws) and `rgb` (their colours).

    With `seethrough` (`seethrough.part_fills`), a part that has layers fills the covered pixels
    they paint, in their colours, and a thin seam past its cut, smeared; one without keeps the smear."""
    z = dict(PART_Z)
    z.update({k: float(v) for k, v in (z_order or {}).items() if k in z})
    painted = {name: labels == PART_NAME_TO_ID[name] for name in ALL_PARTS}
    opaque = arr[..., 3] >= OPAQUE
    arm = _arm_length(joints, labels.shape[0])
    fills: dict[str, dict[str, Any]] = {}
    for part in ALL_PARTS:
        own = painted[part]
        others = [q for q in ALL_PARTS if q != part and painted[q].any()]
        if not own.any() or not others:
            continue
        layer = (seethrough or {}).get(part)
        if layer is not None:
            # See-through knows where the part goes on: its layers, and a seam past the cut.
            reach = layer["mask"] | _grown(own, SEAM_REACH * arm)
        else:
            reach = _reach(own, part, others, painted, joints, GROW_REACH * arm)
        reach &= opaque & ~masks[part]
        front = np.zeros_like(own)
        under = np.zeros_like(own)
        under_z = None
        for q in others:
            if z[q] > z[part]:
                front |= reach & painted[q]
            elif (reach & painted[q]).any():
                under |= reach & painted[q]
                under_z = min(under_z if under_z is not None else z[q], z[q])
        hinge = joints.get(PART_BONES.get(part, ("",))[0])
        if layer is None and hinge is not None and under.any():
            yy, xx = np.mgrid[0:own.shape[0], 0:own.shape[1]]
            under &= np.hypot(xx - hinge[0], yy - hinge[1]) <= UNDERLAY_HINGE_REACH * arm
        if not (front.any() or under.any()):
            continue
        # Smear through the joint overlap too (a neighbour's painted pixels), but colour only the fills.
        colours = arr[..., :3]
        known = own
        layered = np.zeros_like(own)
        if layer is not None:
            layered = layer["mask"] & (front | under)
            colours = np.where(layered[..., None], layer["rgb"], colours)
            known = own | layered
        rgb, have = _smear(colours, known, front | under | (masks[part] & ~own))
        fills[part] = {
            "front": front & have,
            "under": under & have,
            "under_z": None if under_z is None else under_z - UNDERLAY_GAP,
            "rgb": rgb,
            "layered": int(layered.sum()),
        }
    return fills


def crop_parts_from_labels(
    rgba: Image.Image,
    labels: np.ndarray,
    pose_json: dict[str, Any],
    parts_dir: Path,
    z_order: dict[str, float] | None = None,
    backfill: bool = True,
    seethrough: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract cropped per-part RGBA PNGs from `part_labels.png` with subtle joint
    underfill at shoulders/elbows/neck so animated seams stay solid, and (`backfill`)
    smeared colour under the parts in front of each part (see `backfill_parts`).
    """
    parts_dir.mkdir(parents=True, exist_ok=True)
    arr = np.array(rgba.convert("RGBA"))
    h, w, _ = arr.shape
    j = pose_json["joints"]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def circle_mask(pt: list[float], r: float) -> np.ndarray:
        return ((xx - pt[0]) ** 2 + (yy - pt[1]) ** 2) <= r * r

    masks: dict[str, np.ndarray] = {
        name: (labels == PART_NAME_TO_ID[name]) for name in ALL_PARTS
    }
    leg_parts = [name for name in LEG_PARTS if masks[name].any()]
    fg = labels > 0

    # Subtle joint underfill: never pulls disconnected foreign islands, only overlaps
    # right inside the hinge circle between adjacent parts.
    masks["body_legs"] = masks["body_legs"] | (
        fg
        & (
            circle_mask(j["r_shoulder"], 24)
            | circle_mask(j["l_shoulder"], 24)
            | circle_mask(j["neck"], 26)
        )
    )
    masks["upperarm_r"] = masks["upperarm_r"] | (fg & circle_mask(j["r_elbow"], 22))
    masks["upperarm_l"] = masks["upperarm_l"] | (fg & circle_mask(j["l_elbow"], 22))
    masks["forearm_r"] = masks["forearm_r"] | (fg & circle_mask(j["r_elbow"], 18))
    masks["forearm_l"] = masks["forearm_l"] | (fg & circle_mask(j["l_elbow"], 18))
    masks["head"] = masks["head"] | (fg & circle_mask(j["neck"], 18))
    if leg_parts:
        # Legs as parts overlap the body at the hips and each other at the knees, like the arms.
        masks["body_legs"] = masks["body_legs"] | (fg & (circle_mask(j["r_hip"], 26) | circle_mask(j["l_hip"], 26)))
        for side in ("r", "l"):
            masks[f"thigh_{side}"] = masks[f"thigh_{side}"] | (fg & circle_mask(j[f"{side}_knee"], 24))
            masks[f"shin_{side}"] = masks[f"shin_{side}"] | (fg & circle_mask(j[f"{side}_knee"], 20))

    fills = backfill_parts(arr, labels, masks, j, z_order, seethrough) if backfill else {}

    def filled(fill: np.ndarray, rgb: np.ndarray, base: np.ndarray) -> np.ndarray:
        image = base.copy()
        image[fill, :3] = np.clip(np.round(rgb[fill]), 0, 255).astype(np.uint8)
        image[fill, 3] = 255
        return image

    meta: dict[str, dict[str, Any]] = {}
    for pname in PART_NAMES + leg_parts:
        m = masks[pname]
        image = arr
        fill = fills.get(pname)
        if fill is not None and fill["front"].any():
            image = filled(fill["front"], fill["rgb"], arr)
            m = m | fill["front"]
        if fill is not None and fill["under"].any():
            # The underlay: only the hidden pixels, as a part of its own.
            ys, xs = np.nonzero(fill["under"])
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            under = filled(fill["under"], fill["rgb"], np.zeros_like(arr))[y0:y1, x0:x1]
            name = f"{pname}{UNDERLAY}"
            Image.fromarray(under, "RGBA").save(parts_dir / f"{name}.png")
            meta[name] = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "file": f"{name}.png", "empty": False, "z": fill["under_z"]}
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            # Empty fallback 2x2 transparent sentinel so compiler always has valid texture.
            p = parts_dir / f"{pname}.png"
            Image.new("RGBA", (2, 2), (0, 0, 0, 0)).save(p)
            meta[pname] = {"x": 0, "y": 0, "w": 2, "h": 2, "file": f"{pname}.png", "empty": True}
            continue
        x0 = max(0, int(xs.min()) - 2)
        y0 = max(0, int(ys.min()) - 2)
        x1 = min(w, int(xs.max()) + 3)
        y1 = min(h, int(ys.max()) + 3)
        crop = image[y0:y1, x0:x1].copy()
        crop[~m[y0:y1, x0:x1], 3] = 0
        p = parts_dir / f"{pname}.png"
        Image.fromarray(crop, "RGBA").save(p)
        meta[pname] = {
            "x": x0,
            "y": y0,
            "w": x1 - x0,
            "h": y1 - y0,
            "file": f"{pname}.png",
            "empty": False,
        }
    (parts_dir / "parts_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def render_label_overlay(rgba: Image.Image, labels: np.ndarray) -> Image.Image:
    """Create a color-coded preview of `part_labels.png` blended over the source art."""
    from . import PART_COLORS

    base = np.array(rgba.convert("RGBA"), dtype=np.float32)
    h, w, _ = base.shape
    out = base.copy()
    for pname, col in PART_COLORS.items():
        pid = PART_NAME_TO_ID[pname]
        m = labels == pid
        a = col[3] / 255.0
        for c in range(3):
            out[m, c] = base[m, c] * (1.0 - a) + col[c] * a
        out[m, 3] = np.maximum(out[m, 3], 220.0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")
