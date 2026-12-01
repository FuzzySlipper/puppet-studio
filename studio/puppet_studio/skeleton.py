"""A template's 3D skeleton: one pose, seen from any facing and camera height.

A template with a `skeleton` block stores its pose as 3D joints instead of hand-placed 2D
points. Projecting them gives the 2D joints (`pose.json`) and draws the mannequin for the
view the template names, so every view of a pose keeps the same proportions, and a
"seen from above" view is the same pose with the camera raised (docs/views.md).

The figure's own frame: x to the figure's left (screen right when it faces the viewer),
y up from the ground, z forward (toward the viewer when it faces the viewer); units are
mannequin pixels. `view.yaw` turns the figure toward screen right (degrees; -60 is three
quarters facing left), `view.pitch` lowers the camera's gaze (degrees down at the figure).
The projection is orthographic, as game figures are drawn.

A skeleton may also have a `rest` pose for the arms. The template is painted in the
`paint` pose (arms spread so every part of them is painted: "paint wide") and the rig turns
its arms into the `rest` pose ("pose narrow"): `rest_directions` says where they point.
"""

from __future__ import annotations

import math
from typing import Any

from PIL import Image, ImageDraw

# 2D joints a pose.json holds (RTMW's body keypoints), in the order templates write them.
POSE_JOINTS = (
    "nose", "r_eye", "l_eye", "r_ear", "l_ear", "neck",
    "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
    "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle",
)
# 3D joints a skeleton pose gives: the body, the head's centre and the tips of the feet.
SKELETON_JOINTS = (
    "head", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
    "r_hip", "r_knee", "r_ankle", "r_toe", "l_hip", "l_knee", "l_ankle", "l_toe",
)
ARM_BONES = (("arm_r", "r_shoulder", "r_elbow"), ("forearm_r", "r_elbow", "r_wrist"),
             ("arm_l", "l_shoulder", "l_elbow"), ("forearm_l", "l_elbow", "l_wrist"))
# Legs, for templates that cut them into parts ("legs": "parts"); the rig's leg pivots turn them.
LEG_BONES = (("thigh_r", "r_hip", "r_knee"), ("shin_r", "r_knee", "r_ankle"),
             ("thigh_l", "l_hip", "l_knee"), ("shin_l", "l_knee", "l_ankle"))

Vec = tuple[float, float, float]


def _check(skeleton: dict[str, Any]) -> None:
    missing = [j for j in SKELETON_JOINTS if j not in skeleton["paint"]]
    if missing:
        raise ValueError(f"skeleton paint pose lacks {', '.join(missing)}; a pose gives {', '.join(SKELETON_JOINTS)}")


def _camera(view: dict[str, Any]):
    """Figure frame -> (screen right, screen up, toward the camera)."""
    yaw = math.radians(float(view.get("yaw", 0.0)))
    pitch = math.radians(float(view.get("pitch", 0.0)))
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)

    def to_camera(p: Vec) -> Vec:
        x = p[0] * cy + p[2] * sy
        z = -p[0] * sy + p[2] * cy
        return (x, p[1] * cp - z * sp, z * cp + p[1] * sp)

    return to_camera


def facing(skeleton: dict[str, Any], yaw: float) -> dict[str, Any]:
    """The skeleton seen from another facing (a turnaround cell): its view turned to `yaw`."""
    return {**skeleton, "view": {**skeleton.get("view", {}), "yaw": yaw}}


def project(skeleton: dict[str, Any], pose: str | dict[str, Any] = "paint") -> dict[str, tuple[float, float, float]]:
    """Each joint of `pose` (a pose's name, or 3D joints) on the canvas: (x, y down, depth
    toward the camera), the point between the painted feet on the template's ground line."""
    _check(skeleton)
    if isinstance(pose, dict):
        joints = {**skeleton["paint"], **pose}
    else:
        joints = {**skeleton["paint"], **(skeleton.get(pose, {}) if pose != "paint" else {})}
    to_camera = _camera(skeleton.get("view", {}))
    width, height = skeleton.get("canvas", [768, 1024])
    ground_y = float(skeleton.get("ground_y", 930))
    feet = [(a + b) / 2 for a, b in zip(skeleton["paint"]["r_ankle"], skeleton["paint"]["l_ankle"])]
    anchor = to_camera((feet[0], 0.0, feet[2]))
    out = {}
    for name, p in joints.items():
        x, up, depth = to_camera(tuple(float(v) for v in p))
        out[name] = (width / 2 + (x - anchor[0]), ground_y - (up - anchor[1]), depth)
    out.update(_face(skeleton, out, joints, to_camera, width, ground_y, anchor))
    return out


def _face(skeleton, projected, joints, to_camera, width, ground_y, anchor):
    """Nose, eyes and ears from the head's centre and the way the figure faces."""
    r = float(skeleton.get("head_radius", 64))
    hx, hy, hz = (float(v) for v in joints["head"])
    points = {
        "nose": (hx, hy - 0.12 * r, hz + 0.95 * r),
        "r_eye": (hx - 0.36 * r, hy + 0.08 * r, hz + 0.8 * r),
        "l_eye": (hx + 0.36 * r, hy + 0.08 * r, hz + 0.8 * r),
        "r_ear": (hx - 0.95 * r, hy, hz),
        "l_ear": (hx + 0.95 * r, hy, hz),
    }
    out = {}
    for name, p in points.items():
        x, up, depth = to_camera(p)
        out[name] = (width / 2 + (x - anchor[0]), ground_y - (up - anchor[1]), depth)
    return out


def pose_json(skeleton: dict[str, Any]) -> dict[str, Any]:
    """The template's pose.json: the paint pose's joints, rounded to whole pixels."""
    p = project(skeleton, "paint")
    return {"size": list(skeleton.get("canvas", [768, 1024])),
            "joints": {name: [round(p[name][0]), round(p[name][1])] for name in POSE_JOINTS}}


def rest_directions(skeleton: dict[str, Any]) -> dict[str, float]:
    """Which way each arm bone (and leg bone, when the rest pose places the legs) points in the
    rest pose, on screen (radians, counter-clockwise from screen right, y up). The rig turns
    the limbs as measured on the painting to these, so the rest pose holds however the painting
    spread them."""
    if "rest" not in skeleton:
        return {}
    rest = project(skeleton, "rest")
    bones = ARM_BONES + (LEG_BONES if any(j in skeleton["rest"] for _, a, b in LEG_BONES for j in (a, b)) else ())
    out = {}
    for bone, a, b in bones:
        out[bone] = round(math.atan2(-(rest[b][1] - rest[a][1]), rest[b][0] - rest[a][0]), 4)
    return out


def rest_turns(directions: dict[str, float], joints: dict[str, list[float]]) -> dict[str, float]:
    """The pivot turns that bring arms measured at `joints` (pose pixels, y down) to `directions`
    (a forearm's turn is relative to its upper arm's)."""
    def wrap(a: float) -> float:
        return math.atan2(math.sin(a), math.cos(a))

    out: dict[str, float] = {}
    for side in ("r", "l"):
        if f"arm_{side}" not in directions:
            continue
        measured = {}
        for bone, a, b in ARM_BONES:
            if bone.endswith(side):
                pa, pb = joints[a], joints[b]
                measured[bone] = math.atan2(-(pb[1] - pa[1]), pb[0] - pa[0])
        upper = wrap(directions[f"arm_{side}"] - measured[f"arm_{side}"])
        lower = wrap(directions[f"forearm_{side}"] - measured[f"forearm_{side}"] - upper)
        out[f"arm_{side}"], out[f"forearm_{side}"] = upper, lower
    return out


# --- Walking -----------------------------------------------------------------------------

WALK_STRIDE = 24.0  # degrees each thigh swings forward and back
WALK_KNEE = 32.0  # degrees the knee bends as the leg swings through
WALK_ARM = 18.0  # degrees each arm swings, against its leg
WALK_BOB = 10.0  # how far the body drops at mid-stride (skeleton units)


def _swing(point, pivot, degrees: float):
    """`point` turned about `pivot` in the figure's own forward/up plane (positive = forward)."""
    a = math.radians(degrees)
    y, z = point[1] - pivot[1], point[2] - pivot[2]
    return [point[0], pivot[1] + y * math.cos(a) + z * math.sin(a), pivot[2] - y * math.sin(a) + z * math.cos(a)]


def walk_pose(skeleton: dict[str, Any], phase: float) -> dict[str, list[float]]:
    """The 3D joints `phase` (0..1) through a walk cycle in place, from the rest pose: each leg
    swings from the hip and bends at the knee as it comes through, each arm swings against
    its leg, and the body drops a little as the legs pass. One cycle, written once on the
    skeleton, projects to every facing."""
    base = {k: [float(v) for v in p] for k, p in {**skeleton["paint"], **skeleton.get("rest", {})}.items()}
    s = math.sin(2 * math.pi * phase)
    out = {k: list(v) for k, v in base.items()}
    for side, sign in (("r", 1.0), ("l", -1.0)):
        swing = sign * WALK_STRIDE * s
        # The knee bends most as the leg swings forward through the middle.
        bend = WALK_KNEE * max(0.0, sign * math.cos(2 * math.pi * phase))
        hip = base[f"{side}_hip"]
        knee = _swing(base[f"{side}_knee"], hip, swing)
        ankle = _swing(_swing(base[f"{side}_ankle"], base[f"{side}_knee"], -bend), hip, swing)
        toe = _swing(_swing(base[f"{side}_toe"], base[f"{side}_knee"], -bend), hip, swing)
        out[f"{side}_knee"], out[f"{side}_ankle"], out[f"{side}_toe"] = knee, ankle, toe
        # Arms swing against the leg on their side.
        shoulder = base[f"{side}_shoulder"]
        for joint in ("elbow", "wrist"):
            out[f"{side}_{joint}"] = _swing(base[f"{side}_{joint}"], shoulder, -sign * WALK_ARM * s)
    drop = WALK_BOB * abs(s)
    for k in out:
        if not k.endswith(("ankle", "toe")):
            out[k][1] -= drop
    return out


def walk_turns(skeleton: dict[str, Any], keys: int = 8) -> dict[str, list[float]]:
    """For a walk in the skeleton's view: each limb pivot's turn from the rest pose at `keys`+1
    evenly spaced phases (the last is the first again), as the rig binds them; a lower bone's
    turn is relative to its upper bone's. `<bone>:length` is how long the bone looks against
    its rest length (a leg swinging toward the camera looks shorter: foreshortening), a lower
    bone's again relative to its upper bone's. Also `bob`: how far the body drops (pixels, down)."""
    rest = project(skeleton, "rest")

    def angle(p, a, b):
        return math.atan2(-(p[b][1] - p[a][1]), p[b][0] - p[a][0])

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    chains = (("arm_r", "forearm_r", "r_shoulder", "r_elbow", "r_wrist"), ("arm_l", "forearm_l", "l_shoulder", "l_elbow", "l_wrist"),
              ("thigh_r", "shin_r", "r_hip", "r_knee", "r_ankle"), ("thigh_l", "shin_l", "l_hip", "l_knee", "l_ankle"))
    out: dict[str, list[float]] = {name: [] for chain in chains for name in chain[:2]}
    out.update({f"{name}:length": [] for chain in chains for name in chain[:2]})
    out["bob"] = []

    def length(p, a, b):
        return math.dist(p[a][:2], p[b][:2])

    for i in range(keys + 1):
        frame = project(skeleton, walk_pose(skeleton, i / keys))
        for upper, lower, a, b, c in chains:
            du = wrap(angle(frame, a, b) - angle(rest, a, b))
            dl = wrap(angle(frame, b, c) - angle(rest, b, c))
            out[upper].append(round(du, 5))
            out[lower].append(round(wrap(dl - du), 5))
            lu = length(frame, a, b) / max(length(rest, a, b), 1e-6)
            ll = length(frame, b, c) / max(length(rest, b, c), 1e-6)
            out[f"{upper}:length"].append(round(lu, 5))
            out[f"{lower}:length"].append(round(ll / lu, 5))
        out["bob"].append(round(frame["neck"][1] - rest["neck"][1], 3))
    return out


# --- The mannequin --------------------------------------------------------------------------

OUTLINE = (28, 22, 18)
GROUND = (0, 255, 0)


def render(template: dict[str, Any], palette: dict[str, tuple[int, int, int]]) -> Image.Image:
    """The skeleton's paint pose drawn as flat coloured shapes, farthest first; for a
    turnaround template, one cell per facing side by side."""
    turnaround = template.get("turnaround")
    if turnaround:
        cells = [render_one(template, palette, facing(template["skeleton"], f["yaw"])) for f in turnaround["facings"]]
        sheet = Image.new("RGB", (sum(c.width for c in cells), cells[0].height), GROUND)
        x = 0
        for cell in cells:
            sheet.paste(cell, (x, 0))
            x += cell.width
        return sheet
    return render_one(template, palette, template["skeleton"])


def render_one(template: dict[str, Any], palette: dict[str, tuple[int, int, int]], skeleton: dict[str, Any]) -> Image.Image:
    """One view of the skeleton's paint pose."""
    w = template["widths"]
    p = project(skeleton, "paint")
    joints = skeleton["paint"]
    to_camera = _camera(skeleton.get("view", {}))
    width, height = skeleton.get("canvas", [768, 1024])
    image = Image.new("RGB", (width, height), GROUND)
    draw = ImageDraw.Draw(image)
    ground_y = float(skeleton.get("ground_y", 930))
    feet = [(a + b) / 2 for a, b in zip(joints["r_ankle"], joints["l_ankle"])]
    anchor = to_camera((feet[0], 0.0, feet[2]))

    def screen(point: Vec) -> tuple[float, float, float]:
        x, up, depth = to_camera(point)
        return (width / 2 + (x - anchor[0]), ground_y - (up - anchor[1]), depth)

    shapes: list[tuple[float, int, Any]] = []  # (depth, tie-break, draw)

    def capsule(a: str | tuple, b: str | tuple, radius: float, colour, tie: int, lift: float = 0.0):
        pa = p[a] if isinstance(a, str) else a
        pb = p[b] if isinstance(b, str) else b
        depth = (pa[2] + pb[2]) / 2 + lift
        shapes.append((depth, tie, lambda: _capsule(draw, pa, pb, radius, colour)))

    for side in ("r", "l"):
        capsule(f"{side}_hip", f"{side}_knee", w["thigh"], palette["thigh"], 0)
        capsule(f"{side}_knee", f"{side}_ankle", w["shin"], palette["shin"], 0)
        capsule(f"{side}_ankle", f"{side}_toe", w["shin"] * 0.8, palette["shin"], 0)

    # The torso: a box from shoulders to hips, as deep as the chest, outlined by its corners.
    depth_half = float(skeleton.get("torso_depth", 110)) / 2
    corners = []
    for name, pad_x, pad_y in (("r_shoulder", -w["chest"], 8), ("l_shoulder", w["chest"], 8),
                               ("r_hip", -w["waist"], -20), ("l_hip", w["waist"], -20)):
        j = joints[name]
        for dz in (-depth_half, depth_half):
            corners.append(screen((j[0] + pad_x, j[1] + pad_y, j[2] + dz)))
    torso_depth = sum(c[2] for c in corners) / len(corners)
    hull = _hull([(c[0], c[1]) for c in corners])
    shapes.append((torso_depth, 1, lambda: draw.polygon(hull, fill=palette["torso"], outline=OUTLINE, width=5)))

    # Belt and tabard on the torso's front face.
    rh, lh = joints["r_hip"], joints["l_hip"]
    belt_y = (rh[1] + lh[1]) / 2 + 30
    front = (rh[2] + lh[2]) / 2 + depth_half + 1
    belt = [screen((rh[0] - w["waist"], belt_y, front)), screen((lh[0] + w["waist"], belt_y, front)),
            screen((lh[0] + w["waist"], belt_y - 26, front)), screen((rh[0] - w["waist"], belt_y - 26, front))]
    tabard = [screen((rh[0] - w["waist"] + 10, belt_y - 26, front)), screen((lh[0] + w["waist"] - 10, belt_y - 26, front)),
              screen((lh[0] - 4, belt_y - w["tabard"], front)), screen((rh[0] + 4, belt_y - w["tabard"], front))]
    shapes.append((belt[0][2], 2, lambda: draw.polygon([(q[0], q[1]) for q in belt], fill=palette["belt"], outline=OUTLINE, width=4)))
    shapes.append((tabard[0][2], 2, lambda: draw.polygon([(q[0], q[1]) for q in tabard], fill=palette["tabard"], outline=OUTLINE, width=4)))

    capsule("neck", _toward(p["neck"], p["head"], 0.45), w["neck"], palette["skin"], 3)
    rx, ry = w["head"]
    head = p["head"]
    shapes.append((head[2], 4, lambda: _ellipse(draw, head, rx, ry, palette["head"])))
    # Eyes and nose where they face the camera, so a painting over the mannequin knows which
    # way the face points (a back view shows none).
    for mark in ("r_eye", "l_eye", "nose"):
        q = p[mark]
        if q[2] > head[2] + 0.25 * float(skeleton.get("head_radius", 64)):
            size = 7 if mark == "nose" else 9
            shapes.append((head[2] + 0.1, 4, lambda q=q, size=size: draw.ellipse(
                [q[0] - size, q[1] - size * 0.7, q[0] + size, q[1] + size * 0.7], fill=OUTLINE)))

    for side in ("r", "l"):
        shoulder, elbow, wrist = p[f"{side}_shoulder"], p[f"{side}_elbow"], p[f"{side}_wrist"]
        capsule(f"{side}_shoulder", f"{side}_elbow", w["upperarm"], palette["upperarm"], 5)
        capsule(f"{side}_elbow", f"{side}_wrist", w["forearm"], palette["forearm"], 5, lift=1.0)
        fist = _toward(elbow, wrist, 1.18)
        shapes.append((fist[2] + 2, 5, lambda f=fist: _ellipse(draw, f, w["fist"], w["fist"], palette["skin"])))
        pr = w["pauldron"]
        shapes.append((shoulder[2] + 3, 5, lambda s=shoulder: _ellipse(draw, s, pr, pr * 0.8, palette["pauldron"])))

    for _, _, paint in sorted(shapes, key=lambda s: (s[0], s[1])):
        paint()
    return image


def _toward(a, b, t: float):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def _capsule(draw, a, b, radius, fill) -> None:
    draw.line([(a[0], a[1]), (b[0], b[1])], fill=OUTLINE, width=int(radius * 2 + 8))
    for q in (a, b):
        draw.ellipse([q[0] - radius - 4, q[1] - radius - 4, q[0] + radius + 4, q[1] + radius + 4], fill=OUTLINE)
    draw.line([(a[0], a[1]), (b[0], b[1])], fill=fill, width=int(radius * 2))
    for q in (a, b):
        draw.ellipse([q[0] - radius, q[1] - radius, q[0] + radius, q[1] + radius], fill=fill)


def _ellipse(draw, c, rx, ry, fill) -> None:
    draw.ellipse([c[0] - rx - 4, c[1] - ry - 4, c[0] + rx + 4, c[1] + ry + 4], fill=OUTLINE)
    draw.ellipse([c[0] - rx, c[1] - ry, c[0] + rx, c[1] + ry], fill=fill)


def _hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Convex hull (monotone chain), counter-clockwise."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    upper: list[tuple[float, float]] = []
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return lower[:-1] + upper[:-1]
