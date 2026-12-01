"""Measure a character's joints and weapon grip on its own painting.

A template `pose.json` says where a generated figure's joints should be; the
painting puts them 10-65 px elsewhere, which misplaces part cuts and weapon
grips. `measure_character` runs RTMW whole-body (`rtmw_worker.py`, in the
measure venv) on `source_rgba.png` and rewrites `pose.json` from it:

- each body joint scored at least `floor` replaces the template's; the neck
  keeps its template offset from the shoulders' midpoint (COCO has no neck);
- `grip.l` is the weapon hand's fist: the centre of its confident finger
  keypoints, and the handle's rest rotation along its knuckle line (pinky to
  index knuckle, the way a gripped handle runs);
- the template stays in `pose.template.json`, the raw keypoints and the
  per-joint drift in `measurement.json`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import REPO_ROOT

MEASURE_VENV = REPO_ROOT / ".runtime" / "measure-cpu"
WORKER = Path(__file__).with_name("rtmw_worker.py")
# The townsperson parts-rig route (asset-pipeline) treats RTMW scores >= 3 as measured.
DEFAULT_FLOOR = 3.0
MEASURE_PACKAGES = ["rtmlib==0.0.16", "onnxruntime==1.31.0", "opencv-python-headless==5.1.0.95", "numpy==2.5.5"]

# Indices inside one RTMW hand (21 points): 0 wrist, then four per finger from the knuckle out.
INDEX_KNUCKLE = 5
PINKY_KNUCKLE = 17
FINGERS = range(5, 21)


def measure_python() -> Path:
    return MEASURE_VENV / "bin" / "python"


def setup_measure() -> dict[str, Any]:
    """Create the pinned CPU venv `measure` runs RTMW in (models download to ~/.cache/rtmlib on first use)."""
    if not measure_python().exists():
        subprocess.run([sys.executable, "-m", "venv", str(MEASURE_VENV)], check=True)
    subprocess.run([str(measure_python()), "-m", "pip", "install", "-q", *MEASURE_PACKAGES], check=True)
    return {"venv": str(MEASURE_VENV), "packages": MEASURE_PACKAGES}


def run_rtmw(image: Path) -> dict[str, Any]:
    python = measure_python()
    if not python.exists():
        raise FileNotFoundError(
            f"The measure venv is missing ({MEASURE_VENV}). Run `puppet-studio setup-measure` once."
        )
    done = subprocess.run([str(python), "-I", str(WORKER), str(image)], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"RTMW failed on {image}:\n{done.stderr.strip()[-2000:]}")
    return json.loads(done.stdout)


def grip_from_hand(hand: list[list[float]], floor: float = DEFAULT_FLOOR) -> dict[str, Any] | None:
    """The fist centre and handle rest rotation from one RTMW hand, or None when too few fingers are sure.

    `rest_rot` is in puppet-studio's weapon convention: radians in Catchlight's
    y-up world, 0 for a handle pointing straight up, negative leaning right.
    """
    fingers = [hand[i] for i in FINGERS if hand[i][2] >= floor]
    if len(fingers) < 8 or hand[INDEX_KNUCKLE][2] < floor or hand[PINKY_KNUCKLE][2] < floor:
        return None

    cx = sum(p[0] for p in fingers) / len(fingers)
    cy = sum(p[1] for p in fingers) / len(fingers)
    dx = hand[INDEX_KNUCKLE][0] - hand[PINKY_KNUCKLE][0]
    dy = hand[INDEX_KNUCKLE][1] - hand[PINKY_KNUCKLE][1]
    # Image y points down; the world's points up.
    rest_rot = math.atan2(-dx, -dy)
    return {
        "point": [round(cx, 1), round(cy, 1)],
        "rest_rot": round(rest_rot, 3),
        "fingers": len(fingers),
        "score": round(sum(p[2] for p in fingers) / len(fingers), 2),
    }


LIMB_SIDES = {"arms": ("shoulder", "elbow", "wrist"), "legs": ("hip", "knee", "ankle")}


def match_sides(template: dict[str, Any], rtmw: dict[str, Any], floor: float = DEFAULT_FLOOR) -> tuple[dict[str, Any], list[str]]:
    """RTMW's keypoints with left and right swapped for the arms or legs where that matches
    the template's pose better. Seen near side-on, RTMW can call the near arm the far one; the
    template says which is which (the weapon goes in the left hand)."""
    t = template["joints"]
    body = dict(rtmw["body"])
    hands = dict(rtmw.get("hands", {}))
    swapped = []
    for limbs, names in LIMB_SIDES.items():
        def cost(flip: bool) -> float:
            total = 0.0
            for name in names:
                for side, other in (("l", "r"), ("r", "l")):
                    measured = body.get(f"{other if flip else side}_{name}")
                    if measured is None or measured[2] < floor or f"{side}_{name}" not in t:
                        continue
                    total += math.hypot(measured[0] - t[f"{side}_{name}"][0], measured[1] - t[f"{side}_{name}"][1])
            return total
        straight, flipped = cost(False), cost(True)
        if flipped < 0.6 * straight:
            for name in names:
                body[f"l_{name}"], body[f"r_{name}"] = body.get(f"r_{name}"), body.get(f"l_{name}")
            body = {k: v for k, v in body.items() if v is not None}
            if limbs == "arms" and {"l", "r"} <= hands.keys():
                hands["l"], hands["r"] = hands["r"], hands["l"]
            swapped.append(limbs)
    return {**rtmw, "body": body, "hands": hands}, swapped


# A limb's joints, root first; untangling re-pairs each joint with the one before it.
CHAINS = {"arms": ("shoulder", "elbow", "wrist"), "legs": ("hip", "knee", "ankle")}
UNTANGLE = 0.75  # re-pair only when the bones come out this much shorter


def untangle(rtmw: dict[str, Any], floor: float = DEFAULT_FLOOR) -> tuple[dict[str, Any], list[str]]:
    """RTMW's keypoints with crossed limbs re-paired. Seen side-on, RTMW can give the near
    shoulder the far arm's elbow: both upper arms then run across the chest. Where swapping
    left and right for one joint of a limb (and everything past it) makes that limb's bones
    clearly shorter, the joints are re-paired."""
    body = dict(rtmw["body"])
    hands = dict(rtmw.get("hands", {}))
    fixed = []
    for limbs, names in CHAINS.items():
        for i in range(1, len(names)):
            a, b = names[i - 1], names[i]
            points = [body.get(f"{s}_{n}") for s in "lr" for n in (a, b)]
            if any(p is None or p[2] < floor for p in points):
                continue
            la, lb, ra, rb = points
            straight = math.dist(la[:2], lb[:2]) + math.dist(ra[:2], rb[:2])
            crossed = math.dist(la[:2], rb[:2]) + math.dist(ra[:2], lb[:2])
            if crossed < UNTANGLE * straight:
                for name in names[i:]:
                    body[f"l_{name}"], body[f"r_{name}"] = body.get(f"r_{name}"), body.get(f"l_{name}")
                body = {k: v for k, v in body.items() if v is not None}
                if limbs == "arms" and {"l", "r"} <= hands.keys():
                    hands["l"], hands["r"] = hands["r"], hands["l"]
                fixed.append(f"{limbs}:{b}")
    return {**rtmw, "body": body, "hands": hands}, fixed


def measured_pose(template: dict[str, Any], rtmw: dict[str, Any], floor: float = DEFAULT_FLOOR) -> tuple[dict[str, Any], dict[str, Any]]:
    """The template pose with measured joints and grip, and a report of what changed."""
    rtmw, untangled = untangle(rtmw, floor)
    rtmw, swapped = match_sides(template, rtmw, floor)
    joints = {name: list(point) for name, point in template["joints"].items()}
    drift: dict[str, float] = {}
    kept: list[str] = []
    for name, (x, y, score) in rtmw["body"].items():
        if name not in joints:
            continue
        if score < floor:
            kept.append(name)
            continue
        drift[name] = round(math.hypot(x - joints[name][0], y - joints[name][1]), 1)
        joints[name] = [round(x, 1), round(y, 1)]

    t = template["joints"]
    if "neck" in t and {"l_shoulder", "r_shoulder"} <= drift.keys():
        mid_t = [(t["l_shoulder"][i] + t["r_shoulder"][i]) / 2 for i in (0, 1)]
        mid_m = [(joints["l_shoulder"][i] + joints["r_shoulder"][i]) / 2 for i in (0, 1)]
        joints["neck"] = [round(mid_m[i] + t["neck"][i] - mid_t[i], 1) for i in (0, 1)]
        drift["neck"] = round(math.hypot(joints["neck"][0] - t["neck"][0], joints["neck"][1] - t["neck"][1]), 1)

    pose = dict(template)
    pose["joints"] = joints
    pose["measured"] = {"by": rtmw.get("model", "rtmw"), "floor": floor}
    grip = grip_from_hand(rtmw["hands"]["l"], floor)
    if grip is not None:
        pose["grip"] = {"l": grip}
    else:
        pose.pop("grip", None)

    report = {
        "drift_px": drift,
        "kept_template": kept,
        "max_drift_px": max(drift.values(), default=0.0),
        **({"sides_swapped": swapped} if swapped else {}),
        **({"untangled": untangled} if untangled else {}),
        "grip": grip,
        "hand_scores": {
            side: round(sum(p[2] for p in points) / len(points), 2) for side, points in rtmw["hands"].items()
        },
    }
    return pose, report


def measure_character(char_dir: Path, floor: float = DEFAULT_FLOOR, resegment: bool = True) -> dict[str, Any]:
    """Rewrite `pose.json` from RTMW on the painting; re-segment `part_labels.png` from it unless told not to."""
    from .pipeline import cut_layers, save_labels, segment_character  # pipeline imports this module; avoid a cycle at import time
    from .segment import audit_label_map, auto_heal_orphans
    from PIL import Image

    # An unmeasured pose.json is the template (fresh from init, or edited by hand); a measured one
    # is re-measured from the template it came from.
    template_path = char_dir / "pose.template.json"
    current = json.loads((char_dir / "pose.json").read_text())
    if "measured" not in current or not template_path.exists():
        template_path.write_text(json.dumps(current, indent=2) + "\n")
    template = json.loads(template_path.read_text())

    rtmw = run_rtmw(char_dir / "source_rgba.png")
    if not rtmw.get("found"):
        raise RuntimeError(f"RTMW found no figure in {char_dir / 'source_rgba.png'}; the template pose stays.")

    pose, report = measured_pose(template, rtmw, floor)
    # Hand corrections in character.json win over the measurement (PS09/PS11 point here).
    config = json.loads((char_dir / "character.json").read_text()) if (char_dir / "character.json").exists() else {}
    overrides = config.get("pivot_overrides", {})
    for name, point in overrides.items():
        pose["joints"][name] = [float(point[0]), float(point[1])]
    report["overridden"] = sorted(overrides)
    (char_dir / "pose.json").write_text(json.dumps(pose, indent=2) + "\n")
    (char_dir / "measurement.json").write_text(json.dumps({"report": report, "rtmw": rtmw}, indent=2) + "\n")

    if resegment:
        rgba = Image.open(char_dir / "source_rgba.png")
        labels = segment_character(rgba, pose, config.get("template"), cut_layers(char_dir, config.get("backfill"), rgba.size))
        labels, _ = auto_heal_orphans(labels)
        # Specks no part claims (a robe drip, a stray fleck) are dropped rather than left as islands.
        for island in audit_label_map(labels):
            if island["suggested_part"] is None and island["area_px"] < 64:
                x0, y0, x1, y1 = island["bbox"]
                labels[y0:y1 + 1, x0:x1 + 1] = 0
        save_labels(char_dir, labels)
    report["resegmented"] = resegment
    return report
