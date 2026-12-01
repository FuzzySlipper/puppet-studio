"""Rig audits for the failures that show when a puppet moves.

Each check reads the character folder's source, labels, pose and config, so
it runs on every build without baking. Thresholds were calibrated on the
Rusty Tales Wizardry Delve enemies and the poselock-trio (2026-11-28): rigs
cut from template joints and a gargoyle whose wing was labelled as arm fail;
measured rigs pass. Every warning names the fix.

- limb contact (tear risk): a limb lying along the body hides body that was
  never painted; moving the limb shows the hole.
- limb bleed: limb pixels far from their bone (a wing, cape, sleeve) swing
  with the limb.
- grip: the weapon pivot sits on a painted fist near the measured wrist, and
  the weapon image is solid at its grip point.
- unmeasured joints: structural joints RTMW was unsure of keep the template's.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import PART_NAME_TO_ID

# Contact beyond the shoulder hinge, as a multiple of the limb's length. Shoulders and
# hands resting on hips measured 0.6-1.0; a sleeve fringe on a robe 2.3, a wing on a body 2.1.
CONTACT_RATIO = 1.5
# Upper arms start touching the body this far (in bone lengths) from the shoulder.
SHOULDER_HINGE = 0.45
# Limb pixels farther from the bone than this (in bone lengths) count as bleed ...
BLEED_REACH = 0.5
# ... and a limb fails when they are this share of it. Measured rigs: <= 2%;
# template-cut rigs 7-14%; a wing labelled as arm 33-54%.
BLEED_SHARE = 0.05
# The fist point must sit on painted pixels (share of a disk of 0.15 forearm lengths) ...
FIST_PAINTED = 0.6
# ... within this many forearm lengths of the measured wrist ...
FIST_REACH = 0.7
# ... and the weapon image must be solid there (share of a 7x7 patch).
HANDLE_SOLID = 0.5
STRUCTURAL_JOINTS = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
                     "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]

LIMBS = [
    # part, hinge joint, far joint, far-end extension along the bone (forearms run past the wrist to the fist)
    ("upperarm_r", "r_shoulder", "r_elbow", 1.0),
    ("upperarm_l", "l_shoulder", "l_elbow", 1.0),
    ("forearm_r", "r_elbow", "r_wrist", 1.32),
    ("forearm_l", "l_elbow", "l_wrist", 1.32),
    # Legs, when a template cuts them into parts (shins run on past the ankle to the foot).
    ("thigh_r", "r_hip", "r_knee", 1.0),
    ("thigh_l", "l_hip", "l_knee", 1.0),
    ("shin_r", "r_knee", "r_ankle", 1.18),
    ("shin_l", "l_knee", "l_ankle", 1.18),
]


def _dilate3(mask: np.ndarray) -> np.ndarray:
    """A mask grown by one pixel in all eight directions (the studio avoids a scipy dependency)."""
    padded = np.pad(mask, 1)
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= padded[dy:dy + h, dx:dx + w]
    return out


def _segment_distance(xx: np.ndarray, yy: np.ndarray, a: list[float], b: list[float]) -> np.ndarray:
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    length2 = max(dx * dx + dy * dy, 1e-6)
    t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / length2, 0.0, 1.0)
    return np.hypot(xx - (ax + t * dx), yy - (ay + t * dy))


def _extend(a: list[float], b: list[float], t: float) -> list[float]:
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]


def _box(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def run_audits(char_dir: Path, labels: np.ndarray | None = None, painted_body: np.ndarray | None = None) -> dict[str, Any]:
    """Run every check on `labels` as built (default `part_labels.png`); returns
    {"checks": {...}, "warnings": [...], "highlights": {...}} for the audit and its sheet.
    `painted_body` is where See-through paints the body whole (its backfill): a limb lying
    there over the body shows painted body when it moves, so it is no tear risk."""
    cfg = json.loads((char_dir / "character.json").read_text())
    pose = json.loads((char_dir / "pose.json").read_text())
    joints = pose["joints"]
    if labels is None:
        labels = np.array(Image.open(char_dir / "part_labels.png").convert("L"))
    source = np.array(Image.open(char_dir / "source_rgba.png").convert("RGBA"))
    painted = source[..., 3] > 20
    h, w = labels.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    body = (labels == PART_NAME_TO_ID["body_legs"]) | (labels == PART_NAME_TO_ID["head"])
    body_edge = _dilate3(body)

    # A template may widen a threshold for the bodies it makes (see templates/<id>/template.json "audit").
    overrides: dict[str, Any] = {}
    if cfg.get("template"):
        from .templates import load_template

        overrides = load_template(cfg["template"]).get("audit", {})
    bleed_reach = float(overrides.get("bleed_reach", BLEED_REACH))

    checks: dict[str, Any] = {"contact": {}, "bleed": {}}
    warnings: list[str] = []
    highlights: dict[str, np.ndarray] = {}

    for part, hinge, far, extend in LIMBS:
        mask = labels == PART_NAME_TO_ID[part]
        if not mask.any():
            continue
        a, b = joints[hinge], _extend(joints[hinge], joints[far], extend)
        length = math.dist(joints[hinge], joints[far])

        touching = mask & body_edge
        if painted_body is not None:
            touching &= ~painted_body
        if part.startswith(("upperarm", "thigh")):
            touching &= np.hypot(xx - a[0], yy - a[1]) > SHOULDER_HINGE * length
        contact = int(touching.sum())
        ratio = contact / max(length, 1.0)
        checks["contact"][part] = {"px": contact, "ratio": round(ratio, 2)}
        if ratio > CONTACT_RATIO:
            highlights[f"contact:{part}"] = touching
            warnings.append(
                f"PS08_LIMB_CONTACT: {part} lies along the body for {contact} px ({ratio:.1f}x its length; limit "
                f"{CONTACT_RATIO}) at {_box(touching)}, so moving it shows body that was never painted (backfill smears colour "
                f"there, which passes in a quick swing, not a long reveal). Fix: brush the "
                f"pixels that belong to the body (cloth, fringe) to body_legs in `puppet-studio serve`, or regenerate with "
                f"the limb clear of the body."
            )

        # Reach is measured against the drawn bone: a forearm runs on past the wrist to the fist.
        bone = math.dist(a, b)
        far_px = mask & (_segment_distance(xx, yy, a, b) > bleed_reach * bone)
        share = float(far_px.sum()) / float(mask.sum())
        checks["bleed"][part] = {"px": int(far_px.sum()), "share": round(share, 3)}
        if share > BLEED_SHARE:
            highlights[f"bleed:{part}"] = far_px
            warnings.append(
                f"PS09_LIMB_BLEED: {share:.0%} of {part} ({int(far_px.sum())} px at {_box(far_px)}) is more than "
                f"{bleed_reach} bone lengths from its bone and will swing with it (limit {BLEED_SHARE:.0%}): a wing, cape "
                f"or sleeve labelled as limb, or a misplaced joint. Fix: brush those pixels to body_legs in "
                f"`puppet-studio serve`, or correct the joint (`pivot_overrides` in character.json, then "
                f"`puppet-studio measure <char>`)."
            )

    weapon = cfg.get("weapon")
    if weapon:
        grip = pose.get("grip", {}).get("l")
        fist = joints.get("l_fist") or (grip["point"] if grip else _extend(joints["l_elbow"], joints["l_wrist"], 1.18))
        forearm = math.dist(joints["l_elbow"], joints["l_wrist"])
        radius = max(10.0, 0.15 * forearm)
        on_fist = float(painted[np.hypot(xx - fist[0], yy - fist[1]) <= radius].mean())
        reach = math.dist(fist, joints["l_wrist"]) / max(forearm, 1.0)
        art = np.array(Image.open(char_dir / weapon["file"]).convert("RGBA"))
        gx = round(float(weapon.get("grip_x", 0.5)) * (art.shape[1] - 1))
        gy = round(float(weapon.get("grip_y", 0.78)) * (art.shape[0] - 1))
        handle = float((art[max(0, gy - 3):gy + 4, max(0, gx - 3):gx + 4, 3] > 20).mean())
        checks["grip"] = {
            "source": "l_fist" if "l_fist" in joints else ("measured" if grip else "guessed"),
            "point": [round(float(fist[0]), 1), round(float(fist[1]), 1)],
            "painted": round(on_fist, 2),
            "reach": round(reach, 2),
            "handle_solid": round(handle, 2),
        }
        problems = []
        if on_fist < FIST_PAINTED:
            problems.append(f"only {on_fist:.0%} of the area round it is painted (want {FIST_PAINTED:.0%})")
        if reach > FIST_REACH:
            problems.append(f"it is {reach:.2f} forearm lengths from the wrist (limit {FIST_REACH})")
        if handle < HANDLE_SOLID:
            problems.append(
                f"{weapon['file']} is only {handle:.0%} solid at grip_x/grip_y ({gx}, {gy}); point them at the handle"
            )
        if problems:
            highlights["grip"] = np.hypot(xx - fist[0], yy - fist[1]) <= radius
            warnings.append(
                f"PS10_GRIP: the weapon pivot at ({fist[0]:.0f}, {fist[1]:.0f}) is off the fist: {'; '.join(problems)}. "
                f"Fix: `puppet-studio measure <char>` (or set joints.l_fist in pose.json by hand)."
            )

    measured = pose.get("measured")
    if measured and (char_dir / "measurement.json").exists():
        report = json.loads((char_dir / "measurement.json").read_text())["report"]
        # A joint set in pivot_overrides has been checked and placed by hand.
        overridden = set(report.get("overridden", []))
        unsure = [j for j in report.get("kept_template", []) if j in STRUCTURAL_JOINTS and j not in overridden]
        checks["drift"] = {"max_px": report["max_drift_px"], "kept_template": report.get("kept_template", [])}
        if unsure:
            warnings.append(
                f"PS11_JOINT_UNMEASURED: RTMW was unsure of {', '.join(unsure)} (score < {measured.get('floor')}); "
                f"the template's position is used. Check build/audit/sheet.png, then place it with "
                f"`puppet-studio pick <char> --seed N --pivot JOINT=X,Y` (or character.json `pivot_overrides` and "
                f"`puppet-studio measure <char>`), even where the template's position is right, to record the check."
            )
    return {"checks": checks, "warnings": warnings, "highlights": highlights}


def write_sheet(char_dir: Path, result: dict[str, Any], frame_paths: list[Path]) -> Path:
    """build/audit/sheet.png: the source with joints, grip and every failing region marked, beside baked frames."""
    out_dir = char_dir / "build" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    pose = json.loads((char_dir / "pose.json").read_text())
    source = Image.open(char_dir / "source_rgba.png").convert("RGBA")
    base = Image.new("RGBA", source.size, (58, 60, 70, 255))
    base.alpha_composite(source)
    overlay = np.zeros((source.height, source.width, 4), np.uint8)
    colours = {"contact": (255, 0, 255, 170), "bleed": (255, 60, 40, 170), "grip": (255, 220, 0, 150)}
    for key, mask in result["highlights"].items():
        for _ in range(3):  # thicken thin regions (a contact border) so they read at sheet size
            mask = _dilate3(mask)
        overlay[mask] = colours[key.split(":")[0]]
    base.alpha_composite(Image.fromarray(overlay, "RGBA"))
    draw = ImageDraw.Draw(base)
    for x, y in pose["joints"].values():
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(0, 230, 255), width=3)
    grip = result["checks"].get("grip")
    if grip:
        x, y = grip["point"]
        draw.ellipse([x - 10, y - 10, x + 10, y + 10], outline=(255, 255, 255), width=3)

    tiles = [base.convert("RGB")]
    for path in frame_paths:
        frame = Image.open(path).convert("RGBA")
        bg = Image.new("RGBA", frame.size, (58, 60, 70, 255))
        bg.alpha_composite(frame)
        tiles.append(bg.convert("RGB"))
    height = 512
    caption = 22
    tiles = [t.resize((max(1, round(t.width * height / t.height)), height)) for t in tiles]
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), height + caption), (20, 20, 24))
    x = 0
    for tile in tiles:
        sheet.paste(tile, (x, caption))
        x += tile.width + 8
    found = sorted({key.replace(":", " ") for key in result["highlights"]})
    text = (f"{char_dir.name}: " + (", ".join(found) if found else "no rig warnings")
            + "   magenta contact (tear risk) / red bleed / yellow grip / cyan joints")
    ImageDraw.Draw(sheet).text((6, 5), text, fill=(235, 235, 235))
    path = out_dir / "sheet.png"
    sheet.save(path)
    return path
