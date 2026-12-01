"""Character templates: a pose, the mannequin drawn from it, and the prompt that dresses it.

A template (`templates/<id>/template.json` + `pose.json`) fixes what a rig
needs from a painting before it is generated: where the joints are, that the
arms are held clear of the body (so moving them reveals no unpainted body,
see audits PS08), where wings go, and which fist holds a weapon. The
mannequin is drawn from the template's own joints, so the picture the
generator starts from and the pose the rig is cut with always agree.
`render_mannequin` colours each named region from the template's defaults
or a character's overrides; the generator keeps those colours as hints.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from . import REPO_ROOT

TEMPLATES_DIR = REPO_ROOT / "templates"
OUTLINE = (28, 22, 18)
GROUND = (0, 255, 0)


def list_templates() -> list[str]:
    return sorted(p.parent.name for p in TEMPLATES_DIR.glob("*/template.json"))


def load_template(template_id: str) -> dict[str, Any]:
    folder = TEMPLATES_DIR / template_id
    if not (folder / "template.json").exists():
        raise FileNotFoundError(f"No template '{template_id}' in {TEMPLATES_DIR}; templates: {', '.join(list_templates())}")
    template = json.loads((folder / "template.json").read_text())
    template["pose"] = json.loads((folder / "pose.json").read_text())
    template["dir"] = str(folder)
    return template


def parse_colour(value: str | list[int]) -> tuple[int, int, int]:
    if isinstance(value, list):
        return (int(value[0]), int(value[1]), int(value[2]))
    text = value.lstrip("#")
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))


def _capsule(draw: ImageDraw.ImageDraw, a: list[float], b: list[float], radius: float, fill: tuple[int, int, int]) -> None:
    draw.line([tuple(a), tuple(b)], fill=OUTLINE, width=int(radius * 2 + 8))
    for p in (a, b):
        draw.ellipse([p[0] - radius - 4, p[1] - radius - 4, p[0] + radius + 4, p[1] + radius + 4], fill=OUTLINE)
    draw.line([tuple(a), tuple(b)], fill=fill, width=int(radius * 2))
    for p in (a, b):
        draw.ellipse([p[0] - radius, p[1] - radius, p[0] + radius, p[1] + radius], fill=fill)


def _toward(a: list[float], b: list[float], t: float) -> list[float]:
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]


def render_mannequin(template: dict[str, Any], colours: dict[str, Any] | None = None) -> Image.Image:
    """The template's flat-colour mannequin on a chroma-green ground, coloured by region."""
    palette = {name: parse_colour(c) for name, c in template["colours"].items()}
    for name, c in (colours or {}).items():
        if name not in palette:
            raise KeyError(f"'{name}' is not a region of template '{template['id']}'; regions: {', '.join(sorted(palette))}")
        palette[name] = parse_colour(c)

    width, height = template["size"]
    image = Image.new("RGB", (width, height), GROUND)
    draw = ImageDraw.Draw(image)
    j = template["pose"]["joints"]
    w = template["widths"]

    for wing in template.get("wings", []):  # behind everything
        points = [tuple(p) for p in wing]
        draw.polygon(points, fill=palette["wing"], outline=OUTLINE, width=5)

    # Feet point the way the figure faces, or splay out for one facing the viewer.
    feet = template.get("feet", {"r": [1.0, 0.0], "l": [1.0, 0.0]})
    for side in ("r", "l"):
        _capsule(draw, j[f"{side}_hip"], j[f"{side}_knee"], w["thigh"], palette["thigh"])
        _capsule(draw, j[f"{side}_knee"], j[f"{side}_ankle"], w["shin"], palette["shin"])
        dx, dy = feet[side]
        ankle = j[f"{side}_ankle"]
        foot = [ankle[0] + w["foot"] * dx, ankle[1] + 6 + w["foot"] * dy]
        _capsule(draw, ankle, foot, w["shin"] * 0.8, palette["shin"])

    # A far arm in a turned view goes behind the torso (template "arms_behind").
    behind = template.get("arms_behind", [])
    for side in behind:
        _arm(draw, j, w, palette, side)

    rs, ls, rh, lh = j["r_shoulder"], j["l_shoulder"], j["r_hip"], j["l_hip"]
    torso = [(rs[0] - w["chest"], rs[1] - 8), (ls[0] + w["chest"], ls[1] - 8),
             (lh[0] + w["waist"], lh[1] - 20), (rh[0] - w["waist"], rh[1] - 20)]
    draw.polygon(torso, fill=palette["torso"], outline=OUTLINE, width=5)
    belt_y = (rh[1] + lh[1]) / 2 - 30
    draw.rectangle([rh[0] - w["waist"], belt_y, lh[0] + w["waist"], belt_y + 26], fill=palette["belt"], outline=OUTLINE, width=4)
    draw.polygon([(rh[0] - w["waist"] + 10, belt_y + 26), (lh[0] + w["waist"] - 10, belt_y + 26),
                  (lh[0] - 4, belt_y + w["tabard"]), (rh[0] + 4, belt_y + w["tabard"])],
                 fill=palette["tabard"], outline=OUTLINE, width=4)

    _capsule(draw, j["neck"], _toward(j["neck"], j["nose"], 0.45), w["neck"], palette["skin"])
    head_dx, head_dy = template.get("head_offset", [-8, -14])  # the head's centre from the nose
    hx, hy = j["nose"][0] + head_dx, j["nose"][1] + head_dy
    rx, ry = w["head"]
    draw.ellipse([hx - rx - 4, hy - ry - 4, hx + rx + 4, hy + ry + 4], fill=OUTLINE)
    draw.ellipse([hx - rx, hy - ry, hx + rx, hy + ry], fill=palette["head"])

    for side in ("r", "l"):
        if side not in behind:
            _arm(draw, j, w, palette, side)
    return image


def _arm(draw: ImageDraw.ImageDraw, j: dict[str, Any], w: dict[str, Any], palette: dict[str, tuple[int, int, int]], side: str) -> None:
    shoulder, elbow, wrist = j[f"{side}_shoulder"], j[f"{side}_elbow"], j[f"{side}_wrist"]
    _capsule(draw, shoulder, elbow, w["upperarm"], palette["upperarm"])
    _capsule(draw, elbow, wrist, w["forearm"], palette["forearm"])
    fist = _toward(elbow, wrist, 1.18)
    r = w["fist"]
    draw.ellipse([fist[0] - r - 4, fist[1] - r - 4, fist[0] + r + 4, fist[1] + r + 4], fill=OUTLINE)
    draw.ellipse([fist[0] - r, fist[1] - r, fist[0] + r, fist[1] + r], fill=palette["skin"])
    p = w["pauldron"]
    draw.ellipse([shoulder[0] - p - 4, shoulder[1] - p * 0.8 - 4, shoulder[0] + p + 4, shoulder[1] + p * 0.8 + 4], fill=OUTLINE)
    draw.ellipse([shoulder[0] - p, shoulder[1] - p * 0.8, shoulder[0] + p, shoulder[1] + p * 0.8], fill=palette["pauldron"])


def compose_prompt(template: dict[str, Any], style: dict[str, Any], subject: str, armed: bool = True) -> str:
    """The style's prefix, the subject, the template's pose words (with armed or unarmed hands) and the style's suffix."""
    pose = template["prompt"].replace("{hands}", template["hands"]["armed" if armed else "unarmed"])
    return " ".join(part.strip() for part in (style.get("prefix", ""), subject, pose, style.get("suffix", "")) if part.strip())
