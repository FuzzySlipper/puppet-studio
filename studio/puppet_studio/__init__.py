"""puppet-studio: Hybrid Monkey+Agent 2D/2.5D character studio on Catchlight core."""

from pathlib import Path

__version__ = "0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_BIN = REPO_ROOT / "target/release/puppet-studio-core"

PART_NAMES = [
    "body_legs",
    "head",
    "upperarm_r",
    "forearm_r",
    "upperarm_l",
    "forearm_l",
]

# Legs cut into parts of their own, for templates that pose them (template "legs": "parts");
# otherwise they belong to body_legs. Their ids follow the others', so no rig's ids change.
LEG_PARTS = ["thigh_r", "shin_r", "thigh_l", "shin_l"]
ALL_PARTS = PART_NAMES + LEG_PARTS

PART_NAME_TO_ID = {name: idx + 1 for idx, name in enumerate(ALL_PARTS)}

# Default draw order (higher draws in front); a character's `z_order` overrides it. The far
# arm (r) is behind the body, the near arm (l) and the head in front.
PART_Z = {
    "body_legs": 0.0,
    "head": 4.0,
    "upperarm_r": -2.0,
    "forearm_r": -1.0,
    "upperarm_l": 2.0,
    "forearm_l": 3.5,
    # Legs: the far leg (r) behind the body, the near one in front of it and behind the near arm.
    "thigh_r": -1.6,
    "shin_r": -1.4,
    "thigh_l": 1.0,
    "shin_l": 1.2,
}
PART_ID_TO_NAME = {idx + 1: name for idx, name in enumerate(ALL_PARTS)}

# High-contrast overlay palette for the Part-Mask Brush UI (RGBA).
PART_COLORS = {
    "body_legs": [76, 175, 255, 130],
    "head": [255, 210, 76, 145],
    "upperarm_r": [255, 110, 110, 145],
    "forearm_r": [255, 165, 64, 155],
    "upperarm_l": [110, 235, 155, 145],
    "forearm_l": [210, 125, 255, 155],
    "thigh_r": [255, 120, 200, 145],
    "shin_r": [255, 235, 120, 150],
    "thigh_l": [90, 220, 235, 145],
    "shin_l": [170, 255, 90, 150],
}
