"""Turn picked generate.py outputs into these puppet-studio character folders.

usage: python3 assemble.py PICKS_JSON

PICKS_JSON maps each enemy and weapon name to its chosen PNG. The picks used
here were bone_guard s9101, dread_knight s9203, cultist s9302, gargoyle s9401,
weapon_bone_sword s9501, weapon_greatsword s9601 and weapon_skull_staff s9701.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "studio"))

from puppet_studio.pipeline import (  # noqa: E402
    audit_label_map,
    build_character,
    init_character,
    save_labels,
)
from puppet_studio.segment import auto_heal_orphans, segment_from_pose  # noqa: E402

TRIO = ROOT / "examples" / "poselock-trio"
VIEWPORT = [-560.0, -90.0, 1160.0, 1260.0]

ENEMIES = {
    # name: (display name, pose source, archetype, weapon, weapon tuning, viewport)
    "bone_guard": ("Wizardry Delve: Bone Guard", "hero_sword", "melee", "weapon_bone_sword",
                   {"height": 450, "grip_x": 0.5, "grip_y": 0.80, "scale": 0.95, "rest_rot": -0.48}, VIEWPORT),
    "dread_knight": ("Wizardry Delve: Dread Knight", "hero_sword", "melee", "weapon_greatsword",
                     {"height": 600, "grip_x": 0.5, "grip_y": 0.82, "scale": 0.95, "rest_rot": -0.40},
                     # The greatsword's rotated quad needs the extra room.
                     [-620.0, -90.0, 1300.0, 1560.0]),
    "cultist": ("Wizardry Delve: Shadow Cultist", "hero_sword", "caster", "weapon_skull_staff",
                {"height": 520, "grip_x": 0.5, "grip_y": 0.62, "scale": 0.98, "rest_rot": -0.26}, VIEWPORT),
    "gargoyle": ("Wizardry Delve: Crypt Gargoyle", "goblin_axe", "melee", None, None, VIEWPORT),
}

# The gargoyle's head and right arm sit right of the goblin pose's; these
# joints (source pixels) put the head and arm capsules on its art.
JOINT_OVERRIDES = {
    "gargoyle": {
        "nose": [500, 448], "r_eye": [463, 413], "l_eye": [515, 415], "r_ear": [395, 410], "l_ear": [540, 402],
        "neck": [440, 500], "l_shoulder": [500, 505], "l_elbow": [570, 575], "l_wrist": [650, 570],
    },
}


def key_green(rgba: np.ndarray) -> np.ndarray:
    """Clear chroma green (including pockets the border flood fill can't reach) and pull spill out of edges."""
    a = rgba.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    key = (g > 120) & (g - np.maximum(r, b) > 60)
    a[..., 3] = np.where(key, 0, a[..., 3])
    cap = np.maximum(r, b) + 12
    a[..., 1] = np.where(g > cap, cap, g)
    return a.clip(0, 255).astype(np.uint8)


def weapon_cutout(src: Path, height: int) -> Image.Image:
    img = Image.fromarray(key_green(np.array(Image.open(src).convert("RGBA"))), "RGBA")
    img = img.crop(img.getbbox())
    width = max(1, round(img.width * height / img.height))
    img = img.resize((width, height), Image.LANCZOS)
    pad = Image.new("RGBA", (width + 2, height + 2), (0, 0, 0, 0))
    pad.alpha_composite(img, (1, 1))
    return pad


def main() -> None:
    picks = json.loads(Path(sys.argv[1]).read_text())
    staging = HERE / "_staging"
    staging.mkdir(exist_ok=True)
    for name, (title, pose_from, archetype, weapon_name, tuning, viewport) in ENEMIES.items():
        weapon = None
        if weapon_name:
            path = staging / f"{weapon_name}.png"
            weapon_cutout(Path(picks[weapon_name]), tuning["height"]).save(path)
            weapon = {"file": str(path), **{k: v for k, v in tuning.items() if k != "height"}}
        char = HERE / name
        init_character(char, Path(picks[name]), TRIO / pose_from / "pose.json", name=title,
                       archetype=archetype, weapon=weapon, viewport=viewport, bake_scale=0.376471, auto_heal=True)

        pose = json.loads((char / "pose.json").read_text())
        if name in JOINT_OVERRIDES:
            pose["joints"].update(JOINT_OVERRIDES[name])
            (char / "pose.json").write_text(json.dumps(pose, indent=2) + "\n")

        rgba = key_green(np.array(Image.open(char / "source_rgba.png").convert("RGBA")))
        Image.fromarray(rgba, "RGBA").save(char / "source_rgba.png")
        labels, _ = auto_heal_orphans(segment_from_pose(Image.fromarray(rgba, "RGBA"), pose))
        # Specks no part claims (a robe drip) are dropped rather than left as islands.
        for island in audit_label_map(labels):
            if island["suggested_part"] is None and island["area_px"] < 64:
                x0, y0, x1, y1 = island["bbox"]
                labels[y0:y1 + 1, x0:x1 + 1] = 0
        save_labels(char, labels)
        build_character(char, bake=True, save_frames=True)
        audit = json.loads((char / "audit.json").read_text())
        print(name, audit["status"], audit["assertions"]["warnings"], flush=True)

    for leftover in staging.iterdir():
        leftover.unlink()
    staging.rmdir()


if __name__ == "__main__":
    main()
