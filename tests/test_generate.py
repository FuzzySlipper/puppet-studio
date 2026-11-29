"""Templates and generation helpers that run without a ComfyUI host."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio.generate import cut_out_weapon, load_style, weapon_silhouette
from puppet_studio.templates import compose_prompt, list_templates, load_template, render_mannequin


class TestTemplates(unittest.TestCase):
    def test_every_template_renders_its_arms_clear_of_the_torso(self):
        for template_id in list_templates():
            template = load_template(template_id)
            image = np.array(render_mannequin(template))
            self.assertEqual(image.shape[:2], (template["size"][1], template["size"][0]))
            j = template["pose"]["joints"]
            for side in ("r", "l"):
                # A fist sits on painted mannequin, well away from the hip on the same side.
                fist = j[f"{side}_wrist"]
                self.assertFalse(np.array_equal(image[int(fist[1]), int(fist[0])], [0, 255, 0]), template_id)
                self.assertGreater(math.dist(fist, j[f"{side}_hip"]), 100, f"{template_id} {side} fist hugs the hip")

    def test_colours_override_regions_and_unknown_regions_are_refused(self):
        template = load_template("humanoid-armsclear")
        j = template["pose"]["joints"]
        mid = [(j["l_elbow"][0] + j["l_wrist"][0]) // 2, (j["l_elbow"][1] + j["l_wrist"][1]) // 2]
        image = np.array(render_mannequin(template, {"forearm": "#102030"}))
        self.assertEqual(image[mid[1], mid[0]].tolist(), [16, 32, 48])
        with self.assertRaises(KeyError):
            render_mannequin(template, {"tail": "#000000"})

    def test_prompt_is_style_prefix_subject_pose_words_and_suffix(self):
        template = load_template("humanoid-armsclear")
        style = load_style("retro-dark-fantasy")
        prompt = compose_prompt(template, style, "a red cultist")
        self.assertTrue(prompt.startswith(style["prefix"]))
        self.assertIn("a red cultist full-body figure", prompt)
        self.assertTrue(prompt.endswith(style["suffix"]))


class TestWeaponCutOut(unittest.TestCase):
    def test_the_grip_point_follows_the_handle_through_crop_and_scale(self):
        silhouette, grip, spec = weapon_silhouette("sword")
        with tempfile.TemporaryDirectory() as tmp:
            painted = Path(tmp) / "painted.png"
            silhouette.save(painted)  # stands in for a painting that kept the silhouette's shape
            out = Path(tmp) / "weapon.png"
            result = cut_out_weapon(painted, list(grip), spec["height"], out)
            cut = Image.open(out)
            self.assertEqual(cut.height, spec["height"] + 2)
            x = round(result["grip_x"] * cut.width)
            y = round(result["grip_y"] * cut.height)
            # The grip lands on the handle: opaque, between the guard and the pommel.
            self.assertGreater(np.array(cut)[y, x, 3], 200)
            self.assertAlmostEqual(result["grip_x"], 0.5, delta=0.02)


if __name__ == "__main__":
    unittest.main()
