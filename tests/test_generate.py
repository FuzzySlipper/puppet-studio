"""Templates and generation helpers that run without a ComfyUI host."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import comfy
from puppet_studio import generate as gen
from puppet_studio.generate import cut_out_weapon, load_style, weapon_silhouette
from puppet_studio.templates import compose_prompt, list_templates, load_template, render_mannequin


class TestTemplates(unittest.TestCase):
    def test_the_rig_safe_templates_render_their_arms_clear_of_the_torso(self):
        # View templates (docs/views.md) hold the arms near the body and rely on See-through backfill.
        for template_id in ("humanoid-armsclear", "beast-crouched-winged"):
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

    def test_hands_follow_whether_a_weapon_is_asked_for(self):
        template = load_template("humanoid-armsclear")
        style = load_style("retro-dark-fantasy")
        armed = compose_prompt(template, style, "a ghoul", armed=True)
        bare = compose_prompt(template, style, "a ghoul", armed=False)
        self.assertIn("fists", armed)
        self.assertNotIn("fists", bare)
        self.assertIn("claws", bare)
        self.assertNotIn("{hands}", armed + bare)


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


class TestRecord(unittest.TestCase):
    def setUp(self):
        # Stand-in for a ComfyUI host: each "painting" is the uploaded start image.
        self._upload, self._run = comfy.upload, comfy.run
        self.uploaded = {}

        def upload(host, path):
            self.uploaded[path.name] = Path(path).read_bytes()
            return path.name

        def run(host, graph, out):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(self.uploaded[graph["init"]["inputs"]["image"]])

        comfy.upload, comfy.run = upload, run

    def tearDown(self):
        comfy.upload, comfy.run = self._upload, self._run

    def test_generate_records_everything_and_from_record_repaints_pruned_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            char = Path(tmp) / "ghoul"
            gen.generate_character(char, "humanoid-armsclear", "retro-dark-fantasy", "a grey ghoul", [1, 2, 3], "host:1",
                                   colours={"torso": "#404040"}, weapon={"kind": "sword", "subject": "a sword", "seeds": [7, 8]})
            record = json.loads((char / "generation.json").read_text())
            self.assertEqual(record["template"]["id"], "humanoid-armsclear")
            self.assertIn("a grey ghoul", record["prompt"])
            self.assertEqual(sorted(record["candidates"]), ["1", "2", "3"])
            self.assertEqual(sorted(record["weapon"]["candidates"]), ["7", "8"])

            record["picked"] = {"seed": 2, "weapon_seed": 7}
            (char / "generation.json").write_text(json.dumps(record))
            gen.prune_candidates(char)
            self.assertFalse((char / "candidates" / "seed-1.png").exists())

            again = gen.regenerate_from_record(char, "host:1")
            self.assertEqual(sorted(again["candidates"]), ["1", "2", "3"])
            self.assertEqual(sorted(again["weapon"]["candidates"]), ["7", "8"])
            self.assertNotIn("pruned", again)
            self.assertEqual(again["picked"], {"seed": 2, "weapon_seed": 7}, "the pick survives a repaint")

    def test_rebuild_needs_a_pick(self):
        with tempfile.TemporaryDirectory() as tmp:
            char = Path(tmp) / "ghoul"
            gen.generate_character(char, "humanoid-armsclear", "retro-dark-fantasy", "a ghoul", [1], "host:1")
            with self.assertRaises(ValueError):
                gen.rebuild_character(char)


if __name__ == "__main__":
    unittest.main()
