"""View templates (docs/views.md): which way a figure faces decides its mannequin and how it moves."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio.pipeline import build_character  # noqa: E402
from puppet_studio.spec_builder import FACINGS  # noqa: E402
from puppet_studio.templates import list_templates, load_template, render_mannequin  # noqa: E402

HERO = REPO_ROOT / "examples/poselock-trio/hero_sword"
VIEWS = REPO_ROOT / "docs" / "views.md"


def spec_for(facing: str | None) -> dict:
    """The hero rig's built spec with character.json `facing` set (None: left out)."""
    with tempfile.TemporaryDirectory() as tmp:
        char = Path(tmp) / "hero"
        shutil.copytree(HERO, char, ignore=shutil.ignore_patterns("build", "baked", "parts", "label_overlay.png"))
        cfg = json.loads((char / "character.json").read_text())
        cfg.pop("facing", None)
        if facing is not None:
            cfg["facing"] = facing
        (char / "character.json").write_text(json.dumps(cfg))
        build_character(char, bake=False)
        return json.loads((char / "build" / "puppet.spec.json").read_text())


def values(spec: dict, param: str, node: str, variant: str) -> list[float] | None:
    """The cell values of the `param` binding on `node` for `variant`, or None without one."""
    for b in spec["structure"]["bindings"]:
        if b["params"] == [param] and b["node"] == node and variant in b["values"]:
            return [c["value"] for c in b["values"][variant]["cells"]]
    return None


class TestViewTemplates(unittest.TestCase):
    def test_every_template_says_which_way_it_faces_and_the_views_page_names_it(self):
        page = VIEWS.read_text()
        for template_id in list_templates():
            template = load_template(template_id)
            self.assertIn(template.get("facing", "right"), FACINGS, template_id)
            self.assertIn(f"`{template_id}`", page, f"docs/views.md does not say when to use {template_id}")

    def test_a_turned_figure_draws_its_far_arm_behind_the_torso(self):
        template = load_template("battle-side")
        self.assertEqual(template["arms_behind"], ["r"])
        image = np.array(render_mannequin(template))
        j = template["pose"]["joints"]
        # Halfway down the far upper arm lies inside the torso, which is drawn over it.
        mid = [(j["r_shoulder"][0] + j["r_elbow"][0]) // 2, (j["r_shoulder"][1] + j["r_elbow"][1]) // 2]
        torso = np.array([int(c, 16) for c in (template["colours"]["torso"][1:3], template["colours"]["torso"][3:5], template["colours"]["torso"][5:7])])
        self.assertEqual(image[mid[1], mid[0]].tolist(), torso.tolist())

    def test_feet_point_the_way_the_template_says(self):
        front = load_template("lineup-front")
        image = np.array(render_mannequin(front))
        ankle = front["pose"]["joints"]["r_ankle"]
        # A front-facing figure's feet splay out: the figure's right foot reaches to screen left of its ankle.
        reach = int(ankle[0] - front["widths"]["foot"] * 0.6)
        self.assertFalse(np.array_equal(image[int(ankle[1]) + 20, reach], [0, 255, 0]))


@unittest.skipUnless(shutil.which("cargo") or (REPO_ROOT / "target/release").exists(), "needs the core build")
class TestFacingMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.right = spec_for(None)
        cls.left = spec_for("left")
        cls.viewer = spec_for("viewer")

    def test_a_left_facing_figure_moves_as_the_right_facing_one_mirrored(self):
        for node in ("arm_l_pivot", "forearm_l_pivot", "head_pivot", "weapon_pivot"):
            right = values(self.right, "attack", node, "TransformRZ")
            left = values(self.left, "attack", node, "TransformRZ")
            self.assertIsNotNone(right, node)
            self.assertEqual(left, [-v for v in right], node)
        # The body lunges the other way: x deltas negated, y deltas the same.
        right_cage = values(self.right, "attack", "body_cage", "Deform")[-1]
        left_cage = values(self.left, "attack", "body_cage", "Deform")[-1]
        self.assertTrue(any(right_cage[0::2]), "the right-facing body lunges sideways")
        self.assertEqual(left_cage[0::2], [-v for v in right_cage[0::2]])
        self.assertEqual(left_cage[1::2], right_cage[1::2])

    def test_a_figure_facing_the_viewer_looms_instead_of_lunging_sideways(self):
        self.assertEqual(values(self.viewer, "attack", "root", "TransformSX"), [1.0, 1.1])
        self.assertEqual(values(self.viewer, "attack", "root", "TransformSY"), [1.0, 1.1])
        self.assertIsNotNone(values(self.viewer, "attack", "root", "TransformTY"), "the feet stay planted")
        self.assertIsNone(values(self.right, "attack", "root", "TransformSX"), "a right-facing rig is unchanged")

    def test_an_unknown_facing_is_refused(self):
        with self.assertRaisesRegex(ValueError, "facing is one of right, left, viewer"):
            spec_for("up")


if __name__ == "__main__":
    unittest.main()
