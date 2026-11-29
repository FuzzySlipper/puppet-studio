"""Measured poses and grips: the geometry `puppet-studio measure` applies to RTMW keypoints.

The RTMW run itself needs the measure venv; `test_measure_hero_end_to_end`
skips without it (`puppet-studio setup-measure`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio.measure import grip_from_hand, measure_character, measure_python, measured_pose

HERO = REPO_ROOT / "examples/poselock-trio/hero_sword"


def fist(cx: float, cy: float, knuckle_dx: float, knuckle_dy: float, score: float = 5.0) -> list[list[float]]:
    """A 21-point hand whose knuckles run pinky->index along (knuckle_dx, knuckle_dy), fingers curled round (cx, cy)."""
    hand = [[cx - 30, cy + 10, score]] + [[cx - 15, cy - 10, score]] * 4
    for finger in range(4):
        t = finger / 3 - 0.5  # index (finger 0) at +0.5 along the knuckle line, pinky at -0.5
        kx, ky = cx - t * knuckle_dx, cy - t * knuckle_dy
        hand += [[kx, ky, score], [kx + 6, ky, score], [kx + 6, ky + 6, score], [kx, ky + 6, score]]
    return hand


class TestGripFromHand(unittest.TestCase):
    def test_upright_handle_has_zero_rest_rotation(self):
        # Index knuckle straight above the pinky knuckle in the image: the handle points up.
        grip = grip_from_hand(fist(100, 200, 0, -40))
        self.assertIsNotNone(grip)
        self.assertAlmostEqual(grip["rest_rot"], 0.0, places=3)

    def test_handle_leaning_right_is_negative(self):
        grip = grip_from_hand(fist(100, 200, 30, -30))
        self.assertAlmostEqual(grip["rest_rot"], -math.pi / 4, places=3)

    def test_centre_is_the_mean_of_finger_points(self):
        grip = grip_from_hand(fist(100, 200, 0, -40))
        self.assertAlmostEqual(grip["point"][0], 103.0, places=1)
        self.assertAlmostEqual(grip["point"][1], 203.0, places=1)

    def test_unsure_hands_give_no_grip(self):
        self.assertIsNone(grip_from_hand(fist(100, 200, 0, -40, score=1.0)))


class TestMeasuredPose(unittest.TestCase):
    def test_confident_joints_replace_the_template_and_the_neck_follows_the_shoulders(self):
        template = {"size": [100, 100], "joints": {
            "neck": [50, 20], "l_shoulder": [60, 25], "r_shoulder": [40, 25], "l_wrist": [70, 50]}}
        rtmw = {
            "model": "test",
            "body": {"l_shoulder": [64, 27, 5.0], "r_shoulder": [44, 27, 5.0], "l_wrist": [90, 90, 1.0]},
            "hands": {"l": fist(80, 60, 0, -10), "r": fist(20, 60, 0, -10, score=0.5)},
        }
        pose, report = measured_pose(template, rtmw)
        self.assertEqual(pose["joints"]["l_shoulder"], [64, 27])
        self.assertEqual(pose["joints"]["neck"], [54, 22])
        self.assertEqual(pose["joints"]["l_wrist"], [70, 50])
        self.assertEqual(report["kept_template"], ["l_wrist"])
        self.assertIn("l", pose["grip"])
        self.assertEqual(template["joints"]["l_shoulder"], [60, 25], "the template is not modified")


@unittest.skipUnless(measure_python().exists(), "needs `puppet-studio setup-measure`")
class TestMeasureEndToEnd(unittest.TestCase):
    def test_measure_hero_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            char = Path(tmp) / "hero"
            char.mkdir()
            for name in ["source_rgba.png", "pose.json"]:
                shutil.copy(HERO / name, char / name)
            report = measure_character(char)
            pose = json.loads((char / "pose.json").read_text())
            self.assertTrue((char / "pose.template.json").exists())
            self.assertTrue((char / "part_labels.png").exists())
            # The hero's fist (painted around x 616, y 470) and its hand-tuned -0.48 lean.
            grip = pose["grip"]["l"]
            self.assertLess(math.hypot(grip["point"][0] - 616, grip["point"][1] - 470), 25)
            self.assertLess(abs(grip["rest_rot"] - -0.48), 0.2)
            self.assertGreater(report["max_drift_px"], 10)


if __name__ == "__main__":
    unittest.main()
