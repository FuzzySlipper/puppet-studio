"""Backfill: a part gets smeared colour where others hide it, and the rest pose stays as painted."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import PART_NAME_TO_ID, PART_Z  # noqa: E402
from puppet_studio.segment import UNDERLAY, UNDERLAY_HINGE_REACH, crop_parts_from_labels  # noqa: E402

BODY, FAR_ARM, NEAR_ARM = PART_NAME_TO_ID["body_legs"], PART_NAME_TO_ID["upperarm_r"], PART_NAME_TO_ID["upperarm_l"]


def figure(far_arm_x: tuple[int, int]) -> tuple[Image.Image, np.ndarray, dict]:
    """A 200x200 torso with the near arm held across it and the far arm (behind it) at its side."""
    labels = np.zeros((200, 200), dtype=np.uint8)
    labels[40:190, 60:140] = BODY
    labels[50:120, far_arm_x[0]:far_arm_x[1]] = FAR_ARM
    labels[90:106, 50:150] = NEAR_ARM
    rgba = np.zeros((200, 200, 4), dtype=np.uint8)
    rgba[labels == BODY] = (200, 60, 60, 255)
    rgba[labels == FAR_ARM] = (60, 60, 200, 255)
    rgba[labels == NEAR_ARM] = (60, 200, 60, 255)
    mid = (far_arm_x[0] + far_arm_x[1]) / 2
    joints = {"neck": [100, 0], "r_shoulder": [mid, 50], "r_elbow": [mid, 120], "l_shoulder": [150, 98], "l_elbow": [50, 98]}
    return Image.fromarray(rgba, "RGBA"), labels, {"joints": joints}


def cut(rgba, labels, pose, backfill=True):
    out = Path(tempfile.mkdtemp())
    meta = crop_parts_from_labels(rgba, labels, pose, out, backfill=backfill)
    return out, meta


def rest_pose(parts_dir: Path, meta: dict) -> np.ndarray:
    """Every part (and underlay) at its crop's place, drawn in depth order."""
    canvas = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    for name in sorted(meta, key=lambda n: meta[n]["z"] if "z" in meta[n] else PART_Z[n]):
        if not meta[name].get("empty"):
            canvas.alpha_composite(Image.open(parts_dir / meta[name]["file"]).convert("RGBA"), (meta[name]["x"], meta[name]["y"]))
    return np.array(canvas)


class TestBackfill(unittest.TestCase):
    def test_the_rest_pose_is_exactly_the_painting(self):
        rgba, labels, pose = figure((40, 70))
        with_fill = rest_pose(*cut(rgba, labels, pose))
        self.assertTrue((with_fill == np.array(rgba)).all())

    def test_the_body_continues_under_an_arm_held_across_it(self):
        rgba, labels, pose = figure((40, 70))
        parts, meta = cut(rgba, labels, pose)
        body = np.array(Image.open(parts / "body_legs.png"))
        m = meta["body_legs"]
        under_arm = body[98 - m["y"], 100 - m["x"]]
        self.assertEqual(tuple(under_arm), (200, 60, 60, 255), "body colour, smeared, under the near arm")

    def test_the_body_continues_behind_the_far_arm_in_an_underlay_drawn_behind_it(self):
        rgba, labels, pose = figure((40, 70))
        parts, meta = cut(rgba, labels, pose)
        under = meta[f"body_legs{UNDERLAY}"]
        self.assertLess(under["z"], PART_Z["upperarm_r"])
        image = np.array(Image.open(parts / under["file"]))
        self.assertEqual(tuple(image[80 - under["y"], 65 - under["x"]]), (200, 60, 60, 255), "body behind the arm's overlap")
        self.assertEqual(image[80 - under["y"], max(0, 40 - under["x"]), 3], 0, "but not out past the arm's far side")

    def test_nothing_fills_beside_an_arm_that_hangs_clear_of_the_body(self):
        rgba, labels, pose = figure((10, 25))  # 35 px of air between the far arm and the body
        _, meta = cut(rgba, labels, pose)
        self.assertNotIn(f"body_legs{UNDERLAY}", meta)
        self.assertNotIn(f"upperarm_r{UNDERLAY}", meta)

    def test_a_smeared_underlay_stays_near_its_parts_hinge(self):
        # The near arm's smear over the body hides behind it at rest; down the arm, a swing would
        # carry it out past the body's outline, so it is only kept near the shoulder.
        rgba, labels, pose = figure((40, 70))
        parts, meta = cut(rgba, labels, pose)
        under = meta[f"upperarm_l{UNDERLAY}"]
        alpha = np.array(Image.open(parts / under["file"]))[..., 3]
        ys, xs = np.nonzero(alpha)
        shoulder = pose["joints"]["l_shoulder"]
        arm = (70 + 100) / 2  # the mean upper-arm bone
        far = np.hypot(xs + under["x"] - shoulder[0], ys + under["y"] - shoulder[1]).max()
        self.assertLessEqual(far, UNDERLAY_HINGE_REACH * arm + 1)
        self.assertGreater(len(xs), 0)

    def test_backfill_off_cuts_parts_exactly_on_their_labels(self):
        rgba, labels, pose = figure((40, 70))
        parts, meta = cut(rgba, labels, pose, backfill=False)
        self.assertFalse(any(UNDERLAY in name for name in meta))
        body = np.array(Image.open(parts / "body_legs.png"))
        m = meta["body_legs"]
        self.assertEqual(body[98 - m["y"], 100 - m["x"], 3], 0)


if __name__ == "__main__":
    unittest.main()
