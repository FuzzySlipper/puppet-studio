"""Wardrobe helpers that run without the core binary or a GPU host."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio.wardrobe import _labels_for_outfit, _opacity_steps, _scale_steps  # noqa: E402


class TestWardrobe(unittest.TestCase):
    def test_outfit_pixels_past_the_body_join_the_nearest_part_but_never_the_head(self):
        labels = np.zeros((5, 8), dtype=np.uint8)
        labels[:, 0:2] = 1  # body
        labels[:, 2:4] = 2  # head
        labels[:, 4:6] = 3  # an arm
        mask = np.ones_like(labels, dtype=bool)  # a layer covering everything, past the arm too
        lab = _labels_for_outfit(labels, mask)
        self.assertTrue((lab[:, 0:2] == 1).all())
        self.assertFalse((lab == 2).any(), "outfit pixels over the head go to a neighbouring part")
        self.assertTrue((lab[:, 6:8] == 3).all(), "pixels past the arm ride the arm")

    def test_a_layer_is_opaque_only_at_its_own_choice(self):
        binding = _opacity_steps("outfit", "outfit_robe__body_legs", 3, 3)
        self.assertEqual(binding["key_positions"], [[0.0, 1 / 3, 2 / 3, 1.0]])
        values = [cell["value"] for cell in binding["values"]["Opacity"]["cells"]]
        self.assertEqual(values, [0.0, 0.0, 0.0, 1.0])

    def test_a_cut_away_collapses_unless_its_outfit_is_worn(self):
        sx, sy = _scale_steps("outfit", "cut_robe__forearm_l", 1, 2)
        self.assertEqual({sx["node"], sy["node"]}, {"cut_robe__forearm_l"})
        self.assertEqual([c["value"] for c in sx["values"]["TransformSX"]["cells"]], [0.0, 1.0, 0.0])
        self.assertIn("TransformSY", sy["values"])


if __name__ == "__main__":
    unittest.main()
