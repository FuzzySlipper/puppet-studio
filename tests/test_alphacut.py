"""AlphaAnything cutout: the generated layer's alpha goes on the painting's own pixels."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import alphacut  # noqa: E402


def painting() -> Image.Image:
    """A busy 200x100 ground (noise) with a figure (a flat block) in the middle."""
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 255, (100, 200, 3), dtype=np.uint8)
    rgb[20:80, 80:120] = (200, 40, 40)
    return Image.fromarray(rgb, "RGB")


def generated(scale: int = 1) -> Image.Image:
    """What AlphaAnything returns: a redrawn figure (another colour) and its alpha, at `scale`."""
    rgba = np.zeros((100 * scale, 200 * scale, 4), dtype=np.uint8)
    rgba[20 * scale:80 * scale, 80 * scale:120 * scale] = (90, 90, 250, 255)
    return Image.fromarray(rgba, "RGBA")


class TestAlphaCut(unittest.TestCase):
    def test_the_painting_keeps_its_pixels_under_the_generated_alpha(self):
        out = np.array(alphacut.apply_alpha(painting(), generated()))
        self.assertEqual(tuple(out[50, 100]), (200, 40, 40, 255), "the painting's colour, not the redrawn one")
        self.assertEqual(out[50, 10, 3], 0, "the ground is clear")

    def test_a_layer_made_at_another_size_is_fitted_to_the_painting(self):
        out = np.array(alphacut.apply_alpha(painting(), generated(scale=2)))
        self.assertEqual(out.shape, (100, 200, 4))
        self.assertEqual(out[50, 100, 3], 255)
        self.assertEqual(out[50, 10, 3], 0)

    def test_floor_specks_apart_from_the_figure_are_dropped(self):
        layer = np.array(generated())
        layer[95, 10] = (0, 0, 0, 255)  # a one-pixel speck by the feet
        out = np.array(alphacut.apply_alpha(painting(), Image.fromarray(layer, "RGBA")))
        self.assertEqual(out[95, 10, 3], 0)
        self.assertEqual(out[50, 100, 3], 255)

    def test_a_layer_without_alpha_is_refused(self):
        with self.assertRaisesRegex(ValueError, "without an alpha channel"):
            alphacut.apply_alpha(painting(), generated().convert("RGB"))

    def test_cut_out_keeps_the_layer_and_what_made_it(self):
        char = Path(tempfile.mkdtemp())
        painting().save(char / "source.png")
        graphs = []

        def run(host, graph, out, timeout_s):
            graphs.append(graph)
            generated().save(out)

        with mock.patch.object(alphacut.comfy, "upload", return_value="up.png"), mock.patch.object(alphacut.comfy, "run", run):
            rgba = alphacut.cut_out(char, "m5:8188", "the red figure", model="klein", seed=7)
        self.assertEqual(np.array(rgba)[50, 100, 3], 255)
        self.assertTrue((char / "cutout" / "alphaanything.png").exists())
        record = json.loads((char / "cutout" / "record.json").read_text())
        self.assertEqual((record["model"], record["seed"], record["describe"]), ("klein", 7, "the red figure"))
        self.assertEqual(graphs[0]["noise"]["inputs"]["noise_seed"], 7)
        self.assertTrue(graphs[0]["text"]["inputs"]["text"].endswith("the red figure"))


if __name__ == "__main__":
    unittest.main()
