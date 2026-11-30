"""Wardrobe helpers that run without the core binary or a GPU host."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import wardrobe  # noqa: E402
from puppet_studio.pipeline import add_review_flag, list_workspace_characters  # noqa: E402
from puppet_studio.wardrobe import _labels_for_outfit, _opacity_steps, _scale_steps, cut_outfit_layer, looks, resolve_wear  # noqa: E402
from PIL import Image  # noqa: E402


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

    def test_choices_are_named_in_record_order_after_none_and_the_base_head(self):
        cfg = {"outfits": {"leather": {}, "plate": {}}, "heads": {"elder": {}}}
        self.assertEqual(resolve_wear(cfg, {"outfit": "plate", "head": "elder"}), {"outfit": 2, "head": 1})
        self.assertEqual(resolve_wear(cfg, {"outfit": "none", "head": "base"}), {"outfit": 0, "head": 0})
        with self.assertRaisesRegex(ValueError, "leather, plate"):
            resolve_wear(cfg, {"outfit": "chain"})

    def test_an_outfit_layer_drops_bare_skin_and_the_head(self):
        labels = np.zeros((40, 40), dtype=np.uint8)
        labels[5:15, 15:25] = 2   # head
        labels[15:38, 10:30] = 1  # body
        dressed = np.zeros((40, 40, 3), dtype=np.uint8)
        dressed[:] = (0, 255, 0)  # the flat green background
        dressed[5:38, 10:30] = (120, 80, 40)
        skin = dressed.copy()
        skin[30:38, 10:30] = (255, 0, 255)  # bare legs
        layer = np.array(cut_outfit_layer(labels, Image.fromarray(dressed), Image.fromarray(skin)))[..., 3] > 0
        self.assertTrue(layer[20, 20], "the tunic stays")
        self.assertFalse(layer[10, 20], "the head goes")
        self.assertFalse(layer[35, 20], "bare skin goes")


class TestWardrobeLooks(unittest.TestCase):
    """The Triage Wall shows a wardrobe one look at a time, from previews baked per look."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name)
        base = self.ws / "body_m"
        base.mkdir()
        (base / "character.json").write_text(json.dumps({"name": "body_m", "fps": 12}))
        self.dir = self.ws / "adventurer_m"
        self.dir.mkdir()
        cfg = {"spec": "puppet-wardrobe/1", "base": "../body_m", "body": "man",
               "outfits": {"leather": {}, "plate": {}}, "heads": {"elder": {}}}
        (self.dir / "wardrobe.json").write_text(json.dumps(cfg))

    def tearDown(self):
        self.tmp.cleanup()

    def fake_bake(self, wardrobe_dir, wear, animation, save_frames=True, out_dir=None, scale=None):
        frames = out_dir / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        Image.new("RGBA", (4, 4)).save(frames / "f_0000.png")
        self.baked.append(dict(wear))
        return {"frames": 1, "folds": 1 if wear["outfit"] == "plate" else 0, "outside": []}

    def test_every_outfit_is_worn_with_every_head(self):
        cfg = json.loads((self.dir / "wardrobe.json").read_text())
        self.assertEqual(len(looks(cfg)), 3 * 2)
        self.assertIn({"outfit": "none", "head": "base"}, looks(cfg))

    def test_missing_only_bakes_just_the_looks_without_a_preview(self):
        self.baked = []
        with mock.patch.object(wardrobe, "bake_wardrobe", self.fake_bake):
            wardrobe.bake_look(self.dir, {"outfit": "plate", "head": "elder"})
            report = wardrobe.bake_looks(self.dir, missing_only=True)
            self.assertEqual(report["kept"], 1)
            self.assertNotIn({"outfit": "plate", "head": "elder"}, self.baked[1:])
            self.assertEqual(len(self.baked), 6)
            wardrobe.bake_looks(self.dir)
            self.assertEqual(len(self.baked), 12, "without missing-only every look bakes again")
        record = json.loads((self.dir / "baked/looks/plate/elder/bake.json").read_text())
        self.assertEqual(record["folds"], 1)

    def test_the_wall_lists_a_wardrobe_with_its_looks_and_a_flag_names_its_look(self):
        self.baked = []
        with mock.patch.object(wardrobe, "bake_wardrobe", self.fake_bake):
            wardrobe.bake_look(self.dir, {"outfit": "leather", "head": "base"})
        entries = {c["id"]: c for c in list_workspace_characters(self.ws)}
        self.assertEqual(entries["body_m"]["kind"], "character")
        entry = entries["adventurer_m"]
        self.assertEqual((entry["kind"], entry["base"]), ("wardrobe", "body_m"))
        baked = [(l["outfit"], l["head"]) for l in entry["looks"] if l["frame_count"]]
        self.assertEqual(baked, [("leather", "base")])

        flag = add_review_flag(self.dir, {"look": {"outfit": "leather", "head": "base"}, "frame": 0, "bbox_px": [0, 0, 2, 2]})
        self.assertEqual(flag["look"], {"outfit": "leather", "head": "base"})
        self.assertIsNotNone(flag["crop"], "the crop comes from that look's frames")


if __name__ == "__main__":
    unittest.main()
