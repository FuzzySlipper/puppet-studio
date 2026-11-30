"""See-through backfill: covered pixels take the colour of the layer that paints them whole."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import PART_NAME_TO_ID  # noqa: E402
from puppet_studio import seethrough  # noqa: E402
from puppet_studio.segment import crop_parts_from_labels  # noqa: E402

BODY = PART_NAME_TO_ID["body_legs"]
FAR_ARM = PART_NAME_TO_ID["upperarm_r"]
NEAR_UPPER, NEAR_FORE = PART_NAME_TO_ID["upperarm_l"], PART_NAME_TO_ID["forearm_l"]
TORSO_LAYER = (150, 30, 90)
ARM_LAYER = (30, 150, 30)
FAR_LAYER = (40, 40, 160)


def figure() -> tuple[Image.Image, np.ndarray, dict]:
    """A torso with the near arm (upper arm right, forearm left) held across it and the far arm behind it."""
    labels = np.zeros((200, 200), dtype=np.uint8)
    labels[40:190, 60:140] = BODY
    labels[50:120, 40:70] = FAR_ARM
    labels[90:106, 100:150] = NEAR_UPPER
    labels[90:106, 50:100] = NEAR_FORE
    rgba = np.zeros((200, 200, 4), dtype=np.uint8)
    rgba[labels == BODY] = (200, 60, 60, 255)
    rgba[labels == FAR_ARM] = (60, 60, 200, 255)
    rgba[(labels == NEAR_UPPER) | (labels == NEAR_FORE)] = (60, 200, 60, 255)
    joints = {"neck": [100, 0], "r_shoulder": [55, 50], "r_elbow": [55, 120],
              "l_shoulder": [150, 98], "l_elbow": [100, 98], "l_wrist": [50, 98]}
    return Image.fromarray(rgba, "RGBA"), labels, {"joints": joints}


def layer(name: str, rows: slice, cols: slice, colour: tuple[int, int, int], depth: float) -> dict:
    rgba = np.zeros((200, 200, 4), dtype=np.uint8)
    rgba[rows, cols] = (*colour, 255)
    return {"name": name, "depth": depth, "rgba": rgba}


def layers() -> list[dict]:
    """Nearest first: the near arm, the torso whole, and the far arm reaching on behind the torso."""
    return [
        layer("handwear-l", slice(90, 106), slice(48, 152), ARM_LAYER, 0.2),
        layer("topwear", slice(40, 190), slice(60, 140), TORSO_LAYER, 0.5),
        layer("handwear-r", slice(50, 120), slice(40, 125), FAR_LAYER, 0.8),
    ]


class TestSeeThroughBackfill(unittest.TestCase):
    def test_each_layer_belongs_to_the_parts_it_shows_on(self):
        _, labels, _ = figure()
        _, assigned = seethrough.part_fills(layers(), labels)
        self.assertEqual(assigned["topwear"], ["body_legs"])
        self.assertEqual(sorted(assigned["handwear-l"]), ["forearm_l", "upperarm_l"])
        self.assertEqual(assigned["handwear-r"], ["upperarm_r"])

    def test_a_layer_on_two_parts_is_split_between_them(self):
        _, labels, _ = figure()
        fills, _ = seethrough.part_fills(layers(), labels)
        self.assertTrue(fills["forearm_l"]["mask"][91, 49])
        self.assertFalse(fills["upperarm_l"]["mask"][91, 49])
        self.assertTrue(fills["upperarm_l"]["mask"][91, 151])

    def test_covered_pixels_take_the_layers_colour_and_the_rest_pose_is_the_painting(self):
        rgba, labels, pose = figure()
        fills, _ = seethrough.part_fills(layers(), labels)
        out = Path(tempfile.mkdtemp())
        meta = crop_parts_from_labels(rgba, labels, pose, out, seethrough=fills)
        body = np.array(Image.open(out / "body_legs.png"))
        m = meta["body_legs"]
        self.assertEqual(tuple(body[98 - m["y"], 120 - m["x"]]), (*TORSO_LAYER, 255), "the torso layer under the near arm")
        self.assertEqual(tuple(body[60 - m["y"], 100 - m["x"]]), (200, 60, 60, 255), "the painting where the body shows")
        # The far arm runs on behind the torso as far as its layer does, past where a smear would reach.
        arm = np.array(Image.open(out / "upperarm_r.png"))
        a = meta["upperarm_r"]
        self.assertEqual(tuple(arm[60 - a["y"], 115 - a["x"]]), (*FAR_LAYER, 255))
        canvas = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        for name in sorted(meta, key=lambda n: meta[n].get("z", {"body_legs": 0, "upperarm_r": -2}.get(n, 3))):
            if not meta[name].get("empty"):
                canvas.alpha_composite(Image.open(out / meta[name]["file"]).convert("RGBA"), (meta[name]["x"], meta[name]["y"]))
        self.assertTrue((np.array(canvas) == np.array(rgba)).all())

    def test_a_part_with_layers_fills_only_as_far_as_they_go(self):
        rgba, labels, pose = figure()
        fills, _ = seethrough.part_fills(layers(), labels)
        out = Path(tempfile.mkdtemp())
        meta = crop_parts_from_labels(rgba, labels, pose, out, seethrough=fills)
        under = meta["body_legs__under"]
        image = np.array(Image.open(out / under["file"]))
        at = lambda x, y: image[y - under["y"], x - under["x"], 3] if under["x"] <= x < under["x"] + under["w"] else 0
        self.assertEqual(at(65, 80), 255, "the torso layer behind the far arm")
        self.assertEqual(at(50, 80), 0, "no smear out past the torso, where a smear alone would reach")
        smear = crop_parts_from_labels(rgba, labels, pose, Path(tempfile.mkdtemp()))["body_legs__under"]
        self.assertLess(smear["x"], 52)


def hanging_arm(cloth: tuple[slice, slice]) -> tuple[np.ndarray, list[dict], dict]:
    """A torso with the near upper arm hanging down beside it, and a body-only `topwear` layer
    over the torso and the `cloth` rectangle on the arm; the arm's own layer paints the rest."""
    labels = np.zeros((200, 200), dtype=np.uint8)
    labels[40:190, 60:140] = BODY
    labels[50:150, 140:170] = NEAR_UPPER
    topwear = np.zeros((200, 200, 4), dtype=np.uint8)
    topwear[40:190, 60:140] = (*TORSO_LAYER, 255)
    topwear[cloth] = (*TORSO_LAYER, 255)
    arm = np.zeros((200, 200, 4), dtype=np.uint8)
    arm[50:150, 140:170] = (*ARM_LAYER, 255)
    # topwear is nearer, so it is frontmost where it lies on the arm
    layers = [{"name": "topwear", "depth": 0.3, "rgba": topwear}, {"name": "handwear-l", "depth": 0.5, "rgba": arm}]
    joints = {"r_shoulder": [50, 50], "r_elbow": [50, 150], "l_shoulder": [155, 50], "l_elbow": [155, 150]}
    return labels, layers, joints


class TestBodyGarments(unittest.TestCase):
    def test_body_cloth_cut_into_a_limb_goes_back_to_the_body(self):
        labels, layers, joints = hanging_arm((slice(60, 140), slice(140, 148)))  # a tabard edge along the torso
        out, moved = seethrough.body_garments(layers, labels, joints)
        self.assertEqual(moved, {"upperarm_l": {"topwear": 640}})
        self.assertEqual(out[100, 144], BODY)
        self.assertEqual(out[100, 160], NEAR_UPPER)

    def test_cloth_hanging_on_out_along_the_limb_stays_with_it(self):
        # a sleeve's fringe: touches the torso, but runs 30 px out along the arm (0.4 arm lengths is 40)
        labels, layers, joints = hanging_arm((slice(140, 150), slice(140, 185)))
        labels[140:150, 170:185] = NEAR_UPPER
        _, moved = seethrough.body_garments(layers, labels, joints)
        self.assertEqual(moved, {})

    def test_a_limb_the_layer_mostly_covers_keeps_it_as_its_sleeve(self):
        labels, layers, joints = hanging_arm((slice(50, 150), slice(140, 170)))
        out, moved = seethrough.body_garments(layers, labels, joints)
        self.assertEqual(moved, {})
        self.assertTrue((out == labels).all())


class TestLimbCut(unittest.TestCase):
    """The arms are cut along the layers, not along the capsules' straight lines."""

    def setUp(self):
        self.labels = np.zeros((200, 200), dtype=np.uint8)
        self.labels[40:190, 60:140] = BODY
        # The capsules' cut: the near arm's label runs 10 px into the torso (a straight line).
        self.labels[50:150, 130:170] = NEAR_UPPER
        self.joints = {"r_shoulder": [50, 50], "r_elbow": [50, 150], "r_wrist": [50, 190],
                       "l_shoulder": [155, 50], "l_elbow": [155, 150], "l_wrist": [155, 190]}

    def layers(self, arm_cols: slice) -> list[dict]:
        torso = np.zeros((200, 200, 4), dtype=np.uint8)
        torso[40:190, 60:140] = (*TORSO_LAYER, 255)
        arm = np.zeros((200, 200, 4), dtype=np.uint8)
        arm[50:150, arm_cols] = (*ARM_LAYER, 255)
        return [{"name": "handwear-l", "depth": 0.2, "rgba": arm}, {"name": "topwear", "depth": 0.5, "rgba": torso}]

    def test_the_arm_ends_where_its_layer_does(self):
        out = seethrough.limb_cut(self.layers(slice(140, 170)), self.labels, self.joints)
        self.assertEqual(out[100, 134], BODY, "the torso the capsules gave the arm")
        self.assertEqual(out[100, 150], NEAR_UPPER)

    def test_an_arm_the_layers_miss_keeps_the_capsules_cut(self):
        out = seethrough.limb_cut(self.layers(slice(195, 199)), self.labels, self.joints)
        self.assertEqual(out[100, 150], NEAR_UPPER)
        self.assertEqual(out[100, 134], NEAR_UPPER)

    def test_an_outline_the_layer_stops_inside_of_joins_the_arm(self):
        self.labels[50:150, 170:173] = NEAR_UPPER  # a 3 px ink outline beyond the arm's layer
        out = seethrough.limb_cut(self.layers(slice(140, 170)), self.labels, self.joints)
        self.assertEqual(out[100, 171], NEAR_UPPER)


class TestLoadLayers(unittest.TestCase):
    def setUp(self):
        self.char = Path(tempfile.mkdtemp())
        Image.new("RGB", (100, 200), (0, 180, 0)).save(self.char / "source.png")
        folder = self.char / seethrough.FOLDER
        folder.mkdir()
        Image.new("RGBA", (20, 20), (255, 0, 0, 255)).save(folder / "face.png")
        self.record = {"painting_sha256": hashlib.sha256((self.char / "source.png").read_bytes()).hexdigest(),
                       "frame": [400, 400], "layers": [{"name": "face", "file": "face.png", "left": 200, "top": 100, "depth": 0.3}]}
        (folder / "layers.json").write_text(json.dumps(self.record))

    def test_layers_come_back_in_painting_pixels(self):
        # The 100x200 painting was padded to 200x200 (50 px each side) and scaled to the 400 px frame.
        face = seethrough.load_layers(self.char, (100, 200))[0]["rgba"]
        self.assertEqual(face.shape, (200, 100, 4))
        ys, xs = np.nonzero(face[..., 3] > 128)
        self.assertEqual((xs.min(), xs.max(), ys.min(), ys.max()), (50, 59, 50, 59))

    def test_layers_from_another_painting_are_refused(self):
        Image.new("RGB", (100, 200), (0, 0, 180)).save(self.char / "source.png")
        with self.assertRaisesRegex(ValueError, "another source.png"):
            seethrough.load_layers(self.char, (100, 200))

    def test_no_layers_says_how_to_make_them(self):
        (self.char / seethrough.FOLDER / "layers.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "puppet-studio seethrough"):
            seethrough.load_layers(self.char, (100, 200))


if __name__ == "__main__":
    unittest.main()
