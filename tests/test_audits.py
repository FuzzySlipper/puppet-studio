"""Rig audits: each check fires on a rig built to trip it and stays quiet on one that shouldn't."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import PART_NAME_TO_ID
from puppet_studio.audits import run_audits
from puppet_studio.pipeline import build_character

HERO = REPO_ROOT / "examples/poselock-trio/hero_sword"

JOINTS = {
    "nose": [100, 30], "neck": [100, 50], "r_shoulder": [80, 60], "l_shoulder": [120, 60],
    "r_elbow": [60, 100], "l_elbow": [140, 100], "r_wrist": [52, 140], "l_wrist": [148, 140],
    "r_hip": [90, 120], "l_hip": [110, 120], "r_knee": [90, 160], "l_knee": [110, 160],
    "r_ankle": [90, 195], "l_ankle": [110, 195],
}


def capsule(labels: np.ndarray, a: list[float], b: list[float], radius: float, value: int) -> None:
    yy, xx = np.mgrid[0:labels.shape[0], 0:labels.shape[1]]
    a_, b_ = np.array(a, float), np.array(b, float)
    d = b_ - a_
    t = np.clip(((xx - a_[0]) * d[0] + (yy - a_[1]) * d[1]) / max(d @ d, 1e-6), 0, 1)
    dist = np.hypot(xx - (a_[0] + t * d[0]), yy - (a_[1] + t * d[1]))
    labels[dist <= radius] = value


def rig(tmp: Path, extra=None, weapon: dict | None = None) -> Path:
    """A 200x200 stick figure: body block, arms held clear of it."""
    labels = np.zeros((200, 200), np.uint8)
    labels[45:198, 88:113] = PART_NAME_TO_ID["body_legs"]
    capsule(labels, [100, 30], [100, 30], 12, PART_NAME_TO_ID["head"])
    for side in ("r", "l"):
        capsule(labels, JOINTS[f"{side}_shoulder"], JOINTS[f"{side}_elbow"], 7, PART_NAME_TO_ID[f"upperarm_{side}"])
        capsule(labels, JOINTS[f"{side}_elbow"], JOINTS[f"{side}_wrist"], 7, PART_NAME_TO_ID[f"forearm_{side}"])
    if extra:
        extra(labels)
    char = tmp / "char"
    char.mkdir()
    Image.fromarray(labels, "L").save(char / "part_labels.png")
    rgba = np.zeros((200, 200, 4), np.uint8)
    rgba[labels > 0] = [120, 90, 70, 255]
    Image.fromarray(rgba, "RGBA").save(char / "source_rgba.png")
    (char / "pose.json").write_text(json.dumps({"size": [200, 200], "joints": JOINTS}))
    config = {"name": "test", "weapon": None}
    if weapon:
        art = np.zeros((60, 10, 4), np.uint8)
        art[:, 3:7] = [200, 200, 200, 255]
        (char / "assets").mkdir()
        Image.fromarray(art, "RGBA").save(char / "assets" / "w.png")
        config["weapon"] = {"file": "assets/w.png", **weapon}
    (char / "character.json").write_text(json.dumps(config))
    return char


def codes(result: dict) -> list[str]:
    return sorted({w.split(":")[0] for w in result["warnings"]})


class TestRigAudits(unittest.TestCase):
    def test_a_clean_rig_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(codes(run_audits(rig(Path(tmp)))), [])

    def test_a_limb_lying_along_the_body_is_a_tear_risk(self):
        def sleeve(labels):  # a fringe of forearm pixels running down the body's side
            labels[60:190, 113:117] = PART_NAME_TO_ID["forearm_l"]
        with tempfile.TemporaryDirectory() as tmp:
            result = run_audits(rig(Path(tmp), sleeve))
            self.assertIn("PS08_LIMB_CONTACT", codes(result))
            self.assertIn("forearm_l", " ".join(result["warnings"]))

    def test_a_limb_over_body_see_through_paints_is_no_tear_risk(self):
        def sleeve(labels):
            labels[60:190, 113:117] = PART_NAME_TO_ID["forearm_l"]
        with tempfile.TemporaryDirectory() as tmp:
            char = rig(Path(tmp), sleeve)
            labels = np.array(Image.open(char / "part_labels.png").convert("L"))
            painted = np.ones(labels.shape, dtype=bool)  # See-through paints the body whole
            self.assertNotIn("PS08_LIMB_CONTACT", codes(run_audits(char, labels, painted)))

    def test_limb_pixels_far_from_the_bone_bleed(self):
        def wing(labels):  # a wing labelled as upper arm
            labels[5:60, 20:70] = PART_NAME_TO_ID["upperarm_r"]
        with tempfile.TemporaryDirectory() as tmp:
            result = run_audits(rig(Path(tmp), wing))
            self.assertIn("PS09_LIMB_BLEED", codes(result))
            self.assertGreater(result["checks"]["bleed"]["upperarm_r"]["share"], 0.3)

    def test_a_grip_off_the_painted_fist_and_a_hollow_handle_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            char = rig(Path(tmp), weapon={"grip_x": 0.0, "grip_y": 0.5})
            pose = json.loads((char / "pose.json").read_text())
            pose["joints"]["l_fist"] = [190, 190]
            (char / "pose.json").write_text(json.dumps(pose))
            result = run_audits(char)
            self.assertIn("PS10_GRIP", codes(result))
            message = " ".join(result["warnings"])
            self.assertIn("painted", message)
            self.assertIn("grip_x/grip_y", message)

    def test_a_grip_on_the_fist_with_a_solid_handle_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fist(labels):
                capsule(labels, [150, 145], [150, 145], 13, PART_NAME_TO_ID["forearm_l"])
            char = rig(Path(tmp), fist, weapon={"grip_x": 0.5, "grip_y": 0.8})
            pose = json.loads((char / "pose.json").read_text())
            pose["grip"] = {"l": {"point": [150, 145], "rest_rot": -0.5}}
            (char / "pose.json").write_text(json.dumps(pose))
            self.assertEqual(codes(run_audits(char)), [])


class TestAuditInBuild(unittest.TestCase):
    def test_hero_build_reports_checks_and_writes_the_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            char = Path(tmp) / "hero"
            shutil.copytree(HERO, char, ignore=shutil.ignore_patterns("build", "baked", "parts", "label_overlay.png"))
            audit = build_character(char, bake=True, save_frames=True)
            self.assertIn("checks", audit)
            self.assertEqual(sorted(audit["checks"]["contact"]), ["forearm_l", "forearm_r", "upperarm_l", "upperarm_r"])
            self.assertTrue((char / "build/audit/sheet.png").exists())
            warnings = audit["assertions"]["warnings"]
            # The trio hero is cut from its template and its sword pivots at a guess.
            self.assertTrue(any(w.startswith("PS07_GRIP_UNMEASURED") for w in warnings))
            self.assertFalse(any(w.startswith(("PS08", "PS09", "PS10")) for w in warnings))
            written = json.loads((char / "audit.json").read_text())
            self.assertNotIn("timings_s", written)


if __name__ == "__main__":
    unittest.main()
