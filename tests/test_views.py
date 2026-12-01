"""View templates (docs/views.md): which way a figure faces decides its mannequin and how it moves."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import skeleton  # noqa: E402
from puppet_studio.measure import match_sides  # noqa: E402
from puppet_studio.pipeline import build_character  # noqa: E402
from puppet_studio.spec_builder import FACINGS  # noqa: E402
from puppet_studio.templates import list_templates, load_template, render_mannequin  # noqa: E402

HERO = REPO_ROOT / "examples/poselock-trio/hero_sword"
VIEWS = REPO_ROOT / "docs" / "views.md"


def spec_for(facing: str | None, **extra) -> dict:
    """The hero rig's built spec with character.json `facing` set (None: left out) and `extra` keys."""
    with tempfile.TemporaryDirectory() as tmp:
        char = Path(tmp) / "hero"
        shutil.copytree(HERO, char, ignore=shutil.ignore_patterns("build", "baked", "parts", "label_overlay.png"))
        cfg = json.loads((char / "character.json").read_text())
        cfg.pop("facing", None)
        if facing is not None:
            cfg["facing"] = facing
        cfg.update(extra)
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

    def test_a_skeleton_templates_pose_json_is_its_projection(self):
        for template_id in list_templates():
            template = load_template(template_id)
            if "skeleton" in template:
                self.assertEqual(template["pose"]["joints"], skeleton.pose_json(template["skeleton"])["joints"],
                                 f"{template_id}/pose.json is stale: write it from the skeleton (puppet-studio templates --write-pose {template_id})")

    def test_one_pose_seen_from_higher_up_stands_shorter_and_turned_shows_its_near_side(self):
        side = load_template("battle-side")["skeleton"]
        above = load_template("tactical-side")["skeleton"]
        same_pose = {**above, "paint": side["paint"], "rest": side["rest"]}
        low, high = skeleton.project(side), skeleton.project(same_pose)
        def height(p):
            return (p["r_ankle"][1] + p["l_ankle"][1]) / 2 - p["head"][1]
        self.assertLess(height(high), height(low), "a camera looking down shortens the figure")
        self.assertGreater(low["l_shoulder"][2], low["r_shoulder"][2], "facing left, the left side is the near side")
        front = skeleton.project(load_template("lineup-front")["skeleton"])
        self.assertLess(front["r_shoulder"][0], front["l_shoulder"][0], "facing the viewer, its right is on screen left")

    def test_a_turned_figure_draws_its_far_arm_behind_the_torso(self):
        template = load_template("battle-side")
        image = np.array(render_mannequin(template))
        p = skeleton.project(template["skeleton"])
        # Where the far upper arm leaves the shoulder it is behind the chest, which hides it.
        torso = [int(template["colours"]["torso"][i:i + 2], 16) for i in (1, 3, 5)]
        along = [[round(p["r_shoulder"][i] + (p["r_elbow"][i] - p["r_shoulder"][i]) * t / 20) for i in (0, 1)] for t in range(1, 10)]
        self.assertIn(torso, [image[y, x].tolist() for x, y in along])

    def test_the_rig_turns_arms_painted_any_way_to_the_rest_directions(self):
        directions = skeleton.rest_directions(load_template("battle-side")["skeleton"])
        joints = {"r_shoulder": [300, 300], "r_elbow": [200, 300], "r_wrist": [100, 280],
                  "l_shoulder": [400, 300], "l_elbow": [500, 250], "l_wrist": [600, 260]}
        turns = skeleton.rest_turns(directions, joints)
        for side in ("r", "l"):
            def angle(a, b):
                return math.atan2(-(joints[b][1] - joints[a][1]), joints[b][0] - joints[a][0])
            upper = angle(f"{side}_shoulder", f"{side}_elbow") + turns[f"arm_{side}"]
            lower = angle(f"{side}_elbow", f"{side}_wrist") + turns[f"arm_{side}"] + turns[f"forearm_{side}"]
            for got, want in ((upper, directions[f"arm_{side}"]), (lower, directions[f"forearm_{side}"])):
                self.assertAlmostEqual(math.cos(got), math.cos(want), places=6)
                self.assertAlmostEqual(math.sin(got), math.sin(want), places=6)

    def test_crossed_limbs_are_re_paired_so_each_bone_is_short(self):
        from puppet_studio.measure import untangle

        # The sprint draft that showed it: RTMW gave the front shoulder the back arm's elbow.
        body = {"l_shoulder": [382.5, 241.4, 3.0], "r_shoulder": [280.4, 261.1, 3.1],
                "l_elbow": [260.6, 355.1, 5.0], "r_elbow": [428.7, 356.8, 4.3],
                "l_wrist": [173.2, 248.0, 5.7], "r_wrist": [507.8, 435.9, 5.7],
                "l_hip": [341.3, 498.5, 3.4], "r_hip": [273.8, 510.1, 3.1],
                "l_knee": [422.1, 732.6, 4.6], "r_knee": [168.3, 689.7, 5.3],
                "l_ankle": [572.1, 857.8, 6.5], "r_ankle": [184.7, 889.2, 6.8]}
        fixed, report = untangle({"body": body, "hands": {"l": "hand by l_wrist", "r": "hand by r_wrist"}})
        self.assertEqual(report, ["arms:elbow"])
        self.assertEqual(fixed["body"]["l_elbow"][:2], [428.7, 356.8])
        self.assertEqual(fixed["body"]["l_wrist"][:2], [507.8, 435.9], "the wrist goes with its elbow")
        self.assertEqual(fixed["hands"]["l"], "hand by r_wrist")
        self.assertEqual(fixed["body"]["l_knee"][:2], [422.1, 732.6], "uncrossed legs stay as they are")
        again, none = untangle(fixed)
        self.assertEqual(none, [])

    def test_a_swapped_left_and_right_arm_is_put_back_to_match_the_template(self):
        template = {"joints": load_template("battle-side")["pose"]["joints"]}
        t = template["joints"]
        body = {f"{side}_{name}": [*t[f"{other}_{name}"], 9.0]
                for side, other in (("l", "r"), ("r", "l")) for name in ("shoulder", "elbow", "wrist")}
        body.update({f"{side}_{name}": [*t[f"{side}_{name}"], 9.0] for side in "lr" for name in ("hip", "knee", "ankle")})
        rtmw = {"body": body, "hands": {"l": "far hand", "r": "near hand"}}
        fixed, swapped = match_sides(template, rtmw)
        self.assertEqual(swapped, ["arms"])
        self.assertEqual(fixed["body"]["l_wrist"][:2], t["l_wrist"])
        self.assertEqual(fixed["hands"]["l"], "near hand")
        again, none = match_sides(template, fixed)
        self.assertEqual(none, [])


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

    def test_a_rest_pose_turns_the_arm_pivots(self):
        directions = skeleton.rest_directions(load_template("battle-side")["skeleton"])
        spec = spec_for("left", rest_pose=directions)
        nodes = {n["id"]: n for n in spec["structure"]["nodes"]}
        self.assertNotEqual(nodes["arm_l_pivot"]["transform"]["rotation"][2], 0.0)
        right = {n["id"]: n for n in self.right["structure"]["nodes"]}
        self.assertEqual(right["arm_l_pivot"]["transform"]["rotation"][2], 0.0, "no rest pose, no turn")

    def test_an_unknown_facing_is_refused(self):
        with self.assertRaisesRegex(ValueError, "facing is one of right, left, viewer"):
            spec_for("up")


if __name__ == "__main__":
    unittest.main()


class TestLegParts(unittest.TestCase):
    def test_a_legs_template_cuts_each_leg_into_thigh_and_shin(self):
        from PIL import Image
        from puppet_studio import PART_NAME_TO_ID
        from puppet_studio.segment import segment_from_pose

        rgba = Image.open(HERO / "source_rgba.png")
        pose = json.loads((HERO / "pose.json").read_text())
        plain = segment_from_pose(rgba, pose)
        legs = segment_from_pose(rgba, pose, legs=True)
        self.assertFalse(np.isin(plain, [7, 8, 9, 10]).any(), "without legs they stay body_legs")
        for part in ("thigh_r", "shin_r", "thigh_l", "shin_l"):
            self.assertTrue((legs == PART_NAME_TO_ID[part]).any(), part)
        # Only body pixels became legs: the head and arms are cut as before.
        changed = plain != legs
        self.assertTrue((plain[changed] == PART_NAME_TO_ID["body_legs"]).all())

    def test_the_knee_solve_keeps_both_bone_lengths_and_bends_the_asked_way(self):
        from puppet_studio.spec_builder import _two_bone

        hip, ankle = (0.0, 100.0), (30.0, -150.0)
        for bend in (1.0, -1.0):
            knee = _two_bone(hip, ankle, 140.0, 130.0, bend)
            self.assertAlmostEqual(math.dist(hip, knee), 140.0, places=6)
            self.assertAlmostEqual(math.dist(knee, ankle), 130.0, places=6)
            cross = (ankle[0] - hip[0]) * (knee[1] - hip[1]) - (ankle[1] - hip[1]) * (knee[0] - hip[0])
            self.assertEqual(math.copysign(1.0, cross), bend)
        straight = _two_bone(hip, (0.0, -400.0), 140.0, 130.0, 1.0)
        self.assertAlmostEqual(math.dist(hip, straight), 140.0, places=6)


@unittest.skipUnless(shutil.which("cargo") or (REPO_ROOT / "target/release").exists(), "needs the core build")
class TestLegRig(unittest.TestCase):
    def test_the_feet_stay_planted_while_the_body_lunges(self):
        from PIL import Image
        from puppet_studio.segment import segment_from_pose

        directions = skeleton.rest_directions(load_template("battle-side")["skeleton"])
        with tempfile.TemporaryDirectory() as tmp:
            char = Path(tmp) / "hero"
            shutil.copytree(HERO, char, ignore=shutil.ignore_patterns("build", "baked", "parts", "label_overlay.png"))
            pose = json.loads((char / "pose.json").read_text())
            labels = segment_from_pose(Image.open(char / "source_rgba.png"), pose, legs=True)
            Image.fromarray(labels).save(char / "part_labels.png")
            cfg = json.loads((char / "character.json").read_text())
            cfg.update({"facing": "left", "rest_pose": directions})
            (char / "character.json").write_text(json.dumps(cfg))
            build_character(char, bake=False)
            spec = json.loads((char / "build" / "puppet.spec.json").read_text())

        nodes = {n["id"]: n for n in spec["structure"]["nodes"]}
        w, h = pose["size"]
        world = {k: (v[0] - w / 2, h - v[1]) for k, v in pose["joints"].items()}
        for side in ("r", "l"):
            leg, shin = nodes[f"leg_{side}_pivot"], nodes[f"shin_{side}_pivot"]
            self.assertEqual(leg["parent"], "root")
            hip, knee, ankle = world[f"{side}_hip"], world[f"{side}_knee"], world[f"{side}_ankle"]

            def foot(param_key: int) -> tuple[float, float]:
                def bound(node, variant):
                    v = values_at(spec, "attack", node, variant)
                    return v[param_key] if v else 0.0
                t1 = leg["transform"]["rotation"][2] + bound(f"leg_{side}_pivot", "TransformRZ")
                t2 = shin["transform"]["rotation"][2] + bound(f"shin_{side}_pivot", "TransformRZ")
                hx = hip[0] + bound(f"leg_{side}_pivot", "TransformTX")
                hy = hip[1] + bound(f"leg_{side}_pivot", "TransformTY")
                kx, ky = rotate(knee[0] - hip[0], knee[1] - hip[1], t1)
                ax, ay = rotate(ankle[0] - knee[0], ankle[1] - knee[1], t1 + t2)
                return hx + kx + ax, hy + ky + ay

            rest, lunge = foot(0), foot(1)
            self.assertNotEqual(values_at(spec, "attack", f"leg_{side}_pivot", "TransformTX")[1], 0.0, "the hip moves")
            self.assertAlmostEqual(rest[0], lunge[0], delta=1.0)
            self.assertAlmostEqual(rest[1], lunge[1], delta=1.0)


def values_at(spec: dict, param: str, node: str, variant: str) -> list[float] | None:
    return values(spec, param, node, variant)


def rotate(x: float, y: float, a: float) -> tuple[float, float]:
    return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)


class TestWalkers(unittest.TestCase):
    def setUp(self):
        self.template = load_template("walk-overhead")

    def test_a_turnaround_mannequin_is_one_cell_per_facing(self):
        sheet = render_mannequin(self.template)
        cw, ch = self.template["turnaround"]["cell"]
        self.assertEqual(sheet.size, (cw * len(self.template["turnaround"]["facings"]), ch))

    def test_faces_are_marked_only_where_they_face_the_camera(self):
        def dark(yaw):
            cell = skeleton.render_one(self.template, {k: tuple(int(v[i:i + 2], 16) for i in (1, 3, 5)) for k, v in self.template["colours"].items()},
                                       skeleton.facing(self.template["skeleton"], yaw))
            p = skeleton.project(skeleton.facing(self.template["skeleton"], yaw))
            x, y = round(p["head"][0]), round(p["head"][1])
            box = np.array(cell)[y - 40:y + 30, x - 50:x + 50]
            return int((box.sum(axis=2) < 100).sum())
        self.assertGreater(dark(0), dark(180) + 50, "a face from the front, none from behind")

    def test_one_walk_cycle_loops_and_reads_from_every_facing(self):
        front = skeleton.walk_turns(skeleton.facing(self.template["skeleton"], 0))
        side = skeleton.walk_turns(skeleton.facing(self.template["skeleton"], -90))
        for turns in (front, side):
            for name, values in turns.items():
                self.assertAlmostEqual(values[0], values[-1], places=4, msg=f"{name} ends where it starts")
        # Side-on the legs swing across the picture; from the front they swing toward the camera,
        # which shows as a change of length instead.
        self.assertGreater(max(abs(v) for v in side["thigh_r"]), 0.3)
        self.assertLess(max(abs(v) for v in front["thigh_r"]), 0.05)
        self.assertGreater(max(abs(v - 1.0) for v in front["thigh_r:length"]), 0.05)
        self.assertGreater(max(front["bob"]), 0.0, "the body drops as the legs pass")
