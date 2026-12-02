"""Tests for VDTM rig descriptions: the humanoid rig as data and the quadruped rig."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import orbit_guide, orbit_vdtm, orbit_vdtm_report, orbit_vdtm_rig as rigs  # noqa: E402

_BOX_FACES = np.array([
    [4, 5, 6], [4, 6, 7], [1, 0, 3], [1, 3, 2], [0, 4, 7], [0, 7, 3],
    [5, 1, 2], [5, 2, 6], [3, 7, 6], [3, 6, 2], [0, 1, 5], [0, 5, 4],
], dtype=np.uint32)
_QUADRUPED_BOXES = (
    ((-0.20, 0.52, -0.60), (0.20, 0.92, 0.50)),    # body
    ((-0.10, 0.84, 0.50), (0.10, 1.10, 1.00)),     # neck and head
    ((-0.05, 0.40, -1.00), (0.05, 0.78, -0.60)),   # tail
    ((-0.22, 0.00, 0.26), (-0.10, 0.56, 0.44)),    # foreleg R
    ((0.10, 0.00, 0.26), (0.22, 0.56, 0.44)),      # foreleg L
    ((-0.22, 0.00, -0.60), (-0.10, 0.56, -0.40)),  # hindleg R
    ((0.10, 0.00, -0.60), (0.22, 0.56, -0.40)),    # hindleg L
)


def _boxes_glb(boxes: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...], cuts: int = 4) -> bytes:
    """Boxes as an unindexed triangle soup, each face cut into a grid so limbs have vertices along them."""
    tris = []
    for (x0, y0, z0), (x1, y1, z1) in boxes:
        corners = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ], dtype=np.float64)
        for a, b, c in corners[_BOX_FACES]:
            for i in range(cuts):
                for k in range(cuts - i):
                    def at(u: int, v: int) -> np.ndarray:
                        return a + (b - a) * (u / cuts) + (c - a) * (v / cuts)

                    tris.append([at(i, k), at(i + 1, k), at(i, k + 1)])
                    if k < cuts - i - 1:
                        tris.append([at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)])
    pos = np.asarray(tris, dtype=np.float32).reshape((-1, 3))
    blob = pos.tobytes()
    doc = json.dumps({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(blob)}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }).encode("utf-8")
    doc += b" " * (-len(doc) % 4)
    total = 12 + 8 + len(doc) + 8 + len(blob)
    return (
        b"glTF" + struct.pack("<II", 2, total)
        + struct.pack("<II", len(doc), 0x4E4F534A) + doc
        + struct.pack("<II", len(blob), 0x004E4942) + blob
    )


class TestRigDescriptions(unittest.TestCase):
    def test_humanoid_rig_is_the_existing_tables(self) -> None:
        rig = rigs.get_rig(None)
        self.assertEqual(rig.id, "humanoid")
        self.assertEqual(rig.bones, orbit_vdtm.VDTM_BONES)
        self.assertEqual(rig.parents, orbit_vdtm.VDTM_BONE_PARENTS)
        self.assertEqual(rigs.rig_for_bones(orbit_vdtm.VDTM_BONES).id, "humanoid")
        self.assertEqual(rigs.rig_for_bones(rigs.QUADRUPED_BONES).id, "quadruped")
        with self.assertRaises(ValueError):
            rigs.get_rig("centaur")

    def test_quadruped_layout_fits_the_fourteen_bone_asset(self) -> None:
        rig = rigs.get_rig("quadruped")
        self.assertEqual(len(rig.bones), 14)
        self.assertEqual(rig.bones.index("head"), orbit_vdtm.VDTM_BONES.index("head"))
        self.assertTrue(all(parent < bone for bone, parent in enumerate(rig.parents)))
        self.assertEqual({b for members in rig.regions.values() for b in members}, set(rig.bones))
        for clip in ("idle", "walk", "attack", "recoil"):
            self.assertIn(clip, rig.clips)

    def test_quadruped_poses_keep_legs_joined_and_stance_paws_planted(self) -> None:
        rig = rigs.get_rig("quadruped")
        joints = rig.default_joints()
        index = {b: i for i, b in enumerate(rig.bones)}

        qr, qd = rig.bone_dual_quats(joints, rig.rest_pose(joints))
        np.testing.assert_allclose(qr, np.tile([1.0, 0.0, 0.0, 0.0], (14, 1)), atol=1e-9)
        np.testing.assert_allclose(qd, 0.0, atol=1e-9)

        lifted = 0.0
        for clip in rig.clips:
            for step in range(24):
                u = step / 24.0
                pose = rig.sample_pose(joints, clip, u)
                R, t = pose["R"], pose["t"]
                np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-6)
                for leg, joint, side, _, phase in rigs._QUAD_LEGS:
                    upper, lower = index[f"{leg}_upper_{side}"], index[f"{leg}_lower_{side}"]
                    _, knee, paw = rig._upper_root(leg, joint, side)
                    np.testing.assert_allclose(R[upper] @ joints[knee] + t[upper], R[lower] @ joints[knee] + t[lower], atol=1e-9)
                    paw_now = R[lower] @ joints[paw] + t[lower]
                    if clip == "walk" and (u + phase) % 1.0 < 0.62:
                        self.assertAlmostEqual(paw_now[1], joints[paw][1], places=6)
                    elif clip == "walk":
                        lifted = max(lifted, paw_now[1] - joints[paw][1])
                    elif clip == "idle":
                        np.testing.assert_allclose(paw_now, joints[paw], atol=1e-6)
        self.assertGreater(lifted, 0.04)
        with self.assertRaises(ValueError):
            rig.sample_pose(joints, "turn360", 0.0)

    def test_fitted_radii_follow_the_mesh_within_bounds(self) -> None:
        a, b = np.zeros(3), np.array([0.0, 1.0, 0.0])
        ring = np.array([[np.cos(t), y, np.sin(t)] for t in np.linspace(0, 6.2, 16) for y in np.linspace(0.1, 0.9, 6)])
        self.assertAlmostEqual(rigs.fit_radii(ring * [0.2, 1, 0.2], [(a, b, 0.1)])[0][2], 0.2, places=6)
        self.assertAlmostEqual(rigs.fit_radii(ring * [5.0, 1, 5.0], [(a, b, 0.1)])[0][2], 0.26, places=6)
        self.assertAlmostEqual(rigs.fit_radii(ring * [0.01, 1, 0.01], [(a, b, 0.1)])[0][2], 0.07, places=6)

    def test_winged_guide_is_a_crouched_humanoid_with_wings(self) -> None:
        joints, prims = rigs.winged_biped_guide()
        humanoid = rigs.get_rig("humanoid")
        self.assertEqual(len(humanoid.segments(joints)), 14)
        lo, hi = rigs._prim_bounds(prims)
        self.assertGreater(hi[0] - lo[0], 1.6)
        self.assertLess(joints["l_knee"][1], 0.5 * (joints["l_hip"][1] + 0.6))
        self.assertGreater(joints["l_knee"][2], joints["l_hip"][2] + 0.1)
        self.assertLess(joints["wing_root_l"][2], joints["neck"][2])

    def test_proxy_json_overrides_the_bank_rig(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "proxy.glb"
            self.assertEqual(rigs.rig_id_for_proxy({}, glb), "humanoid")
            self.assertEqual(rigs.rig_id_for_proxy({"rig": "quadruped"}, glb), "quadruped")
            glb.with_name("proxy.json").write_text(json.dumps({"rig": "winged_biped"}))
            self.assertEqual(rigs.rig_id_for_proxy({"rig": "quadruped"}, glb), "winged_biped")


class TestQuadrupedPipeline(unittest.TestCase):
    def test_guide_bank_proxy_report_and_exports_without_gpu(self) -> None:
        rig = rigs.get_rig("quadruped")
        with tempfile.TemporaryDirectory() as tmp:
            char_dir = Path(tmp) / "hound"
            char_dir.mkdir()
            joints = rig.default_joints()
            prims = rigs.quadruped_primitives(joints)
            lo, hi = rigs._prim_bounds(prims)
            cam = orbit_guide.make_ortho_camera(-40.0, 10.0, 0.5 * (lo + hi), 3.0)
            shaded, _, _, _ = orbit_guide.render_frame_analytic(prims, cam, 160)
            Image.fromarray(shaded, "RGB").save(char_dir / "source.png")

            guide = rigs.build_rig_guide(char_dir, "quadruped", subject="a grey hound", size=160, frames=17, encode_video=False)
            self.assertEqual(guide["rig"], "quadruped")
            cam_doc = json.loads((char_dir / "orbit" / "guide" / "cameras.json").read_text())
            self.assertEqual(cam_doc["rig"], "quadruped")
            self.assertGreater(cam_doc["ortho_scale"], 2.0)
            self.assertIn("four legs", (char_dir / "orbit" / "prompt.txt").read_text())

            frames_dir = char_dir / "orbit" / "frames"
            frames_dir.mkdir()
            for f in range(17):
                shutil.copy2(char_dir / "orbit" / "guide" / "shaded" / f"{f:03d}.png", frames_dir / f"frame_{f + 1:05d}_.png")
            bank = rigs.build_cutout_bank(char_dir, step=2)
            self.assertEqual(bank["rig"], "quadruped")

            vdtm_dir = char_dir / "orbit" / "vdtm"
            vdtm_dir.mkdir()
            (vdtm_dir / "proxy.glb").write_bytes(_boxes_glb(_QUADRUPED_BOXES))
            proxy = orbit_vdtm.OrbitVDTMProxy(char_dir / "orbit" / "bank", vdtm_dir / "proxy.glb", tex_res=96, depth_res=96)
            self.assertEqual(proxy.rig.id, "quadruped")
            self.assertEqual(int(proxy.bone_ids.max()), 13)
            self.assertGreater(proxy.align_info["mean_iou"], 0.5)

            # Legs must be carried by leg bones and the head by the head bone, or the body drags them.
            bones = rig.bones
            dominant = np.array(bones)[proxy.bone_ids[:, 0]]
            low = proxy.V_rest[:, 1] < 0.25
            self.assertTrue(np.all(np.char.find(dominant[low], "leg_lower") >= 0))
            self.assertIn("head", set(dominant[proxy.V_rest[:, 2] > 0.6]))

            V_live, R_vert = proxy.skin_pose(rig.sample_pose(proxy.rest_joints, "walk", 0.8))
            self.assertEqual(V_live.shape, proxy.V_rest.shape)
            np.testing.assert_allclose(np.linalg.det(R_vert), 1.0, atol=1e-5)
            im, _ = proxy.render_vdtm_frame(rig.sample_pose(proxy.rest_joints, "attack", 0.45), cam_az_deg=-90.0, size=128)
            self.assertGreater(int((np.asarray(im)[..., 3] > 200).sum()), 200)

            rep = orbit_vdtm_report.vdtm_quality_report(
                char_dir, pitches=(25.0,), clips=("walk",), sweep_step_deg=30.0, clip_substeps=1, res=96, raster_size=96,
            )
            self.assertEqual(rep["rig"], "quadruped")
            self.assertEqual(rep["stretch"][0]["zones"]["below_pelvis"]["share"], 0.0)
            self.assertLess(rep["stretch"][0]["zones"]["all"]["flipped_max"], 0.05)

            exported = orbit_vdtm.export_rvdtm(char_dir, clips=("idle", "walk", "attack", "recoil"), include_face=False)
            self.assertEqual(exported["status"], "ok")
            header, _ = orbit_vdtm._load_rvdtm_binary(Path(exported["rvdtm"]))
            self.assertEqual(tuple(header["bone_names"]), rigs.QUADRUPED_BONES)
            self.assertTrue(all(not c["has_weapon"] for c in header["clips"]))
            self.assertEqual({s["name"] for s in header["sockets"]}, {"head_attach", "bite"})

            engine = orbit_vdtm.export_rvdtm_engine(Path(exported["rvdtm"]), Path(tmp) / "engine", name="hound")
            raw = Path(engine["mesh"]).read_bytes()
            doc = json.loads(raw[20 : 20 + struct.unpack_from("<I", raw, 12)[0]])
            self.assertEqual([n["name"] for n in doc["nodes"][1:15]], list(rigs.QUADRUPED_BONES))
            self.assertEqual({a["name"] for a in doc["animations"]}, {"idle", "walk", "attack", "recoil"})
            self.assertEqual(doc["nodes"][1 + bones.index("chest")]["children"][0], 1 + bones.index("neck"))


if __name__ == "__main__":
    unittest.main()
