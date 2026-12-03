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


def _indexed_boxes_glb(boxes: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]) -> bytes:
    """Boxes as one indexed mesh, eight shared corners each, the way a reconstruction arrives."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for (x0, y0, z0), (x1, y1, z1) in boxes:
        base = len(verts)
        verts += [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ]
        faces += (_BOX_FACES + base).tolist()
    pos = np.asarray(verts, dtype=np.float32).tobytes()
    idx = np.asarray(faces, dtype=np.uint32).tobytes()
    doc = json.dumps({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(pos) + len(idx)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
            {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3",
             "min": np.min(verts, axis=0).tolist(), "max": np.max(verts, axis=0).tolist()},
            {"bufferView": 1, "componentType": 5125, "count": len(faces) * 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }).encode("utf-8")
    doc += b" " * (-len(doc) % 4)
    blob = pos + idx
    total = 12 + 8 + len(doc) + 8 + len(blob)
    return (
        b"glTF" + struct.pack("<II", 2, total)
        + struct.pack("<II", len(doc), 0x4E4F534A) + doc
        + struct.pack("<II", len(blob), 0x004E4942) + blob
    )


class TestProxyRemesh(unittest.TestCase):
    # A 1 m body with a cape hanging 20 cm behind it; the cape is 8 mm thick, the voxel 21 mm.
    _BODY_AND_CAPE = (
        ((-0.2, 0.0, -0.1), (0.2, 1.0, 0.1)),
        ((-0.5, 0.0, -0.3), (0.5, 1.0, -0.292)),
    )

    @unittest.skipUnless(shutil.which("blender"), "needs Blender")
    def test_thickening_keeps_a_sheet_thinner_than_the_voxel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "proxy_raw.glb"
            raw.write_bytes(_indexed_boxes_glb(self._BODY_AND_CAPE))
            cape_cells = {}
            for thicken in (0.0, 1.0):
                out = Path(tmp) / f"proxy_{thicken:g}.glb"
                info = orbit_vdtm.remesh_proxy_mesh(raw, out, voxel_div=48.0, thicken=thicken)
                self.assertEqual(info, {"voxel_div": 48.0, "thicken": thicken})
                V, F = orbit_vdtm.load_glb_trimesh(out)
                centres = V[F].mean(axis=1)
                centres = centres[centres[:, 2] < -0.2]
                # Share of the cape's 5 cm squares that still hold surface.
                cells = {(int(x), int(y)) for x, y in np.floor(centres[:, :2] / 0.05)}
                cape_cells[thicken] = len(cells) / 400.0
            self.assertLess(cape_cells[0.0], 0.5)
            self.assertGreater(cape_cells[1.0], 0.95)

    def test_remesh_only_reuses_the_raw_mesh_and_drops_the_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            char_dir = Path(tmp) / "caped"
            vdtm_dir = char_dir / "orbit" / "vdtm"
            vdtm_dir.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                orbit_vdtm.generate_proxy_mesh(char_dir, "", remesh_only=True)
            raw = _indexed_boxes_glb(self._BODY_AND_CAPE)
            (vdtm_dir / "proxy_raw.glb").write_bytes(raw)
            (vdtm_dir / "proxy.json").write_text(json.dumps({"rig": "winged_biped", "mesh_seconds": 31.0}))
            (vdtm_dir / "aligned_mesh.npz").write_bytes(b"stale")
            # No triangle target means no remesh, so this runs without Blender.
            rec = orbit_vdtm.generate_proxy_mesh(char_dir, "", remesh_only=True, target_tris=0)
            self.assertEqual((vdtm_dir / "proxy.glb").read_bytes(), raw)
            self.assertFalse((vdtm_dir / "aligned_mesh.npz").exists())
            self.assertEqual(rec["rig"], "winged_biped")
            self.assertEqual(rec["mesh_seconds"], 31.0)
            self.assertEqual(rec["thicken"], 0.0)
            self.assertEqual(json.loads((vdtm_dir / "proxy.json").read_text()), rec)


class TestProxyAlignment(unittest.TestCase):
    def test_a_trailing_cloak_is_not_aligned_back_to_front(self) -> None:
        """A body with a tall cloak trailing behind it, painted 30 cm behind where the mesh's
        bounding box centres it: before any refinement the reversed mesh overlaps the paintings best."""
        boxes = (((-0.25, 0.0, -0.15), (0.25, 1.7, 0.15)), ((-0.45, 0.0, -0.9), (0.45, 0.9, -0.15)))
        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp)
            (bank_dir / "cutouts").mkdir()
            glb = bank_dir / "proxy.glb"
            glb.write_bytes(_boxes_glb(boxes, cuts=3))
            V, F = orbit_vdtm.load_glb_trimesh(glb)
            cams, facing_frames = {}, {}
            for i, name in enumerate(orbit_vdtm.FACING_NAMES):
                frame = i * 9
                cams[frame] = orbit_guide.make_ortho_camera(-45.0 * i, 25.0, np.array([0.0, 0.85, 0.0]), 3.4)
                facing_frames[name] = frame
                mask = orbit_vdtm._rasterize_silhouette_mask(V + np.array([0.0, 0.0, -0.3]), F, cams[frame], 256)
                Image.fromarray(np.dstack([mask * 255] * 4).astype(np.uint8), "RGBA").save(bank_dir / "cutouts" / f"f{frame:02d}.png")
            _, info = orbit_vdtm.align_proxy_to_orbit(V, F, bank_dir, cams, facing_frames, height_m=1.7)
        tried = {entry["yaw"]: entry for entry in info["facings_tried"]}
        self.assertGreater(tried[180.0]["coarse_iou"], tried[0.0]["coarse_iou"])
        self.assertGreater(tried[0.0]["refined_iou"], tried[180.0]["refined_iou"] + 0.2)
        self.assertLess(abs(info["params"][0]), 10.0)
        self.assertGreater(info["mean_iou"], 0.9)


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

    def test_quadruped_layout_has_four_bones_a_leg_within_the_asset_cap(self) -> None:
        rig = rigs.get_rig("quadruped")
        self.assertEqual(len(rig.bones), 23)
        self.assertEqual(rig.parents[rig.bones.index("jaw")], rig.bones.index("head"))
        self.assertLessEqual(len(rig.bones), 32)
        self.assertEqual(rig.bones.index("head"), orbit_vdtm.VDTM_BONES.index("head"))
        self.assertTrue(all(parent < bone for bone, parent in enumerate(rig.parents)))
        self.assertEqual({b for members in rig.regions.values() for b in members}, set(rig.bones))
        for leg in ("foreleg", "hindleg"):
            for side in ("r", "l"):
                chain = [rig.bones.index(f"{leg}_{part}_{side}") for part in ("upper", "lower", "foot", "paw")]
                self.assertEqual([rig.parents[b] for b in chain[1:]], chain[:-1])
        for clip in ("idle", "walk", "attack", "recoil"):
            self.assertIn(clip, rig.clips)
        # A cloth rig appends its bones after the rig's own.
        self.assertEqual(rigs.rig_for_bones(rigs.QUADRUPED_BONES + ("cape_upper",)).id, "quadruped")
        self.assertEqual(rigs.rig_for_bones(orbit_vdtm.VDTM_BONES + ("cape_upper",)).id, "humanoid")

    def test_a_two_segment_bank_gets_the_missing_leg_joints(self) -> None:
        rig = rigs.get_rig("quadruped")
        # The first mannequin: one bend per leg, the hind one named a knee and placed at the hock.
        old = {k: v for k, v in rig.default_joints().items() if not any(part in k for part in ("wrist", "knuckle", "hock", "jaw"))}
        for side, sx in (("r", -1.0), ("l", 1.0)):
            old[f"f_elbow_{side}"] = np.array([0.16 * sx, 0.40, 0.24])
            old[f"h_knee_{side}"] = np.array([0.16 * sx, 0.38, -0.62])
        completed = rig.complete_joints(old)
        self.assertEqual(set(completed), set(rig.default_joints()))
        for side in ("r", "l"):
            np.testing.assert_array_equal(completed[f"h_hock_{side}"], old[f"h_knee_{side}"])
            hip, knee, hock, knuckle, paw = (completed[n] for n in rig._leg_joints("h", side))
            # The stifle is ahead of the hip and between it and the hock in height.
            self.assertGreater(knee[2], hip[2])
            self.assertTrue(hock[1] < knee[1] < hip[1])
            self.assertTrue(paw[1] < knuckle[1] < hock[1])
            _, elbow, wrist, knuckle, paw = (completed[n] for n in rig._leg_joints("f", side))
            self.assertTrue(paw[1] < knuckle[1] < wrist[1] < elbow[1])
        again = rig.complete_joints(completed)
        for name in completed:
            np.testing.assert_array_equal(again[name], completed[name])
        self.assertEqual(rig.rest_pivots(old).shape, (23, 3))
        # Its poses still keep the legs joined and the paws where they stand.
        index = {b: i for i, b in enumerate(rig.bones)}
        pose = rig.sample_pose(old, "attack", 0.45)
        for leg, joint, side, _, _ in rigs._QUAD_LEGS:
            paw_bone, paw_joint = index[f"{leg}_paw_{side}"], completed[rig._leg_joints(joint, side)[4]]
            np.testing.assert_allclose(pose["R"][paw_bone] @ paw_joint + pose["t"][paw_bone], paw_joint, atol=1e-6)

    def test_quadruped_poses_keep_legs_joined_and_paws_planted_flat(self) -> None:
        rig = rigs.get_rig("quadruped")
        joints = rig.default_joints()
        index = {b: i for i, b in enumerate(rig.bones)}

        qr, qd = rig.bone_dual_quats(joints, rig.rest_pose(joints))
        np.testing.assert_allclose(qr, np.tile([1.0, 0.0, 0.0, 0.0], (23, 1)), atol=1e-9)
        np.testing.assert_allclose(qd, 0.0, atol=1e-9)

        lifted = toes_dropped = 0.0
        for clip in rig.clips:
            for step in range(24):
                u = step / 24.0
                pose = rig.sample_pose(joints, clip, u)
                R, t = pose["R"], pose["t"]
                np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-6)
                for leg, joint, side, _, phase in rigs._QUAD_LEGS:
                    chain = [index[f"{leg}_{part}_{side}"] for part in ("upper", "lower", "foot", "paw")]
                    names = rig._leg_joints(joint, side)
                    for k in range(3):
                        hinge = joints[names[k + 1]]
                        np.testing.assert_allclose(
                            R[chain[k]] @ hinge + t[chain[k]], R[chain[k + 1]] @ hinge + t[chain[k + 1]], atol=1e-9,
                        )
                    for k, bone in enumerate(chain):
                        self.assertGreater((R[bone] @ joints[names[k]] + t[bone])[1], 0.0)
                    paw = chain[3]
                    paw_now = R[paw] @ joints[names[4]] + t[paw]
                    if clip == "walk" and (u + phase) % 1.0 < 0.62:
                        # Bearing weight: on the ground and flat.
                        self.assertAlmostEqual(paw_now[1], joints[names[4]][1], places=6)
                        np.testing.assert_allclose(R[paw], np.eye(3), atol=1e-9)
                    elif clip == "walk":
                        lifted = max(lifted, paw_now[1] - joints[names[4]][1])
                        toes_dropped = max(toes_dropped, float(np.degrees(np.arccos(np.clip(R[paw][1, 1], -1.0, 1.0)))))
                    else:
                        # Every other clip keeps all four paws where they stand.
                        np.testing.assert_allclose(paw_now, joints[names[4]], atol=1e-6, err_msg=f"{clip} {u} {leg}_{side}")
                        np.testing.assert_allclose(R[paw], np.eye(3), atol=1e-9)
        self.assertGreater(lifted, 0.04)
        self.assertGreater(toes_dropped, 20.0)
        with self.assertRaises(ValueError):
            rig.sample_pose(joints, "turn360", 0.0)

    def test_the_jaw_is_cut_from_the_head_along_the_lips_and_opens_for_the_bite(self) -> None:
        rig = rigs.get_rig("quadruped")
        joints = rig.default_joints()
        along, below, length = rig._muzzle_frame(joints)
        head = joints["head"]

        def at(s: float, b: float, x: float = 0.0) -> np.ndarray:
            return head + length * (s * along + b * below) + np.array([x, 0.0, 0.0])

        probes = np.stack([
            at(0.8, 0.05),             # upper muzzle
            at(0.8, 0.25),             # lower jaw
            at(0.8, 0.165),            # between the lips
            at(0.2, 0.25),             # throat behind the mouth's corner
            at(0.8, 0.25, x=0.3),      # level with the jaw but far off to the side
            joints["f_paw_l"], joints["hips"],
        ])
        mask = rig.jaw_mask(probes, joints)
        np.testing.assert_allclose(mask[[0, 3, 4, 5, 6]], 0.0, atol=1e-9)
        self.assertAlmostEqual(float(mask[1]), 1.0, places=6)
        self.assertTrue(0.2 < mask[2] < 0.8)

        index = {b: i for i, b in enumerate(rig.bones)}
        tip, hinge = joints["jaw_tip"], joints["jaw_hinge"]

        def gape(clip: str, u: float) -> float:
            """Degrees the chin has dropped about the hinge, seen from the head."""
            pose = rig.sample_pose(joints, clip, u)
            R_head, R_jaw = pose["R"][index["head"]], pose["R"][index["jaw"]]
            np.testing.assert_allclose(
                R_head @ hinge + pose["t"][index["head"]], R_jaw @ hinge + pose["t"][index["jaw"]], atol=1e-9,
            )
            rel = R_head.T @ R_jaw
            return float(np.degrees(np.arctan2(rel[2, 1], rel[1, 1])))

        self.assertAlmostEqual(gape("walk", 0.3), 0.0, places=6)
        self.assertGreater(gape("attack", 0.38), 20.0)        # wide as the head goes out
        self.assertLess(gape("attack", 0.50), 0.0)            # shut, tighter than painted, as it lands
        self.assertAlmostEqual(gape("attack", 0.95), 0.0, places=6)
        self.assertGreater(gape("death", 0.99), 5.0)
        # Opening drops the chin.
        pose = rig.sample_pose(joints, "attack", 0.38)
        head_pose = pose["R"][index["head"]] @ tip + pose["t"][index["head"]]
        jaw_pose = pose["R"][index["jaw"]] @ tip + pose["t"][index["jaw"]]
        self.assertLess(jaw_pose[1], head_pose[1] - 0.04)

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

            # A character folder moved from where its bank was cut still finds its own guide.
            manifest_path = char_dir / "orbit" / "bank" / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["guide_dir"] = str(Path(tmp) / "where-it-used-to-be" / "orbit" / "guide")
            manifest_path.write_text(json.dumps(manifest))

            vdtm_dir = char_dir / "orbit" / "vdtm"
            vdtm_dir.mkdir()
            (vdtm_dir / "proxy.glb").write_bytes(_boxes_glb(_QUADRUPED_BOXES))
            proxy = orbit_vdtm.OrbitVDTMProxy(char_dir / "orbit" / "bank", vdtm_dir / "proxy.glb", tex_res=96, depth_res=96)
            self.assertEqual(proxy.rig.id, "quadruped")
            self.assertEqual(int(proxy.bone_ids.max()), 22)
            self.assertGreater(proxy.align_info["mean_iou"], 0.5)

            # Legs must be carried by leg bones and the head by the head bone, or the body drags them.
            bones = rig.bones
            dominant = np.array(bones)[proxy.bone_ids[:, 0]]
            low = proxy.V_rest[:, 1] < 0.25
            self.assertTrue(np.all(np.char.find(dominant[low], "leg_") >= 0))
            self.assertFalse(np.any(np.char.find(dominant[low], "leg_upper") >= 0))
            self.assertTrue(np.all(np.char.find(dominant[proxy.V_rest[:, 1] < 0.04], "_paw_") >= 0))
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
            self.assertEqual([n["name"] for n in doc["nodes"][1:24]], list(rigs.QUADRUPED_BONES))
            self.assertEqual({a["name"] for a in doc["animations"]}, {"idle", "walk", "attack", "recoil"})
            self.assertEqual(doc["nodes"][1 + bones.index("chest")]["children"][0], 1 + bones.index("neck"))

            # Second pass: the guide is redrawn from the proxy, the orbit runs again on it (here a
            # stand-in that hands the guide's own frames back as the video) and the bank is cut again.
            first_bank = sorted(p.name for p in (char_dir / "orbit" / "bank" / "cutouts").iterdir())
            first_cutout = (char_dir / "orbit" / "bank" / "cutouts" / first_bank[0]).read_bytes()
            calls = []

            def stand_in_orbit(cdir: Path, host: str | None, **kwargs: object) -> dict[str, object]:
                calls.append((host, kwargs))
                shutil.rmtree(cdir / "orbit" / "frames")
                (cdir / "orbit" / "frames").mkdir()
                for f in range(17):
                    shutil.copy2(cdir / "orbit" / "guide" / "shaded" / f"{f:03d}.png", cdir / "orbit" / "frames" / f"frame_{f + 1:05d}_.png")
                return {"seconds": 0.0}

            (char_dir / "orbit" / "run.json").write_text(json.dumps({"seed": 3, "depth_strength": 0.4, "prompt": "a grey hound, as first asked"}))
            rec = rigs.refine_orbit_on_proxy(char_dir, None, seed=7, run_orbit=stand_in_orbit)
            # The second orbit asks for what the first did, with the same settings; only the seed was overridden.
            self.assertEqual(calls, [(None, {"seed": 7, "depth_strength": 0.4, "prompt_text": "a grey hound, as first asked"})])
            self.assertEqual(json.loads((char_dir / "orbit" / "guide" / "cameras.json").read_text())["guide_shape"], "proxy")
            self.assertEqual(json.loads((char_dir / "orbit" / "refine.json").read_text()), rec)
            # Paintings made on the proxy's own shape fit it far better than ones made on the mannequin.
            self.assertGreater(rec["fit_after"], 0.9)
            self.assertGreater(rec["fit_after"], rec["fit_before"] + 0.1)
            pass1 = char_dir / "orbit" / "pass1"
            self.assertEqual((pass1 / "bank" / "cutouts" / first_bank[0]).read_bytes(), first_cutout)
            self.assertNotEqual((char_dir / "orbit" / "bank" / "cutouts" / first_bank[0]).read_bytes(), first_cutout)
            # A second refine keeps the original first pass, not the refined one.
            rigs.refine_orbit_on_proxy(char_dir, None, run_orbit=stand_in_orbit)
            self.assertEqual((pass1 / "bank" / "cutouts" / first_bank[0]).read_bytes(), first_cutout)

            rigs.restore_first_pass(char_dir)
            self.assertEqual((char_dir / "orbit" / "bank" / "cutouts" / first_bank[0]).read_bytes(), first_cutout)
            self.assertFalse(pass1.exists())
            self.assertFalse((char_dir / "orbit" / "refine.json").exists())
            with self.assertRaises(FileNotFoundError):
                rigs.restore_first_pass(char_dir)

    def test_fit_humanoid_joints_snaps_neck_and_preserves_robed_legs(self) -> None:
        # Synthetic upright humanoid mesh whose real neck sits 8cm higher than a rough guide mannequin.
        pts = []
        rng = np.random.default_rng(7)
        # Head ellipsoid centered at y=1.67
        u = rng.normal(size=(400, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        pts.append(u * np.array([0.085, 0.095, 0.09]) + np.array([0.0, 1.67, 0.0]))
        # Narrow neck cylinder y=1.52..1.58
        th = rng.uniform(0, 2 * np.pi, 200); yy = rng.uniform(1.52, 1.58, 200)
        pts.append(np.column_stack([0.055 * np.cos(th), yy, 0.055 * np.sin(th)]))
        # Wide shoulders + torso y=0.88..1.50
        th = rng.uniform(0, 2 * np.pi, 1000); yy = rng.uniform(0.88, 1.50, 1000)
        rx = np.where(yy > 1.38, 0.21, 0.14)
        pts.append(np.column_stack([rx * np.cos(th), yy, 0.09 * np.sin(th)]))
        # Floor-length skirt cone y=0.0..0.88 (no leg gap -> leg joints must stay at guide!)
        th = rng.uniform(0, 2 * np.pi, 800); yy = rng.uniform(0.0, 0.88, 800)
        pts.append(np.column_stack([0.18 * np.cos(th), yy, 0.14 * np.sin(th)]))
        V = np.vstack(pts)

        guide = {
            "head": np.array([0.0, 1.59, 0.0]),
            "neck": np.array([0.0, 1.43, 0.0]),
            "r_shoulder": np.array([-0.19, 1.36, 0.0]),
            "r_elbow": np.array([-0.28, 1.10, 0.0]),
            "r_wrist": np.array([-0.36, 0.85, 0.0]),
            "l_shoulder": np.array([0.19, 1.36, 0.0]),
            "l_elbow": np.array([0.28, 1.10, 0.0]),
            "l_wrist": np.array([0.36, 0.85, 0.0]),
            "r_hip": np.array([-0.10, 0.88, 0.0]),
            "r_knee": np.array([-0.11, 0.46, 0.0]),
            "r_ankle": np.array([-0.12, 0.06, 0.0]),
            "r_toe": np.array([-0.13, 0.0, 0.10]),
            "l_hip": np.array([0.10, 0.88, 0.0]),
            "l_knee": np.array([0.11, 0.46, 0.0]),
            "l_ankle": np.array([0.12, 0.06, 0.0]),
            "l_toe": np.array([0.13, 0.0, 0.10]),
        }
        fitted = rigs.fit_humanoid_joints_to_mesh(V, guide)
        self.assertGreater(fitted["neck"][1], 1.48)
        self.assertGreater(fitted["head"][1], 1.62)
        # No leg gap in skirt -> hip/knee/ankle stay untouched
        np.testing.assert_allclose(fitted["l_hip"], guide["l_hip"])
        np.testing.assert_allclose(fitted["l_ankle"], guide["l_ankle"])


if __name__ == "__main__":
    unittest.main()
