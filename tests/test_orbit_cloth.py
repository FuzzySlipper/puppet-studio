"""Unit and round-trip tests for VDTM Tier 1-2 per-asset cloth masks & variable-bone cloth rigging (#11337)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import orbit, orbit_cloth, orbit_guide, orbit_mocap, orbit_vdtm, orbit_vdtm_report  # noqa: E402
from puppet_studio.templates import load_template  # noqa: E402


def _make_robed_caped_mesh() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Build a simple triangulated cylinder-robe + trailing-cape sheet + upper torso/head mesh."""
    rest_j = {
        "pelvis": np.array([0.0, 0.80, 0.0]),
        "neck": np.array([0.0, 1.42, 0.0]),
        "head": np.array([0.0, 1.58, 0.0]),
        "r_shoulder": np.array([-0.19, 1.33, 0.0]),
        "r_elbow": np.array([-0.26, 1.06, 0.0]),
        "r_wrist": np.array([-0.30, 0.80, 0.03]),
        "l_shoulder": np.array([0.19, 1.33, 0.0]),
        "l_elbow": np.array([0.26, 1.06, 0.0]),
        "l_wrist": np.array([0.30, 0.80, 0.03]),
        "r_hip": np.array([-0.10, 0.78, 0.0]),
        "r_knee": np.array([-0.14, 0.40, 0.02]),
        "r_ankle": np.array([-0.16, 0.04, 0.0]),
        "r_toe": np.array([-0.18, 0.01, 0.12]),
        "l_hip": np.array([0.10, 0.78, 0.0]),
        "l_knee": np.array([0.14, 0.40, 0.02]),
        "l_ankle": np.array([0.16, 0.04, 0.0]),
        "l_toe": np.array([0.18, 0.01, 0.12]),
    }
    verts = []
    faces = []
    # 1. Closed cylinder torso + robe (y from 0.05 to 1.65, radius 0.16, 12 angular x 16 vertical rings)
    na, ny = 12, 16
    ys = np.linspace(0.05, 1.65, ny)
    angs = np.linspace(0.0, 2.0 * np.pi, na, endpoint=False)
    for y in ys:
        r = 0.22 if y < 0.80 else (0.14 if y < 1.42 else 0.10)
        for a in angs:
            verts.append([r * np.sin(a), y, r * np.cos(a)])
    for j in range(ny - 1):
        for i in range(na):
            i2 = (i + 1) % na
            a = j * na + i
            b = j * na + i2
            c = (j + 1) * na + i2
            d = (j + 1) * na + i
            faces.append([a, b, c])
            faces.append([a, c, d])
    # 2. Trailing cape sheet behind torso (z from -0.15 at shoulder to -0.32 at hem)
    base_cape = len(verts)
    nx_c, ny_c = 7, 10
    for j in range(ny_c):
        t = j / float(ny_c - 1)
        y = 1.32 * (1.0 - t) + 0.08 * t
        z = -0.14 * (1.0 - t) - 0.32 * t
        for i in range(nx_c):
            x = -0.22 + 0.44 * (i / float(nx_c - 1))
            verts.append([x, y, z])
    for j in range(ny_c - 1):
        for i in range(nx_c - 1):
            a = base_cape + j * nx_c + i
            b = a + 1
            c = a + nx_c + 1
            d = a + nx_c
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32), rest_j


class TestOrbitCloth(unittest.TestCase):
    def test_conservative_empty_default_and_config_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            char_dir = Path(td) / "knight"
            char_dir.mkdir()
            self.assertEqual(orbit_cloth.load_cloth_config(char_dir), [])
            (char_dir / "character.json").write_text(json.dumps({"cloth": ["robe_skirt", "cape"]}))
            cfg = orbit_cloth.load_cloth_config(char_dir)
            self.assertEqual([c["type"] for c in cfg], ["robe_skirt", "cape"])
            # cloth.json takes priority over character.json
            vdir = char_dir / "orbit" / "vdtm"
            vdir.mkdir(parents=True)
            (vdir / "cloth.json").write_text(json.dumps({"tabard": {"cone_deg": 22.0}}))
            cfg2 = orbit_cloth.load_cloth_config(char_dir)
            self.assertEqual(len(cfg2), 1)
            self.assertEqual(cfg2[0]["type"], "tabard")
            self.assertEqual(cfg2[0]["cone_deg"], 22.0)
            with self.assertRaises(ValueError):
                orbit_cloth.normalize_cloth_config(["invalid_piece"])

    def test_cloth_rig_masks_hierarchy_and_cone_clamped_motion(self) -> None:
        V, F, rest_j = _make_robed_caped_mesh()
        base_bids, base_bw = orbit_vdtm.compute_laplacian_skin_weights(V, F, rest_j)
        base_pivots = orbit_vdtm._rvdtm_rest_pivots(rest_j)

        # Conservative empty pieces -> untouched 14-bone output
        rig0, bids0, bw0 = orbit_cloth.build_cloth_rig(
            V, F, rest_j, orbit_vdtm.VDTM_BONES, orbit_vdtm.VDTM_BONE_PARENTS, base_pivots, base_bids, base_bw, []
        )
        self.assertFalse(rig0.has_cloth)
        self.assertEqual(len(rig0.bone_names), 14)
        self.assertTrue(np.array_equal(bids0, base_bids))
        self.assertTrue(np.allclose(bw0, base_bw))

        # Robe skirt + cape + long_hair_hood -> 14 + 4 + 3 + 2 = 23 bones
        pieces = orbit_cloth.normalize_cloth_config("robe_skirt,cape,long_hair_hood")
        rig, bids, bw = orbit_cloth.build_cloth_rig(
            V, F, rest_j, orbit_vdtm.VDTM_BONES, orbit_vdtm.VDTM_BONE_PARENTS, base_pivots, base_bids, base_bw, pieces
        )
        self.assertTrue(rig.has_cloth)
        self.assertEqual(len(rig.bone_names), 23)
        self.assertTrue(all(p < bi for bi, p in enumerate(rig.bone_parents)))
        self.assertTrue(np.isfinite(bw).all())
        self.assertTrue(np.allclose(bw.sum(axis=1), 1.0, atol=1e-4))
        self.assertGreater(float((rig.piece_masks["cape"] > 0.5).mean()), 0.10)
        self.assertGreater(float((rig.piece_masks["robe_skirt"] > 0.5).mean()), 0.15)

        # Verify cone-clamped forward skirt (+Z) & backward cape (-Z) during stride
        R_body = np.broadcast_to(np.eye(3), (14, 3, 3)).copy()
        t_body = np.zeros((14, 3), dtype=np.float64)
        # Swing left thigh 35 deg forward (+Z -> -X rotation around hip)
        R_body[11] = orbit_cloth._rot_x(-np.radians(35.0))
        R_all, t_all = orbit_cloth.extend_bone_transforms_with_cloth(R_body, t_body, rig)
        sf_i = rig.bone_names.index("skirt_f")
        cl_i = rig.bone_names.index("cape_lower")
        down = np.array([0.0, -1.0, 0.0])
        # Front skirt swings strictly forward (+Z > 0); cape_lower flares strictly backward (-Z < 0)
        self.assertGreater(float((R_all[sf_i] @ down)[2]), 0.10)
        self.assertLess(float((R_all[cl_i] @ down)[2]), -0.01)

    def test_variable_bone_rvdtm_and_engine_glb_roundtrip(self) -> None:
        tpl = load_template("lineup-front")
        with tempfile.TemporaryDirectory() as td:
            char_dir = Path(td) / "clothed_mage"
            guide_dir = char_dir / "orbit" / "guide"
            frames_dir = char_dir / "orbit" / "frames"
            frames_dir.mkdir(parents=True)

            orbit_guide.build_orbit_guide(
                tpl, guide_dir, size=128, frames=13, pitch_deg=25.0,
                lighting="even", hands="fists", encode_video=False,
            )
            for f in range(13):
                shutil.copy2(guide_dir / "shaded" / f"{f:03d}.png", frames_dir / f"frame_{f + 1:05d}_.png")
            orbit.build_bank(char_dir, guide_dir=guide_dir, step=2)

            vdir = char_dir / "orbit" / "vdtm"
            vdir.mkdir(parents=True)
            proxy_glb = vdir / "proxy.glb"
            V, F, _ = _make_robed_caped_mesh()
            # Minimal valid GLB containing V and F
            pos_b = V.astype("<f4").tobytes()
            idx_b = F.astype("<u2").tobytes()
            blob = pos_b + idx_b
            while len(blob) % 4:
                blob += b"\x00"
            doc = json.dumps({
                "asset": {"version": "2.0"},
                "buffers": [{"byteLength": len(blob)}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b)},
                    {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(idx_b)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5123, "count": F.size, "type": "SCALAR"},
                ],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            }).encode("utf-8")
            while len(doc) % 4:
                doc += b" "
            proxy_glb.write_bytes(
                b"glTF"
                + (2).to_bytes(4, "little")
                + (12 + 8 + len(doc) + 8 + len(blob)).to_bytes(4, "little")
                + len(doc).to_bytes(4, "little") + b"JSON" + doc
                + len(blob).to_bytes(4, "little") + b"BIN\x00" + blob
            )

            # Export variable-bone 21-bone (14 + 4 skirt + 3 cape) .rvdtm -> GPU bake -> Engine .vdtm.glb
            rv_rep = orbit_vdtm.export_rvdtm(
                char_dir, clips=["idle", "walk"], max_tex_dim=96, cloth="robe_skirt,cape",
            )
            self.assertEqual(rv_rep["status"], "ok")
            self.assertEqual(rv_rep["bones"], 21)
            self.assertEqual(rv_rep["cloth"], ["robe_skirt", "cape"])
            rv_path = Path(rv_rep["rvdtm"])
            self.assertTrue(rv_path.exists())

            if (REPO_ROOT / "target/release/puppet-studio-core").exists():
                gpu_rep = orbit_vdtm.bake_rvdtm_gpu(
                    rv_path, clip="walk", facing="s", out_dir=char_dir / "baked", height=64, frames_count=3,
                )
                self.assertEqual(gpu_rep["status"], "ok")
                sheet = np.asarray(Image.open(gpu_rep["sheet"]).convert("RGBA"))
                self.assertGreater(int((sheet[..., 3] > 200).sum()), 100)

            eng_rep = orbit_vdtm.export_rvdtm_engine(rv_path, char_dir / "engine", name="clothed_mage")
            self.assertEqual(eng_rep["status"], "ok")
            glb_doc, _ = orbit_mocap._load_gltf(Path(eng_rep["mesh"]))
            self.assertEqual(len(glb_doc["skins"][0]["joints"]), 21)
            self.assertEqual([a["name"] for a in glb_doc["animations"]], ["idle", "walk"])

            # Quality report must handle variable cloth bones cleanly too
            qrep = orbit_vdtm_report.vdtm_quality_report(
                char_dir, clips=("walk",), pitches=(0.0,), sweep_step_deg=90.0, clip_substeps=1, res=64, raster_size=64,
            )
            self.assertEqual(qrep["name"], "clothed_mage")


if __name__ == "__main__":
    unittest.main()
