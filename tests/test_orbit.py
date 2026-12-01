"""Tests for puppet-studio's native 3D orbit guide, view bank, multi-facing .clm, and sheet baker."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import orbit, orbit_bake, orbit_guide  # noqa: E402
from puppet_studio.templates import load_template  # noqa: E402


class TestOrbitGuideAndBank(unittest.TestCase):
    def test_native_guide_renders_clean_depth_part_ids_and_compact_fists(self):
        tpl = load_template("lineup-front")
        joints, scale = orbit_guide.skeleton_to_metres(tpl, spread_arms_deg=4.0)
        prims = orbit_guide.build_primitives(joints, tpl["widths"], scale, hands="fists")
        target = np.array([0.0, 0.86, 0.0])
        cam0 = orbit_guide.make_ortho_camera(0.0, 25.0, target, 1.95)
        cam180 = orbit_guide.make_ortho_camera(-180.0, 25.0, target, 1.95)

        rgb0, dep0, pid0, alpha0 = orbit_guide.render_frame_analytic(prims, cam0, 256, lighting="even")
        rgb180, dep180, pid180, _ = orbit_guide.render_frame_analytic(prims, cam180, 256, lighting="even")

        # Background is chroma green and depth 0; foreground depth lies in [40..255]
        bg0 = pid0 == 0
        fg0 = pid0 > 0
        self.assertGreater(int(fg0.sum()), 2000)
        self.assertTrue((dep0[bg0] == 0).all())
        self.assertGreaterEqual(int(dep0[fg0].min()), 40)
        self.assertLessEqual(int(dep0[fg0].max()), 255)
        self.assertEqual(rgb0[0, 0].tolist(), list(orbit_guide.DEFAULT_BACKDROP))

        # Even ambient lighting keeps front and back brightness closely matched (ratio >= 0.88)
        lum0 = float(rgb0[fg0].mean())
        lum180 = float(rgb180[pid180 > 0].mean())
        self.assertGreater(min(lum0, lum180) / max(lum0, lum180), 0.88)

        # Compact spherical fists: no dangling vertical stick pixels > 9 cm below the wrist!
        _, wy, _ = orbit_guide.project_point(joints["l_wrist"], cam0, 256)
        fa_ys = np.nonzero(pid0 == orbit_guide.ORBIT_PART_ID["forearm_l"])[0]
        self.assertGreater(len(fa_ys), 20)
        # Fist radius is ~0.045m -> ~6 px at 256px; allow generous 14px margin (old Blender stick hung ~14-20px past)
        self.assertLess(float(fa_ys.max() - wy), 15.0)

    def test_end_to_end_bank_multifacing_clm_and_modular_bake_without_gpu(self):
        """Synthetic orbit frames rendered directly from our native guide exercise the full
        guide -> bank -> multi-facing .clm -> view-bank sheet bake + shared-guide outfit swap loop."""
        tpl = load_template("lineup-front")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            char_dir = root / "hero"
            outfit_dir = root / "hero_plate"
            char_dir.mkdir()
            outfit_dir.mkdir()

            # Build a fast small 16-frame native guide (no ffmpeg needed for unit test)
            guide_dir = char_dir / "orbit" / "guide"
            orbit_guide.build_orbit_guide(
                tpl, guide_dir, size=192, frames=17, pitch_deg=25.0,
                lighting="even", hands="fists", encode_video=False,
            )

            # Use the shaded guide frames directly as synthetic orbit frames (and a tinted copy as an outfit!)
            frames_dir = char_dir / "orbit" / "frames"
            outfit_frames = outfit_dir / "orbit" / "frames"
            frames_dir.mkdir(parents=True)
            outfit_frames.mkdir(parents=True)
            for f in range(17):
                src = guide_dir / "shaded" / f"{f:03d}.png"
                shutil.copy2(src, frames_dir / f"frame_{f + 1:05d}_.png")
                arr = np.asarray(Image.open(src).convert("RGB"), dtype=np.float32)
                is_bg = (arr[..., 1] > arr[..., 0] + 30) & (arr[..., 1] > arr[..., 2] + 30)
                tinted = arr.copy()
                tinted[~is_bg, 0] = np.clip(tinted[~is_bg, 0] * 1.1, 0, 255)
                tinted[~is_bg, 2] = np.clip(tinted[~is_bg, 2] * 0.65, 0, 255)
                Image.fromarray(tinted.astype(np.uint8), "RGB").save(outfit_frames / f"frame_{f + 1:05d}_.png")

            # Build both banks on the exact same shared guide
            bank_rep = orbit.build_bank(char_dir, guide_dir=guide_dir, step=2)
            outfit_rep = orbit.build_bank(outfit_dir, guide_dir=guide_dir, step=2)
            self.assertEqual(bank_rep["status"], "ok")
            self.assertGreater(bank_rep["mean_iou"], 0.78)
            self.assertEqual(set(bank_rep["facing_frames"].keys()), set(orbit.FACING_NAMES))
            self.assertEqual(outfit_rep["status"], "ok")

            # Bake an 8-direction walk sheet mixing base head + outfit body banks
            bake_rep = orbit_bake.bake_orbit_sheet(
                char_dir,
                clip="walk",
                facing="all8",
                height=64,
                frames_count=4,
                outfit_bank=outfit_dir,
            )
            self.assertEqual(bake_rep["status"], "ok")
            self.assertEqual(bake_rep["frame_count"], 32)
            self.assertEqual(len(bake_rep["per_facing_dirs"]), 8)
            manifest = json.loads((Path(bake_rep["out_dir"]) / "sheet-manifest.json").read_text())
            self.assertEqual(len(manifest["frames"]), 32)
            self.assertIn("anchor", manifest["frames"][0])
            self.assertEqual(manifest["frames"][0]["image"], "sheet.png")

            # Verify full runtime 24-angle + dynamic ZOrder + modular outfit Catchlight .clm compiles with zero folds
            if shutil.which("cargo") or (REPO_ROOT / "target/release/puppet-studio-core").exists():
                clm_rep = orbit.build_orbit_clm(
                    char_dir,
                    clips=["idle", "walk", "attack"],
                    outfits=[("tinted", outfit_dir)],
                    tex_size=128,
                    frames_overrides={"idle": 4, "walk": 4, "attack": 4},
                )
                self.assertEqual(clm_rep["status"], "ok")
                self.assertTrue(Path(clm_rep["clm"]).exists())
                self.assertEqual(clm_rep["facings"], list(orbit.FACING_NAMES))
                self.assertEqual(clm_rep["outfits"], ["base", "tinted"])
                self.assertEqual(clm_rep["compile"]["failed"], [])
                self.assertIn("PS04_ZERO_TRIANGLE_FOLDS", clm_rep["compile"]["passed"])
                spec = json.loads((char_dir / "build" / "orbit.spec.json").read_text())
                param_ids = [p["id"] for p in spec["structure"]["params"]]
                self.assertIn("facing", param_ids)
                self.assertIn("clip_frame", param_ids)
                self.assertIn("outfit", param_ids)
                z_bindings = [b for b in spec["structure"]["bindings"] if "ZOrder" in b["values"]]
                self.assertEqual(len(z_bindings), len(orbit.ORBIT_PARTS))

    def test_entry_anchor_attached_rejects_occluded_stubs(self) -> None:
        attached = {"bbox": [100, 200, 120, 240], "anchor_local": [60.0, 12.0]}
        occluded_foot_only = {"bbox": [100, 350, 140, 56], "anchor_local": [86.0, -142.0]}
        self.assertTrue(orbit.entry_anchor_attached(attached))
        self.assertFalse(orbit.entry_anchor_attached(occluded_foot_only))

    def test_glb_mocap_loader_retargets_humanoid_clip(self) -> None:
        import struct
        from puppet_studio import orbit_mocap
        from puppet_studio.templates import load_template

        # Build a minimal valid glTF 2.0 .glb with humanoid joint nodes and a 2-keyframe animation
        nodes = [
            {"name": "pelvis", "translation": [0.0, 1.0, 0.0], "children": [1, 10, 13]},
            {"name": "neck_01", "translation": [0.0, 0.55, 0.0], "children": [2, 3, 6]},
            {"name": "head", "translation": [0.0, 0.2, 0.0]},
            {"name": "upperarm_l", "translation": [0.2, -0.05, 0.0], "children": [4]},
            {"name": "lowerarm_l", "translation": [0.0, -0.3, 0.0], "children": [5]},
            {"name": "hand_l", "translation": [0.0, -0.25, 0.0]},
            {"name": "upperarm_r", "translation": [-0.2, -0.05, 0.0], "children": [7]},
            {"name": "lowerarm_r", "translation": [0.0, -0.3, 0.0], "children": [8]},
            {"name": "hand_r", "translation": [0.0, -0.25, 0.0]},
            {"name": "unused_prop", "translation": [0.0, 0.0, 0.0]},
            {"name": "thigh_l", "translation": [0.1, -0.05, 0.0], "children": [11]},
            {"name": "calf_l", "translation": [0.0, -0.45, 0.0], "children": [12]},
            {"name": "foot_l", "translation": [0.0, -0.45, 0.0]},
            {"name": "thigh_r", "translation": [-0.1, -0.05, 0.0], "children": [14]},
            {"name": "calf_r", "translation": [0.0, -0.45, 0.0], "children": [15]},
            {"name": "foot_r", "translation": [0.0, -0.45, 0.0]},
        ]
        times = np.array([0.0, 0.5], dtype=np.float32).tobytes()
        # Rotate upperarm_l forward 45 deg around X
        s = math.sin(math.radians(-22.5))
        c = math.cos(math.radians(-22.5))
        rots = np.array([[0.0, 0.0, 0.0, 1.0], [s, 0.0, 0.0, c]], dtype=np.float32).tobytes()
        bin_blob = times + rots
        while len(bin_blob) % 4:
            bin_blob += b"\x00"
        gltf = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(bin_blob)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(times)},
                {"buffer": 0, "byteOffset": len(times), "byteLength": len(rots)},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC4"},
            ],
            "nodes": nodes,
            "animations": [{
                "name": "test_swing",
                "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}],
            }],
        }
        jbytes = json.dumps(gltf).encode("utf-8")
        while len(jbytes) % 4:
            jbytes += b" "
        total_len = 12 + 8 + len(jbytes) + 8 + len(bin_blob)
        glb = (
            b"glTF" + struct.pack("<II", 2, total_len)
            + struct.pack("<II", len(jbytes), 0x4E4F534A) + jbytes
            + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "swing.glb"
            p.write_bytes(glb)
            self.assertEqual(orbit_mocap.list_glb_clips(p), ["test_swing"])
            rest_joints, _ = orbit_guide.skeleton_to_metres(load_template("lineup-front"))
            poses, fps, cname = orbit_mocap.load_mocap_clip(p, rest_joints, clip_name="test_swing", frames_count=6, fps=12)
            self.assertEqual(cname, "test_swing")
            self.assertEqual(fps, 12)
            self.assertEqual(len(poses), 6)
            j0, part_R0, sword0 = poses[0]
            self.assertGreater(j0["head"][1], j0["neck"][1])
            self.assertEqual(set(part_R0.keys()), set(orbit.ORBIT_PARTS))
            self.assertIn("grip", sword0)


if __name__ == "__main__":
    unittest.main()
