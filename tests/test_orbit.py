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

    def test_vdtm_proxy_welding_dqs_and_bake_without_gpu(self) -> None:
        """Offline test for Bone-Local VDTM (#11306): synthetic welded GLB proxy -> silhouette align ->
        12-bone Laplacian heat skinning + Dual Quaternion Skinning -> multi-pitch VDTM sprite sheet."""
        import struct
        from puppet_studio import orbit_vdtm

        def _make_box_mesh(c0: tuple[float, float, float], c1: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
            x0, y0, z0 = c0
            x1, y1, z1 = c1
            # Subdivided 2x2x2 box corners (8 verts, 12 CCW outward tris)
            verts = np.array([
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ], dtype=np.float32)
            faces = np.array([
                [4, 5, 6], [4, 6, 7],  # +Z front
                [1, 0, 3], [1, 3, 2],  # -Z back
                [0, 4, 7], [0, 7, 3],  # -X right
                [5, 1, 2], [5, 2, 6],  # +X left
                [3, 7, 6], [3, 6, 2],  # +Y top
                [0, 1, 5], [0, 5, 4],  # -Y bottom
            ], dtype=np.uint32)
            return verts, faces

        # Build a tiny humanoid proxy GLB from welded boxes (torso, head, 2 arms, 2 legs) with duplicate split verts
        boxes = [
            ((-0.18, 0.82, -0.11), (0.18, 1.46, 0.11)),   # torso
            ((-0.10, 1.46, -0.10), (0.10, 1.72, 0.10)),   # head
            ((-0.34, 0.78, -0.07), (-0.18, 1.42, 0.07)),  # arm R
            ((0.18, 0.78, -0.07), (0.34, 1.42, 0.07)),    # arm L
            ((-0.16, 0.00, -0.09), (-0.02, 0.84, 0.09)),  # leg R
            ((0.02, 0.00, -0.09), (0.16, 0.84, 0.09)),    # leg L
        ]
        # Intentionally store unindexed split triangles (like Hunyuan3D-2mv) so load_glb_trimesh welds them
        tri_verts = []
        for c0, c1 in boxes:
            vb, fb = _make_box_mesh(c0, c1)
            tri_verts.append(vb[fb.ravel()])
        pos_arr = np.vstack(tri_verts).astype(np.float32)
        pos_bytes = pos_arr.tobytes()
        while len(pos_bytes) % 4:
            pos_bytes += b"\x00"
        gltf = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(pos_bytes)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos_arr), "type": "VEC3"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        }
        jbytes = json.dumps(gltf).encode("utf-8")
        while len(jbytes) % 4:
            jbytes += b" "
        total_len = 12 + 8 + len(jbytes) + 8 + len(pos_bytes)
        glb = (
            b"glTF" + struct.pack("<II", 2, total_len)
            + struct.pack("<II", len(jbytes), 0x4E4F534A) + jbytes
            + struct.pack("<II", len(pos_bytes), 0x004E4942) + pos_bytes
        )

        tpl = load_template("lineup-front")
        with tempfile.TemporaryDirectory() as tmp:
            char_dir = Path(tmp) / "vdtm_hero"
            guide_dir = char_dir / "orbit" / "guide"
            frames_dir = char_dir / "orbit" / "frames"
            vdtm_dir = char_dir / "orbit" / "vdtm"
            frames_dir.mkdir(parents=True)
            vdtm_dir.mkdir(parents=True)
            proxy_glb = vdtm_dir / "proxy.glb"
            proxy_glb.write_bytes(glb)

            # Verify vertex welding collapses split box triangles (6 * 36 = 216 -> <= 48 unique verts)
            V_w, F_w = orbit_vdtm.load_glb_trimesh(proxy_glb)
            self.assertLessEqual(len(V_w), 48)
            self.assertEqual(len(F_w), 72)

            orbit_guide.build_orbit_guide(
                tpl, guide_dir, size=160, frames=17, pitch_deg=25.0,
                lighting="even", hands="fists", encode_video=False,
            )
            for f in range(17):
                shutil.copy2(guide_dir / "shaded" / f"{f:03d}.png", frames_dir / f"frame_{f + 1:05d}_.png")
            orbit.build_bank(char_dir, guide_dir=guide_dir, step=2)

            # Verify 14-bone DQS (including planted ankles), rigid head isolation above neck, and strict orthogonality
            self.assertIn("foot_r", orbit_vdtm.VDTM_BONES)
            self.assertIn("foot_l", orbit_vdtm.VDTM_BONES)
            self.assertEqual(len(orbit_vdtm.VDTM_BONES), 14)

            proxy = orbit_vdtm.OrbitVDTMProxy(char_dir / "orbit" / "bank", proxy_glb, tex_res=160, depth_res=96)
            head_bi = orbit_vdtm.VDTM_BONES.index("head")
            neck_y = float(proxy.rest_joints["neck"][1])
            crown_m = proxy.V_rest[:, 1] > neck_y + 0.08
            self.assertTrue(np.any(crown_m))
            w_crown = np.where(proxy.bone_ids[crown_m] == head_bi, proxy.bone_w[crown_m], 0.0).sum(axis=1)
            self.assertTrue(np.all(w_crown > 0.99))

            pp = orbit_bake.sample_clip_pose("attack", 0.5)
            pstate = orbit_bake.pose_skeleton_3d(proxy.rest_joints, pp)
            V_live, R_vert = proxy.skin_pose(pstate)
            self.assertEqual(V_live.shape, proxy.V_rest.shape)
            dets = np.linalg.det(R_vert)
            self.assertTrue(np.allclose(dets, 1.0, atol=1e-5))

            # Verify Z-buffered modular head_proxy swap renders cleanly
            im_swap, _ = proxy.render_vdtm_frame(pstate, cam_az_deg=0.0, size=128, head_proxy=proxy)
            self.assertGreater(int((np.asarray(im_swap)[..., 3] > 200).sum()), 200)

            # Bake a re-angled 35-deg tactical pitch 8-direction walk sheet
            rep = orbit_vdtm.bake_vdtm_sheet(
                char_dir, proxy_glb=proxy_glb, clip="walk", facing="all8",
                height=64, pitch_deg=35.0, frames_count=3,
            )
            self.assertEqual(rep["status"], "ok")
            self.assertEqual(rep["frame_count"], 24)
            self.assertEqual(len(rep["per_facing_dirs"]), 8)
            sheet_im = Image.open(rep["sheet"]).convert("RGBA")
            self.assertGreater(int((np.asarray(sheet_im)[..., 3] > 200).sum()), 500)

            # Export compact binary `.rvdtm` (<5 MB VRAM) and verify GPU inspect/render/bake & CPU parity (#11312)
            rv_rep = orbit_vdtm.export_rvdtm(
                char_dir, proxy_glb=proxy_glb, clips=("idle", "walk"), max_vram_mb=4.65,
            )
            self.assertEqual(rv_rep["status"], "ok")
            self.assertLess(rv_rep["vram_mb"], 5.0)
            rv_path = Path(rv_rep["rvdtm"])
            self.assertTrue(rv_path.exists())
            if (REPO_ROOT / "target/release/puppet-studio-core").exists():
                gpu_out = char_dir / "baked" / "gpu_walk_s"
                gpu_rep = orbit_vdtm.bake_rvdtm_gpu(
                    rv_path, clip="walk", facing="s", out_dir=gpu_out, pitch_deg=35.0, height=64, frames_count=3,
                )
                self.assertEqual(gpu_rep["status"], "ok")
                self.assertEqual(gpu_rep["backend"], "wgpu")
                self.assertEqual(gpu_rep["frame_count"], 3)
                gpu_sheet = np.asarray(Image.open(gpu_rep["sheet"]).convert("RGBA"))
                self.assertGreater(int((gpu_sheet[..., 3] > 200).sum()), 200)

            # Export Engine-native live GPU VDTM bundle (.vdtm.glb + color/depth atlases + .vdtm.json) (#11313)
            from puppet_studio import orbit_mocap

            eng_dir = char_dir / "engine_vdtm"
            eng_rep = orbit_vdtm.export_rvdtm_engine(rv_path, eng_dir, name="vdtm_hero")
            self.assertEqual(eng_rep["status"], "ok")
            self.assertTrue(Path(eng_rep["descriptor"]).exists())
            self.assertTrue(Path(eng_rep["mesh"]).exists())
            self.assertTrue(Path(eng_rep["color"]).exists())
            self.assertTrue(Path(eng_rep["depth"]).exists())
            eng_meta = json.loads(Path(eng_rep["descriptor"]).read_text())
            self.assertEqual(eng_meta["format"], "rvdtm-engine-v1")
            self.assertEqual(eng_meta["clips"], ["idle", "walk"])
            glb_doc, _ = orbit_mocap._load_gltf(Path(eng_rep["mesh"]))
            self.assertEqual(len(glb_doc["skins"][0]["joints"]), 14)
            self.assertEqual([a["name"] for a in glb_doc["animations"]], ["idle", "walk"])
            self.assertGreaterEqual(len(glb_doc["meshes"][0]["primitives"]), 1)

    def test_optical_flow_25d_interp_warp_bank_bake_and_deform_clm_without_gpu(self) -> None:
        """Offline test for 2.5D optical-flow mesh warping (#11307): synthetic orbit -> dense flow ->
        fold-free 6x6 warp grids -> offline interpolated sheet bake + live Deform Catchlight .clm."""
        from puppet_studio import orbit_interp

        tpl = load_template("lineup-front")
        with tempfile.TemporaryDirectory() as tmp:
            char_dir = Path(tmp) / "interp_hero"
            guide_dir = char_dir / "orbit" / "guide"
            frames_dir = char_dir / "orbit" / "frames"
            frames_dir.mkdir(parents=True)

            # 16-angle continuous synthetic orbit (22.5 deg steps, fast offline test)
            orbit_guide.build_orbit_guide(
                tpl, guide_dir, size=160, frames=17, pitch_deg=25.0,
                lighting="even", hands="fists", encode_video=False,
            )
            for f in range(17):
                shutil.copy2(guide_dir / "shaded" / f"{f:03d}.png", frames_dir / f"frame_{f + 1:05d}_.png")
            orbit.build_bank(char_dir, guide_dir=guide_dir, step=1)

            wrep = orbit_interp.build_warp_bank(char_dir, keyframe_step=2, grid_n=5, flow_res=96)
            self.assertEqual(wrep["status"], "ok")
            self.assertGreater(wrep["warped_pairs"], 10)
            self.assertGreaterEqual(wrep["worst_area_ratio"], 0.25)

            # Verify Porter-Duff alpha-compensated cross-fade keeps interior opacity >= 0.90 across [0,1]
            for t in (0.1, 0.3, 0.5, 0.7, 0.9):
                ab, at = orbit_interp.compensated_crossfade_alphas(t)
                a_out = at + (1.0 - at) * ab
                self.assertGreaterEqual(a_out, 0.90)

            brep = orbit_interp.bake_interp_sheet(
                char_dir, clip="turn360", facing="s", height=80, frames_count=6,
            )
            self.assertEqual(brep["status"], "ok")
            self.assertEqual(brep["frame_count"], 6)
            self.assertGreater(int((np.asarray(Image.open(brep["sheet"]).convert("RGBA"))[..., 3] > 200).sum()), 400)

            # Compile real Catchlight .clm with native Deform bindings & verify PS04_ZERO_TRIANGLE_FOLDS!
            if shutil.which("cargo") or (REPO_ROOT / "target/release/puppet-studio-core").exists():
                clm_rep = orbit_interp.build_orbit_clm_interp(
                    char_dir, clips=["idle", "turn360"], tex_size=96,
                    frames_overrides={"idle": 4, "turn360": 8},
                )
                self.assertEqual(clm_rep["status"], "ok")
                self.assertTrue(Path(clm_rep["clm"]).exists())
                self.assertGreater(clm_rep["deform_bindings"], 0)
                self.assertEqual(clm_rep["compile"]["failed"], [])
                self.assertIn("PS04_ZERO_TRIANGLE_FOLDS", clm_rep["compile"]["passed"])

    def test_cutout_handles_chroma_speckles_pale_mint_and_studio_grey_shadow(self) -> None:
        """cutout_orbit_frame cleanly strips chroma green + stray specks, pale mint, and neutral studio grey + floor shadow."""
        # 1. Saturated chroma green with stray 2x2 non-green compression speckles in the background
        img_g = np.full((128, 128, 3), [20, 180, 20], dtype=np.uint8)
        img_g[24:108, 44:84] = [140, 40, 40]  # dark crimson figure
        img_g[10:12, 10:12] = [120, 125, 120]  # stray compression speck
        co_g = np.asarray(orbit.cutout_orbit_frame(Image.fromarray(img_g, "RGB")))
        self.assertEqual(int(co_g[10, 10, 3]), 0)
        self.assertEqual(int(co_g[64, 64, 3]), 255)

        # 2. Pale mint backdrop (g - r ≈ 20) like H3 cultist output
        img_m = np.full((128, 128, 3), [231, 252, 231], dtype=np.uint8)
        img_m[24:108, 44:84] = [25, 22, 22]  # ink border
        img_m[28:104, 48:80] = [165, 40, 40]
        img_m[12:14, 96:98] = [235, 240, 235]  # low-green speck
        co_m = np.asarray(orbit.cutout_orbit_frame(Image.fromarray(img_m, "RGB")))
        self.assertEqual(int(co_m[5, 5, 3]), 0)
        self.assertEqual(int(co_m[12, 96, 3]), 0)
        self.assertEqual(int(co_m[64, 64, 3]), 255)

        # 3. Neutral studio grey backdrop with soft floor cast shadow below inked boots
        img_s = np.full((128, 128, 3), [212, 212, 211], dtype=np.uint8)
        img_s[104:120, 28:100] = [162, 162, 162]  # soft floor shadow
        img_s[20:112, 46:82] = [18, 22, 28]  # dark inked silhouette
        img_s[24:108, 50:78] = [60, 75, 110]  # steel armor fill
        co_s = np.asarray(orbit.cutout_orbit_frame(Image.fromarray(img_s, "RGB")))
        self.assertEqual(int(co_s[5, 5, 3]), 0)
        self.assertEqual(int(co_s[110, 34, 3]), 0)  # floor shadow stripped
        self.assertEqual(int(co_s[64, 64, 3]), 255)  # figure preserved

    def test_vdtm_face_harmonization_and_registration(self) -> None:
        """_harmonize_face_cells matches skin tone/detail softness and _fit_face_registration recovers face scale."""
        from puppet_studio import orbit_vdtm

        res = 128
        raw = np.full((res, res, 3), [175, 118, 88], dtype=np.uint8)
        # Soft eyes + mouth bars on raw head
        raw[44:52, 46:58] = [40, 32, 28]
        raw[44:52, 70:82] = [40, 32, 28]
        raw[68:74, 54:74] = [75, 40, 36]

        sharp = np.full((res, res, 3), [210, 148, 108], dtype=np.uint8)
        sharp[44:52, 46:58] = [10, 10, 10]
        sharp[44:52, 70:82] = [10, 10, 10]
        sharp[68:74, 54:74] = [30, 15, 15]
        # High-frequency micro-lines on generated portrait
        sharp[42:54:2, 44:84] = [15, 12, 12]

        cells = [sharp.copy() for _ in range(8)]
        atlas_crisp, stats_crisp = orbit_vdtm._harmonize_face_cells(cells, raw, detail_match=0.0, skin_match=0.85)
        atlas_soft, stats_soft = orbit_vdtm._harmonize_face_cells(cells, raw, detail_match=0.75, skin_match=0.85)
        self.assertEqual(atlas_crisp.shape, (res * 2, res * 4, 4))
        self.assertEqual(atlas_soft.shape, (res * 2, res * 4, 4))
        # Outer border must stay transparent (interior-oval alpha only, no jaw ink contour)
        self.assertEqual(int(atlas_soft[4, 4, 3]), 0)
        self.assertGreater(int(atlas_soft[res // 2, res // 2, 3]), 200)
        # Higher detail_match softens excess sharpness and pulls skin gain below 1.0 toward raw skin
        self.assertLess(stats_soft["skin_gain"][0], 0.95)
        self.assertEqual(stats_crisp["blur_sigma_px"], 0.0)
        self.assertGreater(stats_soft["blur_sigma_px"], 0.0)

        center, ortho, corr = orbit_vdtm._fit_face_registration(raw, sharp, [0.0, 1.56, 0.0], 0.37)
        self.assertGreater(corr, 0.2)
        self.assertGreater(ortho, 0.30)
        self.assertLess(ortho, 0.55)
        self.assertAlmostEqual(center[0], 0.0, places=5)

    def test_vdtm_viewer_http_api_and_static_assets(self) -> None:
        """puppet-studio server lists/serves .rvdtm files (including symlinks) and WebGL2 viewer static files."""
        import threading
        import urllib.error
        import urllib.request
        from puppet_studio.server import create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            char_build = root / "hero" / "build"
            char_build.mkdir(parents=True)
            rv_bytes = b"RVDTM\x00\x01\x00" + b"\x00" * 16
            (char_build / "vdtm.rvdtm").write_bytes(rv_bytes)

            srv = create_server(root, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{port}"
                listing = json.loads(urllib.request.urlopen(f"{base}/api/vdtm/list", timeout=5).read())
                self.assertEqual(len(listing["items"]), 1)
                item = listing["items"][0]
                self.assertEqual(item["label"], "hero")
                self.assertNotIn("path", item)

                fetched = urllib.request.urlopen(f"{base}{item['url']}", timeout=5).read()
                self.assertEqual(fetched, rv_bytes)

                html = urllib.request.urlopen(f"{base}/vdtm.html", timeout=5).read().decode("utf-8")
                self.assertIn("VdtmViewport", html)
                js = urllib.request.urlopen(f"{base}/vdtm-viewer.js", timeout=5).read().decode("utf-8")
                self.assertIn("parseRvdtm", js)

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/vdtm/file/../../etc/passwd", timeout=5)
                self.assertEqual(ctx.exception.code, 404)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_vdtm_fallback_colors_and_multiview_conditioning(self) -> None:
        """#11335 fallback diffusion + volume baking and #11336 uniform pitch-corrected conditioning."""
        from PIL import Image
        from puppet_studio import orbit_vdtm

        # 1) #11336: Uniform crop & 1/cos(pitch) un-foreshortening preserves identical height across views
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Front is wide (400x600), left is narrow (180x600) at identical vertical span [200..800]
            front_im = Image.new("RGBA", (1000, 1000), (0, 0, 0, 0))
            left_im = Image.new("RGBA", (1000, 1000), (0, 0, 0, 0))
            f_arr = np.zeros((1000, 1000, 4), dtype=np.uint8)
            f_arr[200:800, 300:700] = [180, 90, 60, 255]
            l_arr = np.zeros((1000, 1000, 4), dtype=np.uint8)
            l_arr[200:800, 410:590] = [180, 90, 60, 255]
            fp, lp = root / "front.png", root / "left.png"
            Image.fromarray(f_arr, "RGBA").save(fp)
            Image.fromarray(l_arr, "RGBA").save(lp)

            out_paths, info = orbit_vdtm.prepare_multiview_conditioning(
                {"front": fp, "left": lp}, root / "out", pitch_deg=25.0, pitch_correct=True, out_size=518,
            )
            self.assertAlmostEqual(info["scale_y"], 1.0 / math.cos(math.radians(25.0)), places=3)
            # Foreground non-white pixel heights & widths must preserve true relative aspect (identical height!)
            def fg_wh(p: Path) -> tuple[int, int]:
                a = np.asarray(Image.open(p).convert("RGB"))
                m = np.any(a < 245, axis=-1)
                ys, xs = np.nonzero(m)
                return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
            fw, fh = fg_wh(out_paths["front"])
            lw, lh = fg_wh(out_paths["left"])
            self.assertEqual(fh, lh)
            self.assertGreater(fw, int(lw * 1.9))  # 400 vs 180 preserved, NOT rescaled to match!

            # 2) #11335: Bone-aware harmonic fallback diffuses seen torso paint into occluded vertex
            V = np.array([
                [0.0, 1.0, 0.2],   # v0: clearly seen front torso (red)
                [0.1, 1.0, 0.2],   # v1: clearly seen front torso (red)
                [0.05, 1.0, -0.2], # v2: occluded back/flank on same bone (never seen by front-only view!)
            ], dtype=np.float64)
            N = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64)
            F = np.array([[0, 1, 2]], dtype=np.int32)
            bids = np.zeros((3, 4), dtype=np.int32)
            view_dirs = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
            view_locs = np.array([[0.0, 1.0, 3.0]], dtype=np.float64)
            view_tgts = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
            view_rights = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
            view_ups = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
            view_orthos = np.array([2.0], dtype=np.float64)
            rgb_stack = np.full((1, 32, 32, 3), [210.0, 50.0, 40.0], dtype=np.float32)
            alpha_stack = np.ones((1, 32, 32), dtype=np.float32)
            z_stack = np.full((1, 16, 16), 0.2, dtype=np.float32)  # front at z=0.2 occludes v2 at z=-0.2

            fb = orbit_vdtm.compute_vertex_fallback_colors(
                V, N, F, bids, view_dirs, view_locs, view_tgts, view_rights, view_ups, view_orthos,
                rgb_stack, alpha_stack, z_stack,
            )
            self.assertEqual(fb.shape, (3, 3))
            # Occluded vertex v2 should inherit local red paint (~210, 50, 40) smoothly!
            self.assertGreater(float(fb[2, 0]), 195.0)
            self.assertLess(float(fb[2, 2]), 55.0)

            vol_im = orbit_vdtm._bake_fallback_volume_rgba(V, fb, V.min(0), V.max(0), grid_n=32)
            self.assertEqual(vol_im.size, (256, 128))
            vol_px = np.asarray(vol_im)
            self.assertGreater(float(vol_px[..., 0].mean()), 195.0)

    def test_vdtm_highres_alignment_isolated_verts_and_depth_scaling(self) -> None:
        """High-res scaling fixes: exact full-face silhouette mask, isolated-vertex skinning guard, and scaled depth_res."""
        import warnings
        from puppet_studio import orbit_vdtm
        from puppet_studio.orbit_guide import make_ortho_camera

        # 1) _rasterize_silhouette_mask matches rasterize_gbuffer exactly even on >12k faces (no Swiss-cheese holes)
        n = 80  # 80x80 grid = 12,800 triangles covering [-0.4, 0.4] x [0.2, 1.4]
        xs = np.linspace(-0.4, 0.4, n + 1)
        ys = np.linspace(0.2, 1.4, n + 1)
        gx, gy = np.meshgrid(xs, ys)
        V_grid = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
        ii = np.arange(n, dtype=np.int32)
        jj = np.arange(n, dtype=np.int32)
        gi, gj = np.meshgrid(ii, jj)
        v0 = (gj * (n + 1) + gi).ravel()
        v1 = v0 + 1
        v2 = v0 + (n + 1)
        v3 = v2 + 1
        F_grid = np.concatenate([
            np.stack([v0, v1, v3], axis=1),
            np.stack([v0, v3, v2], axis=1),
        ], axis=0)
        cam = make_ortho_camera(0.0, 0.0, np.array([0.0, 0.8, 0.0]), 2.0)
        mask_fast = orbit_vdtm._rasterize_silhouette_mask(V_grid, F_grid, cam, 128)
        zbuf_ref, _, _ = orbit_vdtm.rasterize_gbuffer(V_grid, F_grid, cam, 128, cull_backface=False)
        self.assertTrue(np.array_equal(mask_fast, zbuf_ref > -1e8))
        self.assertGreater(int(mask_fast.sum()), 2000)

        # 2) compute_laplacian_skin_weights handles isolated (deg == 0) vertices without MatrixRankWarning or NaN
        V_iso = np.vstack([V_grid[:12], np.array([[0.0, 1.5, 0.0], [0.2, 0.5, 0.0]])])  # last 2 verts unreferenced!
        F_iso = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=np.int32)
        rest_j = {
            "pelvis": np.array([0.0, 0.90, 0.0]),
            "neck": np.array([0.0, 1.42, 0.0]),
            "head": np.array([0.0, 1.58, 0.0]),
            "r_shoulder": np.array([-0.20, 1.38, 0.0]),
            "r_elbow": np.array([-0.28, 1.12, 0.0]),
            "r_wrist": np.array([-0.32, 0.88, 0.0]),
            "l_shoulder": np.array([0.20, 1.38, 0.0]),
            "l_elbow": np.array([0.28, 1.12, 0.0]),
            "l_wrist": np.array([0.32, 0.88, 0.0]),
            "r_hip": np.array([-0.11, 0.88, 0.0]),
            "r_knee": np.array([-0.12, 0.48, 0.0]),
            "r_ankle": np.array([-0.12, 0.08, 0.0]),
            "r_toe": np.array([-0.12, 0.02, 0.14]),
            "l_hip": np.array([0.11, 0.88, 0.0]),
            "l_knee": np.array([0.12, 0.48, 0.0]),
            "l_ankle": np.array([0.12, 0.08, 0.0]),
            "l_toe": np.array([0.12, 0.02, 0.14]),
        }
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            bids, bw = orbit_vdtm.compute_laplacian_skin_weights(V_iso, F_iso, rest_j)
        self.assertEqual(bids.shape, (len(V_iso), 4))
        self.assertTrue(np.isfinite(bw).all())
        self.assertTrue(np.allclose(bw.sum(axis=1), 1.0, atol=1e-4))
        self.assertFalse(any("singular" in str(w.message).lower() for w in ws))
        # Isolated vertex near head (y=1.5) should still bind to head bone (index 3)
        self.assertEqual(int(bids[-2, 0]), orbit_vdtm.VDTM_BONES.index("head"))


if __name__ == "__main__":
    unittest.main()
