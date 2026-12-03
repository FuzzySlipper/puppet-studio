"""Tests for the Bone-Local VDTM quality report."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import orbit, orbit_guide, orbit_vdtm, orbit_vdtm_report  # noqa: E402
from puppet_studio.templates import load_template  # noqa: E402

_BOXES = (
    ((-0.18, 0.82, -0.11), (0.18, 1.46, 0.11)),   # torso
    ((-0.10, 1.46, -0.10), (0.10, 1.72, 0.10)),   # head
    ((-0.34, 0.78, -0.07), (-0.18, 1.42, 0.07)),  # arm R
    ((0.18, 0.78, -0.07), (0.34, 1.42, 0.07)),    # arm L
    ((-0.16, 0.00, -0.09), (-0.02, 0.84, 0.09)),  # leg R
    ((0.02, 0.00, -0.09), (0.16, 0.84, 0.09)),    # leg L
)
_BOX_FACES = np.array([
    [4, 5, 6], [4, 6, 7], [1, 0, 3], [1, 3, 2], [0, 4, 7], [0, 7, 3],
    [5, 1, 2], [5, 2, 6], [3, 7, 6], [3, 6, 2], [0, 1, 5], [0, 5, 4],
], dtype=np.uint32)


def _box_humanoid_glb() -> bytes:
    tris = []
    for (x0, y0, z0), (x1, y1, z1) in _BOXES:
        verts = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ], dtype=np.float32)
        tris.append(verts[_BOX_FACES.ravel()])
    pos = np.vstack(tris).astype(np.float32)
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


class TestVdtmQualityReport(unittest.TestCase):
    def test_continuity_separates_soft_drift_from_hard_switch(self) -> None:
        region = np.zeros(4, dtype=np.int32)
        vis = np.ones(4, dtype=bool)
        w = np.ones(4)
        base = np.full((4, 3), 100.0, dtype=np.float32)
        drift = base + 2.0
        jump = drift.copy()
        jump[:2] += 90.0

        acc = orbit_vdtm_report._Continuity(region)
        for label, rgb in enumerate((base, drift, jump)):
            acc.add(float(label), rgb, vis, w)
        s = acc.summary()

        self.assertEqual(s["steps"], 2)
        self.assertEqual(s["hard_switch_area"]["max"], 0.5)
        self.assertEqual(s["hard_switch_area"]["at"], 2.0)
        self.assertEqual(s["worst_step"]["at"], 2.0)
        self.assertAlmostEqual(s["by_region"]["head"]["p99"], 90.0)

        hidden = orbit_vdtm_report._Continuity(region)
        hidden.add(0.0, base, vis, w)
        hidden.add(1.0, jump, np.zeros(4, dtype=bool), w)
        self.assertEqual(hidden.summary(), {})

    def test_fallback_weight_is_read_off_the_shader_and_restored(self) -> None:
        class Proxy:
            fallback_rgb = np.full((3, 3), 40.0, dtype=np.float32)

        proxy = Proxy()
        share = np.array([0.0, 0.25, 1.0])
        paint = np.full((3, 3), 200.0)

        def shade() -> np.ndarray:
            return paint * (1.0 - share[:, None]) + proxy.fallback_rgb * share[:, None]

        weight = orbit_vdtm_report._fallback_weight(proxy, shade)
        np.testing.assert_allclose(weight, share, atol=1e-6)
        np.testing.assert_array_equal(proxy.fallback_rgb, np.full((3, 3), 40.0, dtype=np.float32))
        self.assertIsNone(orbit_vdtm_report._fallback_weight(object(), shade))

    def test_edge_colour_is_carried_out_clean_and_covers_only_its_own_part(self) -> None:
        # A beige square of paint whose outermost ring is tinted by a green backdrop.
        arr = np.zeros((64, 64, 4), dtype=np.float32)
        arr[16:48, 16:48] = (200.0, 180.0, 150.0, 255.0)
        ring = np.zeros((64, 64), dtype=bool)
        ring[16:48, 16:48] = True
        ring[17:47, 17:47] = False
        arr[ring, :3] = (150.0, 230.0, 120.0)
        arr[17:47, 20, :3] = (90.0, 60.0, 40.0)          # a dark brush stroke three texels inside the left edge
        # The proxy overshoots the square on every side. Left of it the surface is the same part at
        # the same depth; right of it the same part far behind; above it another part.
        depth = np.full((64, 64), 1.0, dtype=np.float32)
        depth[:, 48:] = 0.5
        region = np.zeros((64, 64), dtype=np.int16)
        region[:16, :] = 1
        depth[60:, :] = -1e9
        region[60:, :] = -1

        rgb, covers = orbit_vdtm._carry_paint_outward(arr, 10.0, depth, region)
        # Colour carried out comes from inside the tinted ring, and the ring itself loses its green cast.
        np.testing.assert_allclose(rgb[30, 10], (200.0, 180.0, 150.0), atol=0.5)
        self.assertLessEqual(float(rgb[30, 16, 1]), float(max(rgb[30, 16, 0], rgb[30, 16, 2])))
        np.testing.assert_allclose(rgb[30, 30], (200.0, 180.0, 150.0))
        # Past the outline the painting is mirrored about its edge, not smeared: the stroke three
        # texels inside the solid paint reappears three texels outside it, crisp.
        np.testing.assert_allclose(rgb[30, 14], (90.0, 60.0, 40.0))
        np.testing.assert_allclose(rgb[30, 13], (200.0, 180.0, 150.0))
        self.assertTrue(bool(covers[30, 10]))        # same part, same depth
        self.assertFalse(bool(covers[30, 52]))       # same part, far behind
        self.assertFalse(bool(covers[10, 30]))       # another part
        self.assertFalse(bool(covers[30, 30]))       # paint itself is not margin
        self.assertFalse(bool(covers[30, 2]))        # beyond the margin's width
        self.assertFalse(bool(covers[62, 30]))       # no proxy there
        self.assertLess(float(covers[30, 15]), float(covers[30, 8]))   # the mark grows with distance out
        self.assertLessEqual(float(covers.max()), 1.0)
        _, unmarked = orbit_vdtm._carry_paint_outward(arr, 10.0)
        self.assertFalse(bool(unmarked.any()))

    def test_a_limb_hides_a_strip_of_what_is_behind_it_but_a_head_does_not(self) -> None:
        # Part 0 fills the frame at depth 0; part 1 is a bar 0.2 nearer; part 2 a block 0.02 nearer.
        zb = np.zeros((40, 40), dtype=np.float32)
        part = np.zeros((40, 40), dtype=np.int16)
        zb[:, 10:14], part[:, 10:14] = 0.2, 1
        zb[:, 30:34], part[:, 30:34] = 0.02, 2
        zb[38:, :], part[38:, :] = -1e9, -1
        out = orbit_vdtm._spread_occluders(zb, part, 3)
        np.testing.assert_allclose(out[5, 7:10], 0.2)       # three texels beside the bar now count as hidden
        np.testing.assert_allclose(out[5, 14:17], 0.2)
        self.assertEqual(float(out[5, 6]), 0.0)             # no further than the radius
        np.testing.assert_allclose(out[5, 10:14], 0.2)      # the bar itself is unchanged
        self.assertEqual(float(out[5, 28]), 0.0)            # a part barely in front hides nothing
        self.assertLess(float(out[39, 11]), -1e8)           # empty stays empty
        np.testing.assert_array_equal(orbit_vdtm._spread_occluders(zb, part, 3, skip=(1,)), zb)
        np.testing.assert_array_equal(orbit_vdtm._spread_occluders(zb, part, 0), zb)

    def test_the_head_takes_one_painting_where_the_body_mixes_two(self) -> None:
        tpl = load_template("lineup-front")
        with tempfile.TemporaryDirectory() as tmp:
            char_dir = Path(tmp) / "vdtm_hero"
            guide_dir = char_dir / "orbit" / "guide"
            frames_dir = char_dir / "orbit" / "frames"
            vdtm_dir = char_dir / "orbit" / "vdtm"
            frames_dir.mkdir(parents=True)
            vdtm_dir.mkdir(parents=True)
            (vdtm_dir / "proxy.glb").write_bytes(_box_humanoid_glb())
            orbit_guide.build_orbit_guide(
                tpl, guide_dir, size=160, frames=25, pitch_deg=25.0,
                lighting="even", hands="fists", encode_video=False,
            )
            for f in range(25):
                shutil.copy2(guide_dir / "shaded" / f"{f:03d}.png", frames_dir / f"frame_{f + 1:05d}_.png")
            orbit.build_bank(char_dir, guide_dir=guide_dir, step=1)
            proxy = orbit_vdtm.OrbitVDTMProxy(char_dir / "orbit" / "bank", vdtm_dir / "proxy.glb", tex_res=96, depth_res=96)

        # Give every painting one flat colour of its own, so a shaded pixel shows which it came from.
        n_views = len(proxy.view_frames)
        self.assertGreaterEqual(n_views, 12)
        colours = np.stack([np.array([10.0 * c, 250.0 - 10.0 * c, 128.0]) for c in range(n_views)]).astype(np.float32)
        proxy.view_rgb_stack = np.broadcast_to(colours[:, None, None, :], proxy.view_rgb_stack.shape).copy()

        head_w = proxy._head_vertex_weight()
        self.assertGreater(int((head_w > 0.99).sum()), 0)
        step = float(np.degrees(np.arccos(np.clip(proxy.view_dirs[0] @ proxy.view_dirs[1], -1.0, 1.0))))
        az0 = float(proxy.view_cams[0].get("azimuth_deg", 0.0))
        sign = -1.0 if proxy.view_cams[1].get("azimuth_deg", -step) < az0 else 1.0
        R_id = np.broadcast_to(np.eye(3), (len(proxy.V_rest), 3, 3))

        def shade(az: float, head_sharpness: float, lock_body: bool = False) -> tuple[np.ndarray, np.ndarray]:
            """Colours of every shaded pixel, and which of them are wholly on the head."""
            cam = orbit_guide.make_ortho_camera(az, proxy.pitch_deg, proxy.target, proxy.ortho_scale)
            _, tri, bary = orbit_vdtm.rasterize_gbuffer(proxy.V_rest, proxy.F, cam, 96, cull_backface=True)
            ys, xs = np.nonzero(tri >= 0)
            rgb = proxy._shade_vdtm_pixels(
                ys, xs, tri[ys, xs], bary, proxy.F, R_id, np.asarray(cam["v_to_cam"]), 10.0,
                head_sharpness=head_sharpness, lock_body=lock_body,
            )
            on_head = (head_w[proxy.F[tri[ys, xs]]] > 0.99).all(axis=1)
            self.assertGreater(int(on_head.sum()), 8)
            return rgb, on_head

        def head_colours(az: float, head_sharpness: float) -> np.ndarray:
            rgb, on_head = shade(az, head_sharpness)
            return rgb[on_head]

        def paintings_used(rgb: np.ndarray) -> np.ndarray:
            """Per pixel, how far its colour is from the nearest single painting's colour."""
            return np.abs(rgb[:, None, :] - colours[None, :, :]).max(axis=2).min(axis=1)

        for az in (az0, az0 + sign * 0.3 * step, az0 + sign * 0.8 * step):
            locked = head_colours(az, orbit_vdtm.HEAD_SHARPNESS)
            # Every head pixel is one painting's colour, and most of the head is the same painting.
            self.assertLess(float(np.percentile(paintings_used(locked), 90)), 1.0, az)
            nearest = np.abs(locked[:, None, :] - colours[None, :, :]).max(axis=2).argmin(axis=1)
            self.assertGreater(float(np.mean(nearest == np.bincount(nearest).argmax())), 0.8, az)
            mixed = head_colours(az, 0.0)
            self.assertGreater(float(np.median(paintings_used(mixed))), 1.0, az)

        # The body mixes paintings unless it is given the head's rule too.
        az_mid = az0 + sign * 0.3 * step
        rgb, on_head = shade(az_mid, orbit_vdtm.HEAD_SHARPNESS)
        self.assertGreater(float(np.percentile(paintings_used(rgb[~on_head]), 75)), 1.0)
        rgb, on_head = shade(az_mid, orbit_vdtm.HEAD_SHARPNESS, lock_body=True)
        self.assertLess(float(np.percentile(paintings_used(rgb[~on_head]), 75)), 1.0)

        # A painting that cannot show the head loses to one that can, however much nearer it is.
        nearest_view = int(np.argmax(proxy.view_dirs @ np.asarray(
            orbit_guide.make_ortho_camera(az0, proxy.pitch_deg, proxy.target, proxy.ortho_scale)["v_to_cam"])))
        proxy.view_alpha_stack[nearest_view] = 0.0
        blind = head_colours(az0, orbit_vdtm.HEAD_SHARPNESS)
        self.assertGreater(float(np.abs(blind - colours[nearest_view]).max(axis=1).min()), 5.0)
        self.assertLess(float(np.percentile(paintings_used(blind), 90)), 1.0)

    def test_report_on_synthetic_character(self) -> None:
        tpl = load_template("lineup-front")
        with tempfile.TemporaryDirectory() as tmp:
            char_dir = Path(tmp) / "vdtm_hero"
            guide_dir = char_dir / "orbit" / "guide"
            frames_dir = char_dir / "orbit" / "frames"
            vdtm_dir = char_dir / "orbit" / "vdtm"
            frames_dir.mkdir(parents=True)
            vdtm_dir.mkdir(parents=True)
            (vdtm_dir / "proxy.glb").write_bytes(_box_humanoid_glb())
            orbit_guide.build_orbit_guide(
                tpl, guide_dir, size=160, frames=17, pitch_deg=25.0,
                lighting="even", hands="fists", encode_video=False,
            )
            for f in range(17):
                shutil.copy2(guide_dir / "shaded" / f"{f:03d}.png", frames_dir / f"frame_{f + 1:05d}_.png")
            orbit.build_bank(char_dir, guide_dir=guide_dir, step=2)

            strips = Path(tmp) / "strips"
            rep = orbit_vdtm_report.vdtm_quality_report(
                char_dir, pitches=(25.0,), clips=("attack",), sweep_step_deg=15.0,
                clip_substeps=1, res=96, raster_size=96, frames_dir=strips,
            )

            self.assertEqual(rep["name"], "vdtm_hero")
            self.assertEqual(rep["rotation"][0]["steps"], 24)
            for frac in (
                rep["fit"]["paint_cut_off"]["max"],
                rep["coverage"]["unseen_area"],
                rep["rotation"][0]["hard_switch_area"]["max"],
                rep["clips"][0]["no_valid_view"]["max"],
                rep["clips"][0]["no_aligned_view"]["max"],
            ):
                self.assertGreaterEqual(frac, 0.0)
                self.assertLessEqual(frac, 1.0)
            self.assertGreaterEqual(rep["clips"][0]["no_valid_view"]["max"], rep["clips"][0]["no_aligned_view"]["max"])
            self.assertIn(rep["own_view"]["worst_region"], orbit_vdtm_report.REGION_NAMES)
            self.assertEqual(rep["rig"], "humanoid")
            # The synthetic paintings are renders of one mannequin, so they agree with each other.
            self.assertGreater(rep["fit"]["views_agree"]["mean"], 0.9)
            self.assertEqual(rep["fit"]["perforation"]["holes_max"], 0)
            self.assertLess(rep["own_view"]["mae"], 60.0)
            self.assertTrue(all(Path(p).exists() for p in rep["frames"]))

            own_fb = rep["own_view"]["fallback"]
            self.assertGreaterEqual(own_fb["area"], 0.0)
            self.assertLessEqual(own_fb["mean_weight"], 1.0)
            self.assertLessEqual(rep["clips"][0]["baked_fallback"]["max"], 1.0)
            zones = rep["stretch"][0]["zones"]
            self.assertEqual(zones["all"]["share"], 1.0)
            self.assertLessEqual(zones["below_pelvis"]["share"], zones["loose"]["share"])
            self.assertGreaterEqual(zones["all"]["p99"], 1.0)
            self.assertLessEqual(zones["all"]["stretched_max"], 1.0)
            self.assertLess(zones["all"]["flipped_max"], 0.5)

            table = orbit_vdtm_report.format_reports([rep, rep])
            self.assertIn("attack: edges >1.5x", table)
            self.assertIn("vdtm_hero", table.splitlines()[0])
            self.assertIn("attack p25: no valid view max", table)
            json.dumps(rep)


if __name__ == "__main__":
    unittest.main()
