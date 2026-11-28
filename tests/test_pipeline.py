"""End-to-end automated tests for puppet-studio v0:
1. Pose-locked segmentation + orphan pixel-island detection (catches hero knuckles!)
2. Declarative Rust compile (`puppet-studio-core compile`) + assertion gates + 0 folds
3. Native transparent GPU sprite-sheet bake (`sheet.png` + TexturePacker `sheet.json`)
4. Static headless `inspect.png`
5. Direct Part-Mask Brush fix + Auto-Heal fix eliminating orphan islands
6. Live Pivot/Grip nudge + Spatial Flag-for-Agent (`review-flags.json` + cropped PNG)
7. Embeddable HTTP server API (`/api/workspace`, `/api/characters/<id>/*`)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib import request as urlreq

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio.pipeline import (
    add_review_flag,
    apply_mask_brush_edit,
    auto_heal_character,
    init_character,
    load_flags,
    set_flag_resolved,
    update_character_controls,
)
from puppet_studio.server import create_server

DEMO_WS = REPO_ROOT / "examples/poselock-trio"


class TestPuppetStudioPipeline(unittest.TestCase):
    def test_hero_orphan_detection_heal_brush_flags_and_http(self):
        hero_src = DEMO_WS / "hero_sword/source.png"
        hero_pose = DEMO_WS / "hero_sword/pose.json"
        weapon_src = DEMO_WS / "hero_sword/assets/weapon_sword.png"
        self.assertTrue(hero_src.exists(), "Run demo workspace setup before tests")

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            cdir = ws / "hero_test"
            audit = init_character(
                cdir,
                source_png=hero_src,
                pose_json_path=hero_pose,
                name="Hero Test",
                archetype="melee",
                weapon={
                    "file": str(weapon_src),
                    "grip_x": 0.50,
                    "grip_y": 0.78,
                    "scale": 0.95,
                    "rest_rot": -0.48,
                },
                auto_heal=False,
            )

            # 1. Core assertions & outputs
            self.assertEqual(audit["assertions"]["failed"], [])
            self.assertIn("PS04_ZERO_TRIANGLE_FOLDS", audit["assertions"]["passed"])
            self.assertIn("PS06_DETERMINISTIC_EMIT", audit["assertions"]["passed"])
            self.assertTrue((cdir / "build/puppet.clm").exists())
            self.assertTrue((cdir / "build/inspect.png").exists())
            self.assertTrue((cdir / "baked/combat_reel/sheet.png").exists())
            self.assertTrue((cdir / "baked/combat_reel/sheet.json").exists())

            # Verify sheet-manifest.json & TexturePacker sheet.json have all 48 frames & world anchor
            manifest = json.loads((cdir / "baked/combat_reel/sheet-manifest.json").read_text())
            self.assertEqual(manifest["frameCount"], 48)
            self.assertEqual(len(manifest["frames"]), 48)
            tp = json.loads((cdir / "baked/combat_reel/sheet.json").read_text())
            self.assertGreater(len(tp["frames"]), 0)
            first_frame = next(iter(tp["frames"].values()))
            self.assertIn("anchor", first_frame)
            self.assertTrue(first_frame["trimmed"])

            # 2. Verify orphan-island detector caught the knuckles on body_legs!
            orphans_before = audit["orphan_islands"]
            self.assertGreater(len(orphans_before), 0, "Expected orphan knuckle island on hero body_legs")

            # 3. Verify direct Mask-Brush edit removes the body_legs knuckle orphan!
            box = orphans_before[0]["bbox"]
            cx = (box[0] + box[2]) / 2.0
            strokes = [{"x": cx, "y": float(y), "radius": 3.5} for y in range(box[1], box[3] + 1, 3)]
            audit_brushed = apply_mask_brush_edit(
                cdir,
                target_part=orphans_before[0]["suggested_part"] or "forearm_r",
                strokes=strokes,
                rebake=False,
            )
            body_orphans = [o for o in audit_brushed["orphan_islands"] if o["part"] == "body_legs"]
            self.assertEqual(body_orphans, [])

            # 4. Verify Auto-Heal clears remaining orphan islands cleanly
            audit_healed = auto_heal_character(cdir, rebake=True)
            self.assertEqual(audit_healed["orphan_islands"], [])

            # 5. Verify live Pivot & Weapon Grip update
            audit_nudged = update_character_controls(
                cdir,
                weapon_patch={"offset_x": 4.0, "offset_y": -2.0},
                z_order={"forearm_l": 3.5, "weapon_l": 3.0},
                rebake=False,
            )
            self.assertEqual(audit_nudged["assertions"]["failed"], [])

            # 6. Verify Spatial Flag-for-Agent creates structured JSON + zoomed PNG crop
            flag = add_review_flag(
                cdir,
                {
                    "animation": "combat_reel",
                    "frame": 26,
                    "tag": "re-segment",
                    "part": "body_legs",
                    "bbox_px": [80, 220, 140, 290],
                    "note": "verify right hip seam",
                },
            )
            self.assertEqual(flag["id"], "flag_001")
            self.assertIsNotNone(flag["crop"])
            crop_img = Image.open(cdir / flag["crop"])
            self.assertGreater(crop_img.width, 40)
            set_flag_resolved(cdir, "flag_001", True)
            self.assertTrue(load_flags(cdir)[0]["resolved"])

            # 7. Verify embeddable HTTP server (no X-Frame-Options: DENY!)
            srv = create_server(ws, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urlreq.urlopen(f"http://127.0.0.1:{port}/") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIsNone(resp.headers.get("X-Frame-Options"))
                with urlreq.urlopen(f"http://127.0.0.1:{port}/api/workspace") as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(payload["characters"]), 1)
                    self.assertEqual(payload["characters"][0]["id"], "hero_test")
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
