"""Rounds of drafts: lineage, Patch's verdicts from the review page, and moving previews."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.request

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))

from puppet_studio import comfy  # noqa: E402
from puppet_studio import generate as gen  # noqa: E402
from puppet_studio.measure import measure_python  # noqa: E402
from puppet_studio.server import create_server  # noqa: E402

HERO = REPO_ROOT / "examples/poselock-trio/hero_sword/source.png"


class FakeComfy:
    """Stands in for a ComfyUI host: each painting is the uploaded start image, and the graphs are kept."""

    def __init__(self, during_run=None):
        self.uploaded: dict[str, bytes] = {}
        self.inits: list[str] = []
        self.denoise: list[float] = []
        self.during_run = during_run

    def upload(self, host, path):
        self.uploaded[Path(path).name + str(len(self.uploaded))] = Path(path).read_bytes()
        name = Path(path).name + str(len(self.uploaded) - 1)
        self.inits.append(str(path))
        return name

    def run(self, host, graph, out, timeout_s=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.uploaded[graph["init"]["inputs"]["image"]])
        self.denoise.append(graph["sample"]["inputs"]["denoise"])
        if self.during_run:
            self.during_run()


class TestRounds(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.char = self.tmp / "ghoul"
        self.fake = FakeComfy()
        self._saved = comfy.upload, comfy.run
        comfy.upload, comfy.run = self.fake.upload, self.fake.run

    def tearDown(self):
        comfy.upload, comfy.run = self._saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def first_round(self, seeds=(1, 2, 3)):
        return gen.generate_character(self.char, "humanoid-armsclear", "retro-dark-fantasy", "a grey ghoul",
                                      list(seeds), "host:1", note="three ghouls")

    def test_a_round_from_a_draft_paints_over_that_draft_and_records_where_it_came_from(self):
        self.first_round()
        record = gen.generate_character(self.char, "humanoid-armsclear", "retro-dark-fantasy", "a grey ghoul, hooded",
                                        [4, 5], "host:1", made_from=2, strength=0.4, note="hood up")
        self.assertTrue(self.fake.inits[-1].endswith("candidates/seed-2.png"), "round 2 starts from draft 2")
        self.assertEqual(self.fake.denoise[-2:], [0.4, 0.4])
        first, second = record["rounds"]
        self.assertEqual((first["round"], first["from"], first["seeds"], first["note"]), (1, None, [1, 2, 3], "three ghouls"))
        self.assertEqual((second["round"], second["from"], second["strength"], second["seeds"]), (2, 2, 0.4, [4, 5]))
        self.assertIn("hooded", second["prompt"])
        self.assertEqual(sorted(record["candidates"], key=int), ["1", "2", "3", "4", "5"])

    def test_a_seed_names_one_draft(self):
        self.first_round()
        with self.assertRaisesRegex(ValueError, "already names a draft"):
            gen.generate_character(self.char, "humanoid-armsclear", "retro-dark-fantasy", "a ghoul", [3], "host:1")
        self.assertEqual(gen.next_seeds(json.loads((self.char / "generation.json").read_text()), 2), [4, 5])

    def test_patch_marks_notes_and_picks_and_the_agent_reads_them_back(self):
        self.first_round()
        gen.review_draft(self.char, 1, mark="bad", note="arms like a scarecrow")
        gen.review_draft(self.char, 3, mark="good", chosen=True)
        gen.note_round(self.char, 1, "keep 3's face, but arms nearer the body")
        summary = gen.drafts_summary(self.char)
        drafts = {d["seed"]: d for d in summary["rounds"][0]["drafts"]}
        self.assertEqual((drafts[1]["mark"], drafts[1]["note"]), ("bad", "arms like a scarecrow"))
        self.assertTrue(drafts[3]["chosen"])
        self.assertEqual(summary["chosen"], 3)
        self.assertEqual(summary["rounds"][0]["review_note"], "keep 3's face, but arms nearer the body")

        gen.review_draft(self.char, 2, chosen=True)  # one pick per round
        self.assertEqual(gen.drafts_summary(self.char)["chosen"], 2)
        gen.review_draft(self.char, 1, mark="")  # clearing a mark
        self.assertIsNone(gen.drafts_summary(self.char)["rounds"][0]["drafts"][0]["mark"])
        with self.assertRaisesRegex(ValueError, "good, maybe, bad"):
            gen.review_draft(self.char, 1, mark="meh")

    def test_verdicts_saved_at_the_same_moment_all_stay(self):
        # A note saved as the box loses focus and a mark clicked elsewhere arrive together.
        self.first_round(seeds=range(1, 13))
        threads = [threading.Thread(target=gen.review_draft, args=(self.char, seed), kwargs={"note": f"note {seed}", "mark": "maybe"})
                   for seed in range(1, 13)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        drafts = gen.drafts_summary(self.char)["rounds"][0]["drafts"]
        self.assertEqual([d["note"] for d in drafts], [f"note {seed}" for seed in range(1, 13)])

    def test_a_round_closes_without_a_pick_and_a_pick_opens_it_again(self):
        self.first_round()
        gen.note_round(self.char, 1, "none of these: arms both visible")
        gen.close_round(self.char, 1)
        summary = gen.drafts_summary(self.char)
        self.assertTrue(summary["rounds"][0]["closed"])
        self.assertTrue(summary["settled"], "nothing waits on Patch")
        self.assertIsNone(summary["chosen"], "a closed round has nothing to follow")
        gen.review_draft(self.char, 2, chosen=True)
        self.assertFalse(gen.drafts_summary(self.char)["rounds"][0]["closed"])
        with self.assertRaisesRegex(ValueError, "has a pick"):
            gen.close_round(self.char, 1)
        gen.note_round(self.char, 1, "")
        self.assertEqual(gen.drafts_summary(self.char)["rounds"][0]["review_note"], "")

    def test_the_newest_round_with_a_pick_is_the_one_followed(self):
        self.first_round()
        gen.review_draft(self.char, 2, chosen=True)
        gen.generate_character(self.char, "humanoid-armsclear", "retro-dark-fantasy", "a ghoul", [4, 5], "host:1", made_from=2, strength=0.5)
        self.assertEqual(gen.drafts_summary(self.char)["chosen"], 2, "round 2 has no pick yet: round 1's still stands")
        gen.review_draft(self.char, 5, chosen=True)
        self.assertEqual(gen.drafts_summary(self.char)["chosen"], 5)

    def test_a_verdict_given_while_a_round_paints_is_kept(self):
        self.first_round()
        self.fake.during_run = lambda: gen.review_draft(self.char, 1, mark="good")
        gen.generate_character(self.char, "humanoid-armsclear", "retro-dark-fantasy", "a ghoul", [4], "host:1", made_from=1, strength=0.5)
        self.assertEqual(gen.drafts_summary(self.char)["rounds"][0]["drafts"][0]["mark"], "good")

    def test_a_repaint_replays_the_rounds_in_order(self):
        self.first_round()
        gen.generate_character(self.char, "humanoid-armsclear", "retro-dark-fantasy", "a ghoul", [4], "host:1", made_from=2, strength=0.4)
        record = json.loads((self.char / "generation.json").read_text())
        record["picked"] = {"seed": 4, "weapon_seed": None}
        (self.char / "generation.json").write_text(json.dumps(record))
        gen.prune_candidates(self.char)
        self.assertFalse((self.char / "candidates" / "seed-2.png").exists())

        self.fake.inits.clear()
        again = gen.regenerate_from_record(self.char, "host:1")
        self.assertEqual(sorted(again["candidates"], key=int), ["1", "2", "3", "4"])
        self.assertTrue(self.fake.inits[0].endswith("mannequin.png"))
        self.assertTrue(self.fake.inits[1].endswith("candidates/seed-2.png"), "round 2 is painted over the repainted draft 2")
        self.assertEqual(len(again["rounds"]), 2)

    def test_a_record_from_before_rounds_reads_as_one_round(self):
        record = {"subject": "a bone guard", "candidates": {"9103": "candidates/seed-9103.png"}, "pruned": {"figure": [9101, 9102]}}
        (only,) = gen.rounds(record)
        self.assertEqual((only["round"], only["from"], only["seeds"]), (1, None, [9101, 9102, 9103]))
        self.assertEqual(gen.next_seeds(record, 1), [9104])


class TestReviewPage(unittest.TestCase):
    def setUp(self):
        self.ws = Path(tempfile.mkdtemp())
        self.fake = FakeComfy()
        self._saved = comfy.upload, comfy.run
        comfy.upload, comfy.run = self.fake.upload, self.fake.run
        for name in ("ghoul", "imp"):
            gen.generate_character(self.ws / name, "humanoid-armsclear", "retro-dark-fantasy", f"a {name}", [1, 2], "host:1")
        gen.review_draft(self.ws / "imp", 1, chosen=True)
        self.server = create_server(self.ws, port=0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        comfy.upload, comfy.run = self._saved
        shutil.rmtree(self.ws, ignore_errors=True)

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            return json.loads(urllib.request.urlopen(req).read())
        except urllib.error.HTTPError as err:
            return json.loads(err.read())

    def test_drafts_waiting_for_a_pick_come_first_and_verdicts_are_saved(self):
        listing = json.loads(urllib.request.urlopen(self.base + "/api/drafts").read())
        self.assertEqual([c["id"] for c in listing["characters"]], ["ghoul", "imp"])
        image = listing["characters"][0]["rounds"][0]["drafts"][0]["image"]
        self.assertEqual(urllib.request.urlopen(f"{self.base}/media/ghoul/{image}").status, 200)

        self.assertTrue(self.post("/api/characters/ghoul/draft", {"seed": 2, "mark": "good", "note": "this one", "chosen": True})["ok"])
        self.assertTrue(self.post("/api/characters/ghoul/round-note", {"round": 1, "note": "more teeth"})["ok"])
        summary = gen.drafts_summary(self.ws / "ghoul")
        self.assertEqual(summary["chosen"], 2)
        self.assertEqual(summary["rounds"][0]["review_note"], "more teeth")

    def test_a_round_closes_from_the_page(self):
        self.assertTrue(self.post("/api/characters/ghoul/round-close", {"round": 1})["review"]["closed"])
        listing = json.loads(urllib.request.urlopen(self.base + "/api/drafts").read())
        ghoul = next(c for c in listing["characters"] if c["id"] == "ghoul")
        self.assertTrue(ghoul["settled"])
        self.assertNotIn("closed", self.post("/api/characters/ghoul/round-close", {"round": 1, "closed": False})["review"])

    def test_bad_verdicts_say_what_is_wrong(self):
        self.assertIn("good, maybe, bad", self.post("/api/characters/ghoul/draft", {"seed": 2, "mark": "meh"})["error"])
        self.assertIn("No draft with seed 9", self.post("/api/characters/ghoul/draft", {"seed": 9, "mark": "good"})["error"])
        self.assertIn("has no drafts", self.post("/api/characters/nobody/draft", {"seed": 1})["error"])


@unittest.skipUnless(measure_python().exists(), "needs `puppet-studio setup-measure`")
class TestPreview(unittest.TestCase):
    def test_a_draft_is_rigged_roughly_and_kept_as_a_moving_preview(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            char = tmp / "hero"
            fake = FakeComfy()
            saved = comfy.upload, comfy.run
            comfy.upload, comfy.run = fake.upload, fake.run
            try:
                gen.generate_character(char, "humanoid-armsclear", "retro-dark-fantasy", "a hero", [1], "host:1")
            finally:
                comfy.upload, comfy.run = saved
            shutil.copy(HERO, char / "candidates" / "seed-1.png")  # a real painting in place of the stub's mannequin

            audits = gen.preview_drafts(char)
            self.assertIn(audits["1"]["status"], ("ok", "warn"))
            preview = Image.open(char / gen.PREVIEW_DIR / "seed-1.webp")
            self.assertGreater(preview.n_frames, 10)
            self.assertEqual(preview.height, gen.PREVIEW_HEIGHT)
            self.assertFalse((char / "character.json").exists(), "the character folder is not built by a preview")
            self.assertEqual(gen.drafts_summary(char)["rounds"][0]["drafts"][0]["audit"], audits["1"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
