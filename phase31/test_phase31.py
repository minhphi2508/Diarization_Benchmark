"""CPU checks for Phase 3 scoring, pinned preparation, checkpointing and export."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

from common import fingerprint, load, save, sha256
from export_results import export
from metrics import score, summarize
from runner import benchmark, selected_gpu
from worker import canonical_turns, checkpoint, choose_batch, open_candidate, quality, read_checked, run_primary


def row(meeting, split):
    return {"id": meeting, "split": split, "duration": 5.0, "uem": [(0., 5.)],
            "reference": [(0., 3., "A"), (2., 4., "B")], "sources": [{"sha256": "public"}],
            "audio": {"sha256": "public"}, "ami_clipped_words": 0}


def prediction(item):
    turns = [(0., 3., "X"), (2., 4., "Y")]
    return {"regular": turns, "exclusive": None, "quality": quality(item, turns),
            "resources": {"warm_wall_s": .2, "rtf": .04}}


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="notex phase31 ")
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.rows = [row("ES2003a", "dev"), row("ES2004a", "test"), row("ES2004b", "test")]
        save(self.run / "frozen-private.json", {"rows": self.rows})

    def test_overlap_and_independent_jaccard_mapping(self):
        ref = [(0., 9., "A"), (9., 10., "B")]
        hyp = [(0., 5., "X"), (5., 9., "Y"), (9., 10., "X")]
        result = summarize([score(ref, hyp, [(0., 10.)])])
        self.assertAlmostEqual(result["der_pct"], 50.)
        self.assertAlmostEqual(result["jer_pct"], 100 * (2 - 4 / 9 - 1 / 6) / 2)
        item = self.rows[0]
        scores = quality(item, [(0., 3., "X")])
        self.assertGreater(scores["primary"]["der_pct"], scores["no_reference_overlap"]["der_pct"])
        self.assertEqual(scores["primary"]["reference_overlap_s"], 1.)
        self.assertEqual(scores["overlap_detection"]["recall_pct"], 0.)
        self.assertEqual(prediction(item)["quality"]["overlap_detection"]["f1_pct"], 100.)

    def test_validate_and_clip_turns(self):
        turns = canonical_turns([(-1, 1, "a"), (1, 2, "a"), (4, 6, "b")], 5)
        self.assertEqual(turns, [(0, 2, "a"), (4, 5, "b")])
        with self.assertRaisesRegex(ValueError, "Invalid backend"):
            canonical_turns([(float("nan"), 1, "a")], 5)

    def test_stage_lock_and_failure_resume(self):
        folder = self.run / "community"
        boot = Mock()
        fail = Mock(side_effect=[prediction(self.rows[0]), prediction(self.rows[1]), RuntimeError("interrupted")])
        sweep = Mock(return_value={"status": "mock"})
        recipe = lambda: {"batch": 4}
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            run_primary(folder, "abc", self.rows, recipe, boot, fail, sweep)
        self.assertTrue((folder / "final-lock.json").is_file())
        first = folder / "test" / "ES2004a.json"
        digest = sha256(first)
        inference = Mock(side_effect=prediction)
        run_primary(folder, "abc", self.rows, recipe, boot, inference, sweep)
        inference.assert_called_once_with(self.rows[2])
        sweep.assert_called_once()
        self.assertEqual(sha256(first), digest)
        run_primary(folder, "abc", self.rows, recipe, boot, inference, sweep)
        self.assertEqual(boot.call_count, 2)
        inference.assert_called_once()

    def test_checkpoint_tamper_and_context_archive(self):
        folder = self.run / "community"
        identity = open_candidate(folder, {"version": 1})
        item = self.rows[0]
        checkpoint(folder / "dev", item, identity, prediction)
        path = folder / "dev" / f"{item['id']}.json"
        tampered = load(path)
        tampered["value"]["audio_s"] = 1
        save(path, tampered)
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            read_checked(path)
        self.assertNotEqual(open_candidate(folder, {"version": 2}), identity)
        self.assertEqual(len(list((self.run / "archived").glob("community-*"))), 1)

    def test_zip_allowlist_and_partial_status(self):
        folder = self.run / "community"
        run_primary(folder, fingerprint({"run": 1}), self.rows, lambda: {}, lambda: None, prediction,
                    lambda _: {"status": "mock"})
        (self.run / "HF_TOKEN").write_text("hf_dummy_not_a_real_secret", encoding="utf-8")
        status = {"state": "interrupted", "candidates": {"community": {"status": "running"}}}
        export(self.run, status)
        with ZipFile(self.run / "NoteX-Phase31-Handoff.zip") as archive:
            self.assertIsNone(archive.testzip())
            self.assertNotIn("HF_TOKEN", archive.namelist())
            self.assertIn("predictions/community/test/ES2004b.regular.rttm", archive.namelist())
            data = json.loads(archive.read("summary.json"))
        self.assertTrue(data["results"]["community"]["dev"]["complete"])
        self.assertFalse(data["results"]["community"]["test"]["complete"])
        self.assertNotIn("primary", data["results"]["community"]["test"])

    def test_batch_comparison_respects_label_permutations(self):
        item = self.rows[0]
        turns = item["reference"]
        changed = [(a, b, "session-" + label) for a, b, label in turns]
        results = [{"status": "measured", "batch": batch, "regular": pred,
                    "resources": {"rtf": rtf, "sampled_device_peak_bytes": 2**30},
                    "quality": quality(item, pred)}
                   for batch, pred, rtf in [(4, turns, .4), (8, changed, .2), (16, changed[:1], .1)]]
        result = choose_batch(item, results, 80 * 2**30)
        self.assertEqual(result["selection"], 8)

    def test_gpu_mask_selection(self):
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b"}):
            self.assertEqual(selected_gpu("1"), "GPU-b")
            with self.assertRaises(ValueError):
                selected_gpu(None)

    def test_orchestrator_continues_after_candidate_failure(self):
        args = SimpleNamespace(cache=self.run / "cache", community_bundle=None, allow_nc_research=False)
        gpu = {"cpu_threads": 1}
        identity = {"locks": {name: name for name in ("community", "nemotron")}}
        with (patch("runner.prepare"), patch("runner.git_head", return_value="abc"),
              patch("runner.execute", side_effect=[0, 1, 0, 0]) as execute):
            self.assertEqual(benchmark(args, gpu, identity, self.run, self.run, None), 1)
        self.assertEqual(execute.call_count, 4)
        status = load(self.run / "status.json")
        self.assertEqual(status["candidates"]["community"]["status"], "failed")
        self.assertEqual(status["candidates"]["nemotron"]["status"], "complete")
        self.assertEqual(status["candidates"]["suplime"]["status"], "skipped")
        self.assertTrue((self.run / "NoteX-Phase31-Handoff.zip").is_file())

    def test_orchestrator_exports_handled_interruption(self):
        args = SimpleNamespace(cache=self.run / "cache")
        with (patch("runner.prepare", side_effect=KeyboardInterrupt), patch("runner.signal.signal"),
              patch("runner.git_head", return_value="abc")):
            self.assertEqual(benchmark(args, {"cpu_threads": 1}, {}, self.run, self.run, None), 130)
        with ZipFile(self.run / "NoteX-Phase31-Handoff.zip") as archive:
            self.assertEqual(json.loads(archive.read("status.json"))["state"], "interrupted")


if __name__ == "__main__":
    unittest.main()
