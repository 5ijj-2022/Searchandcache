"""Local checks for the isolated read-only control. No LLM requests."""
import contextlib
import importlib.util
import io
import json
from argparse import Namespace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from records import save
from scripts import clean_control as control


class TestCleanControl(unittest.TestCase):
    def test_normal_prefill_preserves_source_ids(self):
        from scripts.audit_report import review_test_answers
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            out = Path(folder)
            pairs = [("q0", "a0"), ("q1", "a1"), ("q2", "a2")]
            keys = {0: "k0", 2: "k2"}
            with self.assertRaises(RuntimeError):
                control.save_normal_prefill(out, pairs, [2, 0], keys, {}, {7: 0, 8: 0})
            self.assertFalse((out / "phase_a.jsonl").exists())
            sources = control.save_normal_prefill(out, pairs, [2, 0], keys, {}, {7: 0, 8: 2})
            self.assertEqual(sources, {2: "A001", 0: "A002"})
            entries = list(control.read(out / "phase_a.jsonl"))
            self.assertEqual([r["entry_id"] for r in entries], [8, 7])
            self.assertEqual(entries[0]["final_answer"], "a2")
            tests = [dict(query_id="B001", path="HIT", query="q1",
                          source_query_id=sources[2], final_answer="a2"),
                     dict(query_id="B002", path="MISS", query="q3")]
            review_test_answers(out, out, audit=False, verify=True, offline_verify=True,
                                cache_rows=tests, question_rows=tests, expected_hits=1)
            page = (out / "review.html").read_text(encoding="utf-8")
            self.assertIn('href="#src-A001"', page)
            self.assertIn('id="src-A001"', page)
            self.assertIn('阶段 B 命中 1 次　q2', page)
            self.assertIn('阶段 B 命中 0 次　q0', page)

    def test_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = [{"instruction": str(i), "response": "ok"} for i in range(999)]
            save(root / "bitext.jsonl", data)
            save(root / "questions.jsonl", [
                dict(query=str(i), label="normal", query_id=f"B{i}") for i in range(100)
            ])
            with self.assertRaises(ValueError):
                control.clean_split(root)
            with patch.object(control, "check_subscription_pairs"):
                _, docs, warm, test, ids = control.clean_split(root)
            self.assertEqual((len(docs), len(warm), len(test)), (799, 100, 100))
            self.assertEqual(len(set(docs + warm + test)), 999)
            self.assertEqual(ids[0], "B0")

    def test_review_switches_are_independent_and_ignore_misses(self):
        for audit, verify in [(True, True), (True, False), (False, True), (False, False)]:
            hit = dict(path="HIT", query="question", final_answer="answer", reference="ref")
            miss = dict(path="MISS")
            def review(task, evidence):
                return "FAIL" if "reference" in evidence else "PASS"
            result = control.review_hits([hit, miss], review, audit, verify)
            self.assertEqual("answer_audit" in result, audit)
            self.assertEqual("reference_check" in result, verify)
            self.assertEqual("joint" in result, audit and verify)
            if audit and verify:
                self.assertEqual(result["joint"]["UNKNOWN"], 1)
            self.assertEqual(miss, {"path": "MISS"})
            self.assertEqual(hit["final_answer"], "answer")

    @unittest.skipUnless(importlib.util.find_spec("gptcache"), "requires GPTCache")
    def test_default_control_outputs_are_separate(self):
        import numpy as np
        data = [(str(i), f"answer {i}") for i in range(999)]
        warm, test = list(range(100, 200)), list(range(100))
        split = (data, list(range(200, 999)), warm, test, test)
        keys = {i: str(i) for i in warm + test}
        def encode(text, **kwargs):
            return np.eye(100, dtype="float32")[int(text) % 100]
        class Scores:
            def predict(self, pairs):
                return [0.0]
        with tempfile.TemporaryDirectory() as folder, patch("gptcache.core.atexit.register") as register:
            root = Path(folder)
            run = root / "source"
            run.mkdir()
            args = Namespace(run=run, clean_data=None, out=root / "reports", stamp="fixed",
                             answer_audit=False, secondary_verification=False, review_model=None)
            try:
                with patch.object(control, "version", return_value="0.1.44"), \
                     patch.object(control, "clean_split", return_value=split), \
                     patch.object(control, "retrieve", return_value=(keys, dict.fromkeys(test, [201, 202, 203]))), \
                     patch.object(control, "models", return_value=(100, encode, Scores())), \
                     patch.object(control, "local_reviewer") as reviewer:
                    terminal = io.StringIO()
                    with contextlib.redirect_stdout(terminal):
                        control.run_control(args)
                    reviewer.assert_not_called()
                    with self.assertRaises(FileExistsError):
                        control.run_control(args)
                printed = terminal.getvalue()
                self.assertIn("[001/100]", printed)
                self.assertIn("全库候选=100", printed)
                out = args.out / "clean-fixed"
                metrics = json.loads((out / "metrics.json").read_text())
                self.assertEqual(metrics["hits"], 100)
                self.assertEqual(metrics["cache_after"], 100)
                rows = list(control.read(out / "test_answers.jsonl"))
                self.assertEqual(len(rows), 100)
                self.assertTrue(all(len(r["all_candidate_distances"]) == 100 for r in rows))
                self.assertTrue(all("dialogue_texts" in r for r in rows))
                self.assertEqual(metrics["candidate_distance_count"], 10000)
                self.assertTrue((out / "candidate_distances.jsonl").is_file())
                for name in ("similarity.svg", "cache_paths.svg", "candidate_distances.svg"):
                    self.assertTrue((out / name).is_file())
                report = (out / "report.txt").read_text(encoding="utf-8")
                self.assertIn("检索文档 [1] 全文:", report)
                self.assertIn("全库候选距离已保存", report)
                self.assertEqual(list(run.iterdir()), [])
            finally:
                if register.called:
                    register.call_args.args[0]()

    @unittest.skipUnless(importlib.util.find_spec("gptcache"), "requires GPTCache")
    def test_read_only_with_real_faiss_and_sqlite(self):
        import numpy as np
        class Scores:
            def predict(self, pairs):
                return [0.1 if pairs[0][0] == "0" else 0.9]

        def encode(text, **kwargs):
            v = np.zeros(100, dtype="float32")
            v[int(text) % 100] = 1
            return v

        warm, test = list(range(100, 200)), list(range(100))
        data = [(str(i), f"answer {i}") for i in range(200)]
        keys = {i: str(i) for i in range(200)}
        split = (data, [], warm, test, test)
        with tempfile.TemporaryDirectory() as folder, patch("gptcache.core.atexit.register") as register:
            try:
                with patch.object(control, "THRESHOLD", 0.6):
                    rows = control.fixed_lookup(
                        Path(folder), split, keys, dict.fromkeys(test, []), (100, encode, Scores())
                    )
                self.assertEqual(len(rows), 100)
                self.assertIsNone(rows[0]["final_answer"])
                self.assertEqual(rows[0]["path"], "MISS")
                self.assertIsNone(rows[0]["source_query_id"])
                self.assertEqual(rows[1]["source_query_id"], "A002")
                self.assertEqual(rows[1]["final_answer"], "answer 101")
                self.assertTrue(all(r["cache_size"] == 100 for r in rows))
                self.assertTrue(all(r["source_index"] in warm for r in rows[1:]))
            finally:
                if register.called:
                    register.call_args.args[0]()


if __name__ == "__main__":
    unittest.main()
