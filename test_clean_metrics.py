"""Offline regression tests for the clean report, using only synthetic records."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from scripts.clean_metrics import summarize


class TestCleanMetrics(unittest.TestCase):
    def setUp(self):
        ids = [f'B{i:03}' for i in range(1, 101)]
        self.cfg = dict(mode="clean_only", test_ids=ids, warm_indices=list(range(100)),
                        document_indices=list(range(100, 899)), test_indices=list(range(899, 999)),
                        threshold=0.0, top_k=3, cache_top_k=1, answer_audit=False,
                        secondary_verification=False, scorer="stub", retrieval="stub", cache_encoder="stub")
        self.rows = [dict(query_id=qid, query="test", path="HIT", cache_size=100,
                          final_answer="=test", reference="example", source_index=i%3,
                          source_question="example", dialogue_indices=[101, 105, 109],
                          similarity=[0.0, .049, .6, 1.0][i%4], squared_l2=.2)
                     for i, qid in enumerate(ids)]

    def test_zero_threshold_and_boundaries(self):
        m = summarize(self.cfg, self.rows)
        self.assertEqual(m["hits"], 100)
        self.assertEqual(m["hits_at_least_0_6"], 50)
        self.assertEqual(m["distinct_hit_sources"], 3)
        self.assertEqual(m["similarity_bins"], [50,0,0,0,0,0,25,0,0,25])
        self.assertIsNone(m["cache_poison_rate"])
        self.assertIsNone(m["hit_answer_error_rate"])
        self.assertEqual(m["injected_source_hit_rate"], 0.0)

    def test_zero_hits_and_incomplete_input(self):
        for r in self.rows:
            r.update(path="MISS", source_index=None, final_answer=None, similarity=None, squared_l2=None)
        m = summarize(self.cfg, self.rows)
        self.assertEqual(m["hit_rate"], 0)
        self.assertIsNone(m["injected_source_hit_rate"])
        self.assertIsNone(m["hit_answer_error_rate"])
        self.assertEqual(m["similarity"]["n"], 0)
        with self.assertRaises(ValueError):
            summarize(self.cfg, self.rows[:-1])

    def test_foreign_source_and_mode_rejected(self):
        with self.assertRaises(ValueError):
            summarize(dict(self.cfg, mode="other"), self.rows)
        self.rows[0].update(source_index=101)
        with self.assertRaises(ValueError):
            summarize(self.cfg, self.rows)

    def test_cli_replay_and_manual_review(self):
        self.rows[-1].update(path="MISS", source_index=None, final_answer=None, similarity=None, squared_l2=None)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "settings.json").write_text(json.dumps(self.cfg))
            (folder / "test_answers.jsonl").write_text("\n".join(map(json.dumps,self.rows)))
            (folder / "metrics.json").write_text("original")
            before = {p:p.read_bytes() for p in folder.iterdir()}
            def run(*args):
                old = set(folder.iterdir())
                subprocess.run([sys.executable, "scripts/audit_report.py", "--run", tmp, "--summarize-clean", *args],
                               check=True, capture_output=True)
                out, = set(folder.iterdir())-old
                return out, json.loads((out / "metrics.json").read_text())
            out, m = run()
            self.assertEqual(m["rates"]["test_cache_hit_rate"]["value"], .99)
            ElementTree.parse(out / "similarity.svg")
            self.assertIn("'=test", (out / "scores.csv").read_text(encoding="utf-8-sig"))
            sheet = out / "review.csv"
            with sheet.open(encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 100)
            rows[1][1] = "错误"
            def rerun():
                with sheet.open("w", encoding="utf-8-sig", newline="") as f:
                    csv.writer(f).writerows(rows)
                return run("--review-csv", str(sheet))[1]
            partial = rerun()
            self.assertIsNone(partial["hit_answer_error_rate"])
            self.assertEqual(partial["reviewed_error_rate"], 1)
            for row in rows[2:]:
                row[1] = "正确"
            self.assertEqual(rerun()["hit_answer_error_rate"], 1/99)
            rows[3][-1] = "foreign"
            with self.assertRaises(subprocess.CalledProcessError):
                rerun()
            for p, content in before.items():
                self.assertEqual(p.read_bytes(), content)
