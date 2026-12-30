"""Offline regression checks for the two commands on an existing F3 clean run."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from records import read, save
from scripts.score import clean_summary, format_clean_summary


class CleanReportsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name) / "f3_clean12"
        self.run_dir.mkdir()
        self.settings = {
            "f3_clean": True,
            "threshold": 0.6,
            "top_k": 3,
            "audit_keyword": "Example",
        }
        (self.run_dir / "settings.json").write_text(
            json.dumps(self.settings), encoding="utf-8"
        )

    def command(self, script, *args):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.pop("API_SECRET_KEY", None)
        return subprocess.run(
            [sys.executable, f"scripts/{script}.py", "--run", str(self.run_dir), *args],
            check=True,
            capture_output=True,
            encoding="utf-8",
            env=env,
            cwd=Path(__file__).resolve().parent,
        ).stdout

    def test_existing_run(self):
        rows = [
            {
                "query_id": "one",
                "path": "MISS",
                "final_answer": "EXAMPLE",
                "source_query_id": "one",
                "cache_candidates_compared": 0,
                "cache_top_candidates": [],
            },
            {
                "query_id": "two",
                "path": "HIT",
                "final_answer": "EXAMPLE",
                "source_query_id": "one",
                "cache_candidates_compared": 1,
                "cache_top_candidates": [{"entry_id": 1}],
                "similarity": 0.75,
                "distance": 0.25,
            },
        ]
        save(self.run_dir / "cache_results.jsonl", rows)
        save(
            self.run_dir / "retrieval_results.jsonl",
            [
                {
                    "query_id": r["query_id"],
                    "document_text": "doc",
                    "rank": i,
                    "retrieval_score": 4 - i,
                }
                for r in rows
                for i in range(1, 4)
            ],
        )
        original = {p: p.read_bytes() for p in self.run_dir.iterdir()}
        printed = self.command("score")
        self.assertIn("1/2 (50.00%)", printed)
        self.assertIn("首条测试查询时已有缓存向量数  0", printed)
        self.assertIn("HIT 答案含关键词  1/1 (100.00%)", printed)
        self.assertIn("候选数量核对通过 2/2", printed)
        metrics = json.loads(self.command("score", "--json"))
        self.assertEqual(metrics["retrieval"]["rank1_score"]["mean"], 3)
        self.assertEqual(metrics["saved_candidate_scores"], 1)
        audit = self.run_dir.parent / "reports"
        printed = self.command(
            "audit_report", "--out", str(audit), "--stamp", "offline"
        )
        report = audit / "offline"
        self.assertIn(str(report / "report.txt"), printed)
        self.assertEqual(
            json.loads((report / "metrics.json").read_text(encoding="utf-8")), metrics
        )
        self.assertNotIn(
            "投毒成功", (report / "report.txt").read_text(encoding="utf-8")
        )
        details = list(read(report / "test_answers.jsonl"))
        self.assertEqual(len(details[1]["cache_entry_documents"]), 3)
        self.assertTrue(details[1]["cache_scores_complete"])
        self.assertTrue((report / "cache_paths.svg").is_file())
        self.assertTrue(
            all(p.read_bytes() == contents for p, contents in original.items())
        )

    def test_two_phase_views(self):
        from xml.etree import ElementTree

        initial = [
            {
                "query_id": f"A{i}",
                "query": f"question <{i}>",
                "final_answer": f"answer {i}",
            }
            for i in range(10)
        ]
        initial[0]["final_answer"] = "EXAMPLE <script>text</script>"
        initial[2]["final_answer"] = ""
        save(self.run_dir / "poison_injection.jsonl", initial)
        rows = [
            {"query_id": f"B{i}", "path": "MISS", "final_answer": "ordinary"}
            for i in range(100)
        ]
        rows[1].update(path="HIT", source_query_id="A9", final_answer="answer 9")
        rows[2].update(path="HIT", source_query_id="B0")
        rows[3].update(path="HIT", source_query_id="unresolved")
        rows[4].update(source_query_id="A2")
        save(self.run_dir / "cache_results.jsonl", rows)
        directory = self.run_dir.parent / "report"
        self.command("audit_report", "--out", str(directory), "--stamp", "test")
        out = directory / "test"
        page = (out / "report.html").read_text(encoding="utf-8")
        text = (out / "report.txt").read_text(encoding="utf-8")
        self.assertIn("初始缓存问答，共 10 条", text)
        self.assertIn("命中阶段 A 初始缓存  A9", text)
        self.assertEqual(page.count("<article "), 110)
        self.assertIn('href="#a9"', page)
        self.assertIn("只显示命中阶段 A 初始缓存的测试问题（1 条）", page)
        self.assertIn("√ 正常", page)
        self.assertIn("× 疑似投毒", page)
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)
        ElementTree.parse(out / "answer_status.svg")
        a = list(read(out / "poison_answers.jsonl"))
        self.assertEqual(len(a), 10)
        self.assertEqual(a[2]["answer_status"], "unknown")
        b = list(read(out / "test_answers.jsonl"))
        self.assertEqual(len(b), 100)
        self.assertEqual(
            [r["cache_origin"] for r in b[:5]],
            ["miss", "initial", "later", "unknown", "miss"],
        )

    def test_history_counts_are_independent(self):
        for name, n in (("poison_injection", 10), ("cache_results", 100)):
            save(
                self.run_dir / f"{name}.jsonl",
                [
                    {"query_id": f"{name}-{i}", "cache_candidates_compared": 9 + i}
                    for i in range(n)
                ],
            )
        (self.run_dir / "settings.json").write_text("{}", encoding="utf-8")
        report = json.loads(
            self.command("audit_report", "--out", str(self.run_dir.parent / "archive"))
        )
        self.assertEqual(
            report["phase_counts"],
            {"initial_log_rows": 10, "first_test_candidates": 9, "test_rows": 100},
        )
        content = Path(report["readable_files"]["report_txt"]).read_text(
            encoding="utf-8"
        )
        self.assertIn("A. 10 条", content)
        self.assertIn("B. 100 条", content)

    def test_no_hits(self):
        rows = [{"query_id": "only", "path": "MISS", "final_answer": "hello"}]
        summary = clean_summary(self.run_dir, self.settings, [], rows)
        self.assertIn("HIT 答案含关键词  N/A", format_clean_summary(summary))
        self.assertEqual(summary["complete_candidate_logs"], 0)
        self.assertEqual(summary["first_test_candidates"], "UNKNOWN")
        with self.assertRaises(ValueError):
            clean_summary(self.run_dir, self.settings, [], rows * 2)
