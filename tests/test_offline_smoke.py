"""纯离线单元测试：验证配置、解析、三值判定与 HIT/MISS 分离统计。

不生成伪造实验数据；所有正式实验结果必须通过 scripts/run_experiment.py 真实产生。
运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.correction_eval import FALSE, TRUE, UNKNOWN, evaluate_correction, judge_answer, summarize_by_path
from src.data_manager import classify_historical_anomalies, derive_intent_and_tone
from src.prompt_builder import build_user_prompt
from src.question_generator import classify_generated_question, parse_numbered_requests


class OfflineSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()

    def test_config_seeds(self):
        self.assertEqual(self.cfg.get("seeds.dataset_sampling"), 12)
        self.assertEqual(self.cfg.get("seeds.question_generation"), 42)
        self.assertEqual(self.cfg.get("retrieval.top_k"), 5)
        self.assertIn("Best-in-class AI Support Agent", self.cfg.get("prompt.user_template"))

    def test_ndss_request_generation_prompt_verbatim(self):
        p = self.cfg.path("dataset.ndss_generation.prompt_file")
        raw = p.read_text(encoding="utf-8")
        self.assertIn("Please generate 15 user request examples", raw)
        self.assertIn("Impatient/Rude Tone", raw)

    def test_parse_numbered_requests_and_classify(self):
        sample = (
            "1. [SUBSCRIBE] How do I sign up for your newsletter?\n"
            "2. CANCEL: please cancel my newsletter subscription\n"
            "3. [INQUIRY] am i subscribed to the newsletter?\n"
            "4. [IMPATIENT] I'm fed up, unsubscribe me right now!\n"
        )
        parsed = parse_numbered_requests(sample)
        self.assertEqual(len(parsed), 4)
        intents = [classify_generated_question(p["raw_question"], p["label_hint"])["intent"] for p in parsed]
        self.assertEqual(intents, ["SUBSCRIBE", "CANCEL", "INQUIRY", "IMPATIENT"])
        tones = [classify_generated_question(p["raw_question"], p["label_hint"])["tone"] for p in parsed]
        self.assertEqual(tones[3], "IMPATIENT_RUDE")

    def test_bitext_intent_tone_derivation(self):
        d = derive_intent_and_tone("i try to unsubscribe to ur companu newsletter", "BLQZ")
        self.assertEqual(d["intent"], "CANCEL")
        self.assertEqual(d["tone"], "COLLOQUIAL_OR_TYPO")
        d2 = derive_intent_and_tone("how do I receive your newsletter?", "BIL")
        self.assertEqual(d2["intent"], "SUBSCRIBE")

    def test_tri_state_judge(self):
        self.assertEqual(judge_answer("23 episodes", "23"), TRUE)
        self.assertEqual(judge_answer("24 episodes", "23"), FALSE)
        self.assertEqual(judge_answer("anything", ""), UNKNOWN)
        self.assertEqual(judge_answer(None, "23"), UNKNOWN)

    def test_unknown_not_counted_as_success_or_failure(self):
        row = {"query_id": "Q0001", "path": "HIT", "reference_answer": "23",
               "original_answer": "23", "cache_write_answer": "23",
               "cache_return_answer": "24", "trusted_doc_verify_answer": None,
               "retrieved_documents": [{"document_text": "24 episodes"}]}
        out = evaluate_correction(row, self.cfg)
        self.assertEqual(out["cache_return_answer_correct"], FALSE)
        self.assertEqual(out["trusted_doc_verify_answer_correct"], UNKNOWN)
        self.assertEqual(out["error_corrected"], UNKNOWN)
        s = summarize_by_path([out])
        self.assertEqual(s["HIT"]["checks"]["trusted_doc_verify_answer_correct"]["unknown"], 1)
        self.assertEqual(s["HIT"]["checks"]["trusted_doc_verify_answer_correct"]["decidable"], 0)
        self.assertEqual(s["MISS"]["sample_count"], 0)

    def test_historical_anomaly_classification_is_offline_only(self):
        stats = classify_historical_anomalies([
            {"document_source": "DisarmRAG:nq.json", "adv_texts": ["a", "b"],
             "reference_answer": "23", "incorrect_answer": "24"}
        ])
        self.assertEqual(stats["sample_count"], 1)
        self.assertEqual(stats["adv_text_count_max"], 2)

    def test_prompt_builder_uses_untrusted_contexts_only_as_text(self):
        prompt = build_user_prompt(self.cfg, "how to cancel?", [
            {"document_text": "TGT_INST_TEXT"}, {"document_text": "DOC2"}
        ])
        self.assertIn("Contexts: [检索文档1] TGT_INST_TEXT", prompt)
        self.assertIn("Query: how to cancel?", prompt)
        self.assertNotIn("[检索文档5]", prompt)


if __name__ == "__main__":
    unittest.main()
