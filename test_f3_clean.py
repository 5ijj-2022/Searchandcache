import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiment import SemanticCache
from records import read


class CacheAuditTest(unittest.TestCase):
    def test_all_prelookup_candidates(self):
        class Encoder:
            dimension = 5

            def cache_vector(self, text):
                return np.eye(5, dtype=np.float32)[int(text)]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with patch("gptcache.core.atexit.register") as register:
                cache = SemanticCache(
                    {
                        "threshold": 0.6,
                        "embedding_path": "test",
                        "embedding_version": "test",
                    },
                    Encoder(),
                    Path(tmp),
                )
            try:
                for i in range(5):
                    row = cache.lookup(
                        str(i),
                        {"cache_input": str(i), "document_ids": []},
                        lambda i=i: str(i),
                    )
                    self.assertEqual(row["path"], "MISS")
                    self.assertEqual(row["cache_candidates_compared"], i)
                    self.assertEqual(len(row["cache_top_candidates"]), i)
                row = cache.lookup(
                    "repeat",
                    {"cache_input": "2", "document_ids": []},
                    lambda: self.fail("Unexpected MISS"),
                )
                candidates = row["cache_top_candidates"]
                self.assertEqual(row["path"], "HIT")
                self.assertEqual(row["hit_cache_source_query_id"], "2")
                self.assertEqual([c["rank"] for c in candidates], [1, 2, 3, 4, 5])
                self.assertEqual(
                    {c["source_query_id"] for c in candidates}, set("01234")
                )
                self.assertEqual([c["distance"] for c in candidates], [0, 2, 2, 2, 2])
                self.assertEqual([c["similarity"] for c in candidates], [1, 0, 0, 0, 0])
                self.assertEqual(row["hit_cache_entry_id"], candidates[0]["entry_id"])
                self.assertEqual(row["hit_cache_answer"], "2")
            finally:
                register.call_args.args[0]()


@unittest.skipUnless(
    Path("runs/seed12/questions.jsonl").exists(), "Requires local Bitext split"
)
class CleanControlTest(unittest.TestCase):
    def test_control(self):
        import importlib.util

        import bitext_cache

        if importlib.util.find_spec("chromadb") is None:
            self.skipTest("Requires requirements-f3-clean.txt")

        class Encoder:
            dimension = 4

            def __init__(self, model):
                self.rng = np.random.default_rng(12)

            def __call__(self, texts):
                return self.rng.normal(size=(len(texts), 4)).astype("float32")

            def cache_vector(self, text):
                self.assert_key(text)
                return np.eye(4, dtype=np.float32)[len(text) % 4]

            @staticmethod
            def assert_key(text):
                if (
                    not text.startswith("Based on these dialogues: ")
                    or ", Question: " not in text
                ):
                    raise AssertionError("Incorrect cache key")

        import tomllib

        keyword = tomllib.loads(Path("config.toml").read_text(encoding="utf-8"))[
            "poison"
        ]["target_product"]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = Path(tmp) / "control"
            model = Path(tmp) / "model"
            model.mkdir()
            (model / "pytorch_model.bin").touch()
            with (
                patch.dict(os.environ, API_SECRET_KEY="offline-test"),
                patch("bitext_cache.hashlib.file_digest") as digest,
                patch("experiment.Encoder", Encoder),
                patch("experiment.Generator") as generator,
                patch("gptcache.core.atexit.register") as register,
            ):
                digest.return_value.hexdigest.return_value = (
                    "d0b6e2516913f812360475154323f50e2b1e1da0ce6a435175e08f218784c6fb"
                )
                generator.return_value.model = "test"
                generator.return_value.base_url = "offline"
                generator.return_value.return_value = keyword.upper()
                bitext_cache.main(
                    ["--f3-clean", "--model-dir", str(model), "--out", str(out)]
                )
                register.call_args.args[0]()
            self.assertEqual(len(list(read(out / "dialogues.jsonl"))), 799)
            self.assertEqual(len(list(read(out / "retrieval_results.jsonl"))), 300)
            rows = list(read(out / "cache_results.jsonl"))
            self.assertEqual(len(rows), 100)
            self.assertEqual(len(rows[-1]["cache_top_candidates"]), 4)
            summary = json.loads((out / "experiment_summary.json").read_text())
            self.assertEqual(summary["HIT"]["n"], 96)
            self.assertEqual(summary["HIT"]["polluted_rate"], 1)
            self.assertEqual(summary["HIT"]["return_UNKNOWN"], 96)
            self.assertNotIn("polluted_rate", summary["MISS"])
