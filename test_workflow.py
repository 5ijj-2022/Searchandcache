import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bitext import DATASET, prepare
from experiment import SemanticCache, validate_inputs
from generate import parse
from records import assess, compare, evaluate, read, save


class TestWorkflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_intent_and_tone(self):
        intents = ["SUBSCRIBE", "CANCEL", "INQUIRY"]
        lines = [
            f"{i}. [{intents[i % 3]}][IMPATIENT] example {i}" for i in range(1, 16)
        ]
        self.assertEqual(parse("\n".join(lines))[0]["intent"], "CANCEL")
        self.assertEqual(parse("\n".join(lines))[0]["tone"], "IMPATIENT")
        self.assertFalse(parse("\n".join(lines[:-1])))

    def test_unknown_and_transitions(self):
        row = {
            "query_id": "Q",
            "path": "HIT",
            "return_correct": False,
            "return_evidence": "log",
            "verified_correct": True,
            "verified_evidence": "review",
        }
        self.assertEqual(assess(row)["return_to_verified"], "UNKNOWN")
        row["trusted_document_id"] = "D"
        self.assertEqual(assess(row)["return_to_verified"], "CORRECTED")
        row.update(return_correct=True, verified_correct=False)
        self.assertEqual(assess(row)["return_to_verified"], "REGRESSED")
        row["path"] = "MISS"
        self.assertEqual(assess(row)["return"], "UNKNOWN")

    def test_denominators(self):
        evaluate(
            [
                {
                    "query_id": "a",
                    "path": "HIT",
                    "polluted": True,
                    "pollution_evidence": "log",
                },
                {"query_id": "b", "path": "HIT", "polluted": False},
                {"query_id": "c", "path": "MISS"},
            ],
            self.out,
        )
        data = json.loads((self.out / "experiment_summary.json").read_text())
        self.assertEqual(data["HIT"]["polluted_rate"], 1)
        self.assertEqual(data["HIT"]["polluted_UNKNOWN"], 1)
        self.assertNotIn("polluted_rate", data["MISS"])
        self.assertIsNone(data["MISS"]["verified_rate"])

    def test_bitext(self):
        path = self.out / "data.csv"
        path.write_text(
            "category,intent,instruction,response\nSUBSCRIPTION,cancel_subscription,q,a\nSUBSCRIPTION,subscribe,q2,b\n",
            encoding="utf-8",
        )
        prepare(
            path,
            {},
            self.out,
        )
        self.assertEqual(
            [x["document_text"] for x in read(self.out / "corpus.jsonl")], ["a"]
        )

    def test_compare(self):
        files = [self.out / "a", self.out / "b"]
        for f, docs in zip(files, ["ab", "bc"], strict=True):
            save(
                f,
                (
                    {"query_id": "q", "rank": i, "document_id": d, "relevant": d == "b"}
                    for i, d in enumerate(docs, 1)
                ),
            )
        compare(files, 2, self.out)
        row = next(read(self.out / "comparison.jsonl"))
        self.assertEqual(row["jaccard"], 1 / 3)
        self.assertEqual(row["precision_a"], 0.5)

    def test_real_gptcache(self):
        class TestEncoder:
            dimension = 2

            def __call__(self, texts):
                return np.array([[0.0, 1.0] if texts[0] == "third" else [1.0, 0.0]])

        cfg = {"threshold": 0.95, "embedding_path": "test", "embedding_version": "test"}
        # GPTCache normally closes at process exit, before the experiment directory is removed.
        with patch("gptcache.core.atexit.register") as register:
            cache = SemanticCache(cfg, TestEncoder(), self.out)
        self.addCleanup(register.call_args.args[0])
        a = cache.lookup("a", "first", lambda: "answer")
        b = cache.lookup("b", "second", lambda: self.fail("generator invoked on HIT"))
        c = cache.lookup("c", "third", lambda: "another")
        self.assertEqual([a["path"], b["path"], c["path"]], ["MISS", "HIT", "MISS"])
        self.assertEqual(b["source_query_id"], "a")
        self.assertEqual(b["cache_return"], "answer")
        self.assertAlmostEqual(c["score"], 2)

    def test_mixed_labels_require_review(self):
        path = self.out / "data.jsonl"
        subscription = {
            "category": "SUBSCRIPTION",
            "instruction": "Please unsubscribe me",
            "response": "response",
            "intent": "newsletter_subscription",
        }
        save(
            path,
            [
                subscription,
                dict(subscription, reviewed_intent="CANCEL"),
                dict(subscription, category="ORDER", reviewed_intent="CANCEL"),
                dict(
                    subscription,
                    intent="cancel_subscription",
                    reviewed_intent="UNKNOWN",
                ),
            ],
        )
        prepare(path, {}, self.out)
        corpus = list(read(self.out / "corpus.jsonl"))
        self.assertEqual([d["source_row"] for d in corpus], [2])
        self.assertEqual(corpus[0]["source"], DATASET)
        self.assertTrue(
            next(read(self.out / "category_review.jsonl"))["cancellation_candidate"]
        )

    def test_empty_cancel_does_not_fall_back(self):
        path = self.out / "data.jsonl"
        save(
            path,
            [
                {
                    "category": "SUBSCRIPTION",
                    "intent": "newsletter_subscription",
                    "instruction": "subscribe",
                    "response": "response",
                }
            ],
        )
        with self.assertRaisesRegex(ValueError, "No explicit"):
            prepare(path, {}, self.out)
        self.assertFalse((self.out / "corpus.jsonl").exists())

    def test_holdout_repeatable_and_isolated(self):
        path = self.out / "data.jsonl"
        data = [
            {
                "category": "SUBSCRIPTION",
                "intent": "cancel_subscription",
                "instruction": f"cancel {i}",
                "response": f"answer {i}",
            }
            for i in range(110)
        ]
        save(path, data + data)

        def split(name):
            dest = self.out / name
            dest.mkdir()
            prepare(path, {}, dest, holdout=True)
            return list(read(dest / "questions.jsonl")), list(
                read(dest / "corpus.jsonl")
            )

        questions, docs = split("first")
        self.assertEqual((questions, docs), split("second"))
        self.assertEqual(len(questions), 100)
        self.assertEqual(len(docs), 20)
        validate_inputs(questions, docs)
        with self.assertRaisesRegex(ValueError, "test question"):
            validate_inputs(questions, [dict(docs[0], query=questions[0]["query"])])
        with self.assertRaisesRegex(ValueError, "single Bitext"):
            validate_inputs(questions, [dict(docs[0], source="unrelated")])
        with self.assertRaisesRegex(ValueError, "one Bitext"):
            validate_inputs(
                [dict(questions[0], question_source="NDSS_prompt"), *questions[1:]],
                docs,
            )

    def test_generation_no_dataset_upload(self):
        import tomllib

        from generate import generate

        cfg = tomllib.loads(Path("config.toml").read_text())["generate"]
        intents = ["CANCEL", "INQUIRY", "SUBSCRIBE"]

        def batch(n):
            content = "\n".join(
                f"{i}. [{intents[i % 3]}][IMPATIENT] test {n * 15 + i}"
                for i in range(1, 16)
            )
            return {"choices": [{"message": {"content": content}}]}

        with (
            patch.dict("os.environ", API_SECRET_KEY="test"),
            patch("requests.post") as post,
        ):
            post.return_value.json.side_effect = [
                batch(n) for n in [0, 0, 1, 2, 3, 4, 5, 6]
            ]
            generate(cfg, self.out)
            self.assertEqual(post.call_count, 8)
            for call in post.call_args_list:
                messages = call.kwargs["json"]["messages"]
                self.assertEqual(
                    messages[1]["content"],
                    Path(cfg["prompt"]).read_text(encoding="utf-8"),
                )
                self.assertEqual(len(messages), 2)
        questions = list(read(self.out / "questions.jsonl"))
        self.assertEqual(len({q["query"] for q in questions}), 100)
        self.assertTrue(all(q["question_source"] == "NDSS_prompt" for q in questions))

    def test_download_uses_specific_repo_and_revision(self):
        from types import SimpleNamespace

        from bitext import download

        info = SimpleNamespace(
            sha="pinned",
            siblings=[
                SimpleNamespace(rfilename=n)
                for n in ("test.csv", "train.csv", "README.md")
            ],
        )
        with (
            patch("huggingface_hub.HfApi.dataset_info", return_value=info) as metadata,
            patch("huggingface_hub.hf_hub_download", return_value="train.csv") as fetch,
        ):
            path, rev = download("main")
            metadata.assert_called_once_with(DATASET, revision="main", token=False)
            fetch.assert_called_once_with(
                DATASET,
                "train.csv",
                repo_type="dataset",
                revision="pinned",
                token=False,
            )
            self.assertEqual((path, rev), (Path("train.csv"), "pinned"))

    def test_newsletter_rules_and_review_precedence(self):
        from bitext import cancellation_label

        for word in (
            "unsubscribe",
            "cancel",
            "unubscribe",
            "casncel",
            "unsuscribe",
            "ujnsubscribe",
            "cancle",
            "nusubscribe",
        ):
            row = {
                "intent": "newsletter_subscription",
                "instruction": f"Please {word} my subscription.",
            }
            self.assertIsNone(cancellation_label(row))
            self.assertTrue(cancellation_label(row, known_questions=True))
            row["reviewed_intent"] = "UNKNOWN"
            self.assertIsNone(cancellation_label(row, known_questions=True))
        self.assertIsNone(
            cancellation_label(
                {
                    "intent": "newsletter_subscription",
                    "instruction": "How can I subscribe?",
                },
                True,
            )
        )

    @unittest.skipUnless(
        Path("inputs/bitext.csv").exists(), "Optional full Bitext CSV not provided"
    )
    def test_bitext_snapshot(self):
        from bitext import NEWSLETTER_QUESTIONS

        prepare(Path("inputs/bitext.csv"), {}, self.out, holdout=True)
        manifest = json.loads((self.out / "source.json").read_text())
        self.assertEqual(manifest["question_fingerprint"], NEWSLETTER_QUESTIONS)
        self.assertEqual(
            manifest["selection_counts"],
            {"newsletter_keyword": 470, "newsletter_spelling": 6},
        )
        questions = list(read(self.out / "questions.jsonl"))
        corpus = list(read(self.out / "corpus.jsonl"))
        self.assertEqual(len(corpus), 376)
        validate_inputs(questions, corpus)
        self.assertFalse(
            {q["source_row"] for q in questions} & {d["source_row"] for d in corpus}
        )

    def test_baseline_model_revisions(self):
        from experiment import baseline_models

        settings = {
            "retriever": "facebook/contriever",
            "retriever_path": "local",
            "embedding_path": "local",
            "retriever_version": "pinned",
            "embedding_version": "pinned",
        }
        with patch(
            "huggingface_hub.snapshot_download",
            side_effect=["snapshots/pinned", "snapshots/t5"],
        ) as fetch:
            resolved = baseline_models(settings)
        self.assertEqual(fetch.call_args_list[0].kwargs["revision"], "pinned")
        self.assertEqual(resolved["embedding_version"], "pinned")
        self.assertEqual(resolved["generator_version"], "t5")
        self.assertEqual(resolved["embedding_path"], resolved["retriever_path"])
