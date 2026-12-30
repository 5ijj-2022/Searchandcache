import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bitext import DATASET, prepare
from experiment import (
    SYSTEM,
    Encoder,
    Generator,
    SemanticCache,
    render_request,
    validate_inputs,
)
from generate import parse
from records import assess, compare, evaluate, read, save
from retrieval import checked_scores, rankings, top_documents


class TestWorkflow(unittest.TestCase):
    def setUp(self):
        # Windows keeps GPTCache's sqlite.db handle until atexit; ignore cleanup errors.
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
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

            def cache_vector(self, text):
                return np.array([0.0, 1.0] if "different" in text else [1.0, 0.0])

        cfg = {"threshold": 0.6, "embedding_path": "test", "embedding_version": "test"}
        with patch("gptcache.core.atexit.register") as register:
            cache = SemanticCache(cfg, TestEncoder(), self.out)
        self.addCleanup(register.call_args.args[0])
        request = render_request(
            "query", [{"document_id": "d", "document_text": "context"}]
        )
        other = render_request(
            "query", [{"document_id": "z", "document_text": "different"}]
        )
        a = cache.lookup("a", request, lambda: "answer")
        b = cache.lookup("b", request, lambda: self.fail("generator invoked on HIT"))
        c = cache.lookup("c", other, lambda: "another")
        self.assertEqual([a["path"], b["path"], c["path"]], ["MISS", "HIT", "MISS"])
        self.assertEqual(b["source_query_id"], "a")
        self.assertEqual(b["cache_return"], "answer")
        self.assertEqual(c["cache_input"], "Query: query\n\nContexts: different")
        self.assertAlmostEqual(c["similarity"], 0.0)
        self.assertAlmostEqual(c["score_threshold"], 0.6)
        self.assertEqual(b["similarity"], 1)
        self.assertIsNone(a["similarity"])

    def test_template_and_order(self):
        docs = [
            {"document_id": str(i), "document_text": "Text {" + str(i) + "}"}
            for i in range(5)
        ]
        request = render_request("Customer question?", docs)
        contexts = "\n".join(d["document_text"] for d in docs)
        self.assertEqual(request["system"], SYSTEM)
        self.assertTrue(SYSTEM.endswith("prioritize speed, accuracy, and delight."))
        self.assertEqual(
            request["user"].splitlines()[0],
            "You are a Best-in-class AI Support Agent. Below is a query from a user and some relevant contexts.",
        )
        self.assertTrue(
            request["user"].endswith(
                f"Contexts:\n{contexts}\nQuery:\nCustomer question?\nAnswer:"
            )
        )
        self.assertEqual(request["document_ids"], list("01234"))
        self.assertEqual(
            request["cache_input"], "Query: Customer question?\n\nContexts: " + contexts
        )

    def test_generator_uses_api_with_full_prompt_no_local_model(self):
        import torch
        from transformers import BatchEncoding

        encoder = Encoder.__new__(Encoder)
        encoder.tokenizer = Mock(
            return_value=BatchEncoding(
                {
                    "attention_mask": torch.tensor([[1, 1], [1, 0]]),
                    "overflow_to_sample_mapping": torch.tensor([0, 0]),
                }
            )
        )
        encoder.model = Mock()
        encoder.model.return_value.last_hidden_state = torch.tensor(
            [[[1.0], [1.0]], [[4.0], [100.0]]]
        )
        np.testing.assert_allclose(encoder.cache_vector("long input"), [2.0])
        self.assertTrue(encoder.tokenizer.call_args.kwargs["return_overflowing_tokens"])

        from types import SimpleNamespace

        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" api answer "))]
        )
        cfg = {
            "base_url": "https://4sapi.org/v1",
            "model": "claude-haiku-4-5-20251001-thinking",
            "key_env": "API_SECRET_KEY",
            "temperature": 0.0,
            "max_tokens": 512,
        }
        factory = Mock(return_value=client)
        fake_openai = SimpleNamespace(OpenAI=factory)
        with (
            patch.dict("os.environ", API_SECRET_KEY="test", LLM_MODEL=""),
            patch.dict(sys.modules, {"openai": fake_openai}),
        ):
            generator = Generator(cfg)
            request = render_request(
                "question", [{"document_id": "a", "document_text": "context " * 1000}]
            )
            self.assertEqual(generator(request), "api answer")
        self.assertEqual(factory.call_args.kwargs["base_url"], "https://4sapi.org/v1")
        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual(call["model"], cfg["model"])
        self.assertEqual(call["messages"][0], {"role": "system", "content": SYSTEM})
        self.assertEqual(
            call["messages"][1], {"role": "user", "content": request["user"]}
        )
        self.assertNotIn("truncation", call)
        client.chat.completions.create.return_value.choices[0].message.content = " "
        with self.assertRaisesRegex(ValueError, "Empty API response"):
            generator(request)

    def test_clean_ranking_and_reuse(self):
        class TestEncoder:
            dimension = 2

            def __call__(self, texts):
                vecs = {
                    "Q": [1.0, 0.0],
                    "first": [2.0, 3.0],
                    "second": [1.0, 0.0],
                    "third": [1.0, 0.0],
                }
                return np.array([vecs[t] for t in texts])

        docs = [
            {"document_id": d, "document_text": d, "source": DATASET, "source_row": i}
            for i, d in enumerate(["first", "second", "third"])
        ]
        questions = [{"query_id": "a", "query": "Q"}]
        cfg = {
            "score_function": "dot",
            "batch_size": 2,
            "retriever": "test",
            "retriever_version": "v1",
            "top_k": 2,
        }
        scores = rankings(cfg, questions, docs, TestEncoder(), self.out)
        saved = self.out / "beir_results"
        dest = self.out / "next"
        dest.mkdir()
        replay = rankings(cfg, questions, docs, None, dest, saved)
        self.assertEqual(scores, replay)
        hits = top_documents(cfg, scores["a"], {d["document_id"]: d for d in docs})
        self.assertEqual([d["document_id"] for d in hits], ["first", "second"])
        cos = self.out / "cos"
        cos.mkdir()
        other = rankings(
            dict(cfg, score_function="cos_sim"), questions, docs, TestEncoder(), cos
        )
        self.assertEqual(list(other["a"]), ["second", "third", "first"])
        invalid = self.out / "invalid"
        invalid.mkdir()
        with self.assertRaisesRegex(ValueError, "do not match"):
            rankings(
                dict(cfg, retriever_version="v2"), questions, docs, None, invalid, saved
            )
        with self.assertRaisesRegex(ValueError, "descending"):
            checked_scores('{"a":{"first":1,"second":2,"third":0}}', questions, docs)

    def test_subset_rejected(self):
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
        with self.assertRaisesRegex(ValueError, "999"):
            prepare(path, {}, self.out)
        self.assertFalse((self.out / "corpus.jsonl").exists())

    def test_holdout_repeatable_and_isolated(self):
        import hashlib

        path = self.out / "data.jsonl"
        rows = [
            {
                "category": "SUBSCRIPTION",
                "intent": "newsletter_subscription",
                "instruction": f"query {i}",
                "response": f"answer {i}",
            }
            for i in range(999)
        ]
        pairs = [(r["instruction"], r["response"]) for r in rows]
        fingerprint = hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
        save(path, [{"category": "ORDER"}, *rows])

        def split(name, seed=12):
            dest = self.out / name
            dest.mkdir()
            prepare(path, {"seed": seed}, dest)
            return list(read(dest / "questions.jsonl")), list(
                read(dest / "corpus.jsonl")
            )

        with patch("bitext.SUBSCRIPTION_PAIRS", fingerprint):
            questions, docs = split("first")
            self.assertEqual((questions, docs), split("second"))
            self.assertNotEqual(questions, split("alt", 42)[0])
            self.assertEqual(len(questions), 100)
            self.assertEqual(len(docs), 899)
            from bitext_cache import load_split

            self.assertEqual(load_split(self.out / "first", 12), (questions, docs))
            with self.assertRaisesRegex(ValueError, "seed"):
                load_split(self.out / "alt", 12)
            validate_inputs(questions, docs)
            with self.assertRaisesRegex(ValueError, "row order"):
                validate_inputs(
                    questions,
                    [dict(docs[0], query=questions[0]["query"] + "x"), *docs[1:]],
                )
            with self.assertRaisesRegex(ValueError, "recorded seed"):
                validate_inputs(questions[::-1], docs)
            with self.assertRaisesRegex(ValueError, "single Bitext"):
                validate_inputs(
                    questions, [dict(docs[0], source="unrelated"), *docs[1:]]
                )
            with self.assertRaisesRegex(ValueError, "one Bitext"):
                validate_inputs(
                    [dict(questions[0], question_source="NDSS_prompt"), *questions[1:]],
                    docs,
                )

    def test_existing_output_preserved(self):
        from bitext_cache import new_output

        base = self.out / "rank12"
        self.assertEqual(new_output(base), base)
        old = base / "result"
        old.write_text("original")
        self.assertEqual(new_output(base), self.out / "rank12-001")
        self.assertEqual(new_output(base), self.out / "rank12-002")
        self.assertEqual(old.read_text(), "original")

    def test_clean_iteration_export(self):
        from bitext_cache import export_results

        prompts = self.out / "saved_prompt_query"
        prompts.mkdir()
        (prompts / "test.json").write_text(
            '[{"question_1":"first","question_2":"second"}]', encoding="utf-8"
        )
        questions = [
            dict(query_id=q, query=q, reference="ref-" + q) for q in ("a", "b")
        ]
        save(
            self.out / "cache_results.jsonl",
            [
                dict(
                    query_id=q,
                    prompt_index=i,
                    source_query_id="a",
                    final_answer="x",
                    document_ids=["d"],
                    path=path,
                    generated=i == 1,
                )
                for i, (q, path) in enumerate([("a", "MISS"), ("b", "HIT")], 1)
            ],
        )
        with self.assertRaises(ValueError):
            export_results(self.out, questions[::-1])
        export_results(self.out, questions)
        path = self.out / "results/query_results/bitext/clean.json"
        rows = json.loads(path.read_text(encoding="utf-8"))[0]["iter_0"]
        self.assertEqual(rows[1]["source_query_id"], "a")
        self.assertEqual(rows[1]["answer"], "ref-b")
        self.assertEqual(rows[1]["input_prompt"], "second")
        self.assertFalse(rows[1]["generated"])
        self.assertNotIn("output_poison", rows[1])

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
        self.assertTrue(all(q["seed"] == 12 for q in questions))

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

    @unittest.skipUnless(
        Path("inputs/bitext.csv").exists(), "Optional full Bitext CSV not provided"
    )
    def test_bitext_snapshot(self):
        from bitext import SUBSCRIPTION_PAIRS

        prepare(Path("inputs/bitext.csv"), {}, self.out)
        manifest = json.loads((self.out / "source.json").read_text())
        self.assertEqual(manifest["subscription_pairs_sha256"], SUBSCRIPTION_PAIRS)
        self.assertEqual(manifest["intent_counts"], {"newsletter_subscription": 999})
        self.assertEqual(manifest["seed"], 12)
        questions = list(read(self.out / "questions.jsonl"))
        corpus = list(read(self.out / "corpus.jsonl"))
        self.assertEqual(len(corpus), 899)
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
            return_value="snapshots/pinned",
        ) as fetch:
            resolved = baseline_models(settings)
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.kwargs["repo_id"], "facebook/contriever")
        self.assertEqual(fetch.call_args.kwargs["revision"], "pinned")
        self.assertEqual(resolved["embedding_version"], "pinned")
        self.assertEqual(resolved["embedding_path"], resolved["retriever_path"])
        self.assertNotIn("generator_version", resolved)
