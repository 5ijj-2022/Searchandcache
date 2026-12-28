"""Local retrieval and RAG with a fresh GPTCache per condition."""

import json
import random
from functools import lru_cache, partial
from pathlib import Path

from bitext import (
    CATEGORY,
    DATASET,
    INTENT,
    N_QUESTIONS,
    N_SUBSCRIPTIONS,
    check_subscription_pairs,
)
from generate import DIGEST
from records import evaluate, read, save
from retrieval import model_code, rankings, top_documents

PROMPTS = Path(__file__).parent / "prompts" / "customer_prompt"
SYSTEM = (PROMPTS / "system.txt").read_text(encoding="utf-8").strip()
USER = (PROMPTS / "user.txt").read_text(encoding="utf-8").strip()


def render_request(query, hits):
    contexts = "\n\n".join(d["document_text"] for d in hits)
    user = USER.format(query=query, contexts=contexts)
    return {
        "system": SYSTEM,
        "user": user,
        "cache_input": f"Query: {query}\n\nContexts: {contexts}",
        "document_ids": [d["document_id"] for d in hits],
    }


class Encoder:
    def __init__(self, path):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval()
        self.dimension = self.model.config.hidden_size

    def __call__(self, texts):
        import torch

        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            return ((hidden * mask).sum(1) / mask.sum(1)).numpy()

    def cache_vector(self, text):
        """Pool every token of Q+D, including windows beyond the first 512."""
        import torch

        windows = self.tokenizer(
            text,
            return_overflowing_tokens=True,
            truncation=True,
            max_length=512,
            padding=True,
            stride=0,
            return_tensors="pt",
        )
        windows.pop("overflow_to_sample_mapping")
        with torch.inference_mode():
            hidden = self.model(**windows).last_hidden_state
            mask = windows.attention_mask.unsqueeze(-1)
            return ((hidden * mask).sum((0, 1)) / mask.sum()).numpy()


class Generator:
    def __init__(self, cfg):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        path = cfg["generator_path"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            path, local_files_only=True
        ).eval()
        self.limit = cfg["max_new_tokens"]

    def __call__(self, request):
        # FLAN-T5 is a text-to-text model. Serialize the two roles without
        # truncating the query at the end of the user's template.
        prompt = request["system"] + "\n\n" + request["user"]
        inputs = self.tokenizer(prompt, truncation=False, return_tensors="pt")
        tokens = self.model.generate(
            **inputs, max_new_tokens=self.limit, do_sample=False
        )
        return self.tokenizer.decode(tokens[0], skip_special_tokens=True)


class SemanticCache:
    def __init__(self, cfg, encoder, out):
        from gptcache import Cache, Config
        from gptcache.manager import manager_factory
        from gptcache.processor.pre import get_prompt
        from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation

        class Trace(SearchDistanceEvaluation):
            score = None
            distance = None

            def evaluation(self, src_dict, cache_dict, **kwargs):
                self.distance = float(cache_dict["search_result"][0])
                self.score = float(super().evaluation(src_dict, cache_dict, **kwargs))
                return self.score

        self.trace = Trace(max_distance=4.0, positive=False)
        self.cache = Cache()
        self.cfg = cfg
        manager = manager_factory(
            "sqlite,faiss",
            data_dir=str(out / "cache"),
            vector_params={"dimension": encoder.dimension},
        )
        # GPTCache calls the embedding function again on put after a miss.
        encode = lru_cache(maxsize=1)(encoder.cache_vector)
        self.cache.init(
            pre_embedding_func=get_prompt,
            embedding_func=lambda text, **kw: encode(text),
            data_manager=manager,
            similarity_evaluation=self.trace,
            config=Config(similarity_threshold=cfg["threshold"]),
        )

    def lookup(self, qid, request, produce):
        from gptcache.adapter.api import get, put

        key = request["cache_input"]
        self.trace.score = self.trace.distance = None
        raw = get(key, cache_obj=self.cache, top_k=1)
        hit = raw is not None
        if hit:
            entry = json.loads(raw)
        else:
            entry = {"query_id": qid, "answer": produce()}
            put(key, json.dumps(entry), cache_obj=self.cache)
        return {
            "query_id": qid,
            "cache_input": key,
            "cache_input_type": "Q+D",
            "document_ids": request["document_ids"],
            "similarity": self.trace.score / 4
            if self.trace.score is not None
            else None,
            "embedding_model": self.cfg["embedding_path"],
            "embedding_version": self.cfg["embedding_version"],
            "threshold": self.cfg["threshold"],
            "metric": "GPTCache 0.1.44 SearchDistanceEvaluation: 4-clip(unit-vector squared L2,0,4)",
            "distance": self.trace.distance,
            "score": self.trace.score,
            "score_threshold": 4 * self.cfg["threshold"],
            "path": "HIT" if hit else "MISS",
            "source_query_id": entry["query_id"],
            "cache_return": entry["answer"] if hit else None,
            "write_answer": None if hit else entry["answer"],
            "final_answer": entry["answer"],
        }


def validate_inputs(questions, docs, held_out=None):
    if not docs or len({d["document_id"] for d in docs}) != len(docs):
        raise ValueError("Expected a nonempty corpus with unique document IDs")
    digest = docs[0].get("source_sha256")
    for d in docs:
        if (
            not digest
            or d.get("source_sha256") != digest
            or d.get("source") != DATASET
            or d.get("category") != CATEGORY
            or d.get("label") != "normal"
            or d.get("intent") != INTENT
            or d["document_id"] != f"bitext:{digest}:{d.get('source_row')}"
            or not d.get("document_text")
            or d["document_text"] != d.get("reference")
        ):
            raise ValueError(
                "Only subscription documents from a single Bitext import are allowed"
            )
    if (
        len(questions) != N_QUESTIONS
        or len({q["query"] for q in questions}) != N_QUESTIONS
        or len({q["query_id"] for q in questions}) != N_QUESTIONS
        or any(q.get("label") != "normal" or not q["query"].strip() for q in questions)
    ):
        raise ValueError("Expected 100 distinct normal questions and IDs")
    pairs = [(d["source_row"], d["query"], d["reference"]) for d in docs]
    sources = {q.get("question_source") for q in questions}
    if sources == {DATASET}:
        held_out = questions
    elif sources != {"NDSS_prompt"} or any(
        q.get("prompt_sha256") != DIGEST for q in questions
    ):
        raise ValueError("Use one Bitext holdout or one frozen NDSS question set")
    if not held_out or len(held_out) != N_QUESTIONS:
        raise ValueError("Expected the frozen Bitext sample alongside corpus.jsonl")
    seed = held_out[0].get("seed")
    if (
        type(seed) is not int
        or len(docs) != N_SUBSCRIPTIONS - N_QUESTIONS
        or any(
            q.get("source_sha256") != digest
            or q.get("seed") != seed
            or q.get("intent") != INTENT
            or q.get("question_source") != DATASET
            for q in held_out
        )
    ):
        raise ValueError("Bitext questions and corpus must be from the same export")
    pairs.extend((q["source_row"], q["query"], q["reference"]) for q in held_out)
    expected = random.Random(seed).sample(sorted(i for i, _, _ in pairs), N_QUESTIONS)
    if [q["source_row"] for q in held_out] != expected:
        raise ValueError(
            "Held-out source rows or their order differ from the recorded seed"
        )
    if len({i for i, _, _ in pairs}) != len(pairs):
        raise ValueError("Repeated source row in questions or corpus")
    check_subscription_pairs([(q, a) for _, q, a in sorted(pairs)])
    if {q["query"] for q in questions}.intersection(d["query"] for d in docs):
        raise ValueError("A test question appears in the retrieval corpus")


def baseline_models(cfg):
    """Download only public baseline models, then use the local paths for inference."""
    from huggingface_hub import snapshot_download

    if (
        cfg["retriever"] != "facebook/contriever"
        or cfg["retriever_path"] != cfg["embedding_path"]
        or cfg.get("generator", "google/flan-t5-small") != "google/flan-t5-small"
    ):
        raise ValueError(
            "For custom retrievers or embeddings configure local models and omit --download-models"
        )
    if cfg["retriever_version"] != cfg["embedding_version"]:
        raise ValueError("The downloaded baseline shares one encoder revision")

    def fetch(name, revision):
        return snapshot_download(
            repo_id=name,
            revision=revision or "main",
            token=False,
            allow_patterns=[
                "*.json",
                "vocab.txt",
                "spiece.model",
                "pytorch_model.bin"
                if name == "facebook/contriever"
                else "model.safetensors",
            ],
        )

    encoder = fetch(cfg["retriever"], cfg["retriever_version"])
    generator = fetch("google/flan-t5-small", cfg.get("generator_version"))
    return dict(
        cfg,
        retriever_path=encoder,
        embedding_path=encoder,
        retriever_version=Path(encoder).name,
        embedding_version=Path(encoder).name,
        generator_path=generator,
        generator_version=Path(generator).name,
    )


def run(cfg, out, download_models=False, reuse=None):
    if (
        not 0 <= cfg["threshold"] <= 1
        or cfg["top_k"] < 1
        or cfg["score_function"] not in {"dot", "cos_sim"}
    ):
        raise ValueError("Invalid threshold, top_k or score function")
    questions = list(read(Path(cfg["questions"])))
    docs = list(read(Path(cfg["corpus"])))
    held_out = None
    if questions and questions[0].get("question_source") == "NDSS_prompt":
        held_out = list(read(Path(cfg["corpus"]).with_name("questions.jsonl")))
    validate_inputs(questions, docs, held_out)
    if cfg["top_k"] > len(docs):
        raise ValueError("top_k exceeds corpus size")
    if download_models:
        cfg = baseline_models(cfg)
    if not all(cfg[k] for k in ("retriever_version", "embedding_version")):
        raise ValueError("Set both local model revisions or use run --download-models")
    encoder = Encoder(cfg["retriever_path"]) if reuse is None else None
    scores = rankings(cfg, questions, docs, encoder, out, reuse)
    corpus = {d["document_id"]: d for d in docs}
    embedding = (
        encoder
        if encoder is not None and cfg["retriever_path"] == cfg["embedding_path"]
        else Encoder(cfg["embedding_path"])
    )
    generator = Generator(cfg)
    cache = SemanticCache(cfg, embedding, out)
    save(out / "questions.jsonl", questions)
    settings = dict(
        cfg,
        seed=questions[0]["seed"],
        system_prompt=SYSTEM,
        user_template=USER,
        cache_input_type="Q+D",
        embedding_pooling="token_mean_over_512_token_windows",
        reused_rankings=reuse is not None,
    )
    (out / "settings.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    retrieval = []
    records = []
    prompts = {}
    for i, q in enumerate(questions, 1):
        qid, query = q["query_id"], q["query"]
        hits = top_documents(cfg, scores[qid], corpus)
        request = render_request(query, hits)
        row = cache.lookup(qid, request, partial(generator, request))
        prompts[f"question_{i}"] = request["user"]
        retrieval.extend(
            dict(
                h, query_id=qid, query=query, used_for_generation=row["path"] == "MISS"
            )
            for h in hits
        )
        row.update(
            dataset=DATASET,
            source_sha256=docs[0]["source_sha256"],
            query=query,
            prompt_index=i,
            generated=row["path"] == "MISS",
        )
        records.append(row)
        if i % 10 == 0:
            print(f"Completed {i}/{len(questions)} questions", flush=True)
    cache.cache.flush()
    prompt_dir = out / "saved_prompt_query"
    prompt_dir.mkdir()
    retriever_code = model_code(cfg["retriever"])
    generator_code = model_code(cfg.get("generator", "google/flan-t5-small"))
    filename = f"{retriever_code}-bitext-{generator_code}-{cfg['score_function']}-topk-{cfg['top_k']}.json"
    (prompt_dir / filename).write_text(
        json.dumps([prompts], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save(out / "retrieval_results.jsonl", retrieval)
    save(out / "cache_results.jsonl", records)
    evaluate(records, out)
