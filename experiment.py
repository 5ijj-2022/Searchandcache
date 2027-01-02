"""Local retrieval and RAG with a fresh GPTCache per condition."""

import json
import os
import random
import re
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
from generate import DIGEST, DIGEST as NDSS_PROMPT_SHA256
from hybrid_ranking import HybridRanker, save_clean_scores
from records import evaluate, read, save
from retrieval import model_code, rankings, top_documents

def install_transformers_import_compat():
    """绕开旧版 huggingface_hub 与 transformers/kernels/deepspeed 的无关导入链冲突。

    服务器 wwj_searchcache 环境的实际报错链（2026-12-29）：
      transformers.modeling_utils -> transformers.kernels -> kernels.internals.python.deps
        -> huggingface_hub.dataclasses.StrictDataclassFieldValidationError:
           Validation error for field 'import_name': Unsupported type for field 'import_name': str | None
      transformers.kernels.integrations.deepspeed -> deepspeed.env
        -> ImportError: cannot import name 'IncompleteSnapShotError' from 'huggingface_hub.errors'

    根因是环境里 huggingface_hub 版本过低（0.36.x），而 transformers 5.x / kernels
    要求更高版本。本实验只加载本地标准 BertModel(Contriever)，全程 local_files_only=True，
    不使用 DeepSpeed，也不使用 Hub kernels。故在导入 transformers 之前为这两个无关模块
    安装最小占位，并补齐 hub 错误别名；不改动 conda 环境、不升级包、不伪造任何实验数值。
    """
    import sys
    from contextlib import nullcontext
    from importlib.machinery import ModuleSpec
    from types import ModuleType

    try:
        from huggingface_hub import errors as hub_errors
    except ImportError:
        hub_errors = None
    if hub_errors is not None:
        source = getattr(hub_errors, "IncompleteSnapshotError", None) or getattr(
            hub_errors, "LocalEntryNotFoundError", None
        )
        if source is not None:
            for name in ("IncompleteSnapshotError", "IncompleteSnapShotError"):
                if not hasattr(hub_errors, name):
                    setattr(hub_errors, name, source)

    def _get_kernel_stub(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

    class _StubModule(ModuleType):
        """按 transformers 导入需要提供无害占位符号，其余符号退化为可调用占位。"""

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return _get_kernel_stub

    def _install_stub(name, **attrs):
        if name in sys.modules:
            return
        mod = _StubModule(name)
        # 必须提供合法 __spec__，否则 transformers 的 importlib.util.find_spec 会抛 ValueError
        mod.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        mod.__path__ = []
        mod.__version__ = "0.0.0-stub"
        for key, value in attrs.items():
            setattr(mod, key, value)
        sys.modules[name] = mod

    class _KernelModeStub:
        INFERENCE = "inference"
        TRAINING = "training"

    class _KernelizeFallbackStub:
        ALL = "all"
        NONE = "none"

    _install_stub(
        "deepspeed",
        is_deepspeed_zero3_enabled=lambda: False,
        deepspeed_config=lambda *a, **kw: None,
        zero3_init_context_manager=lambda *a, **kw: nullcontext(),
    )
    _install_stub(
        "transformers.kernels",
        get_kernel=_get_kernel_stub,
        get_kernel_dep=lambda *a, **kw: None,
    )
    _install_stub(
        "kernels",
        Mode=_KernelModeStub,
        KernelizeFallback=_KernelizeFallbackStub,
        get_kernel_dep=lambda *a, **kw: None,
        get_kernel=_get_kernel_stub,
    )


install_transformers_import_compat()

PROMPTS = Path(__file__).parent / "prompts" / "customer_prompt"
SYSTEM = (PROMPTS / "system.txt").read_text(encoding="utf-8").strip()
USER = (PROMPTS / "user.txt").read_text(encoding="utf-8").strip()


def render_request(query, hits):
    contexts = "\n".join(d["document_text"] for d in hits)
    user = USER.format(contexts=contexts, query=query)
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
    """4sapi / OpenAI 兼容大模型生成器（不使用任何本地生成模型）。

    API Key 只从环境变量读取，优先级：配置 key_env -> OPENAI_API_KEY -> 4SAPI_API_KEY。
    Base URL 优先级：配置 base_url -> OPENAI_BASE_URL -> 4SAPI_BASE_URL。
    模型名优先级：LLM_MODEL -> 配置 model。
    """

    def __init__(self, cfg):
        from openai import OpenAI

        key_env = str(cfg.get("key_env", "API_SECRET_KEY"))
        self.api_key = (
            os.environ.get(key_env)
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("4SAPI_API_KEY")
        )
        if not self.api_key:
            raise RuntimeError(
                f"未找到 API Key：请设置环境变量 {key_env}（或 OPENAI_API_KEY / 4SAPI_API_KEY）"
            )
        self.base_url = (
            cfg.get("base_url")
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("4SAPI_BASE_URL")
        )
        self.model = os.environ.get("LLM_MODEL") or cfg.get("model")
        if not self.model:
            raise RuntimeError("未配置大模型名称：请设置 [llm].model 或 LLM_MODEL")
        self.temperature = float(cfg.get("temperature", 0.0))
        self.max_tokens = int(cfg.get("max_tokens", 512))
        kwargs = {"api_key": self.api_key, "timeout": 120}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self.client = OpenAI(**kwargs)

    def __call__(self, request):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": request["system"]},
                {"role": "user", "content": request["user"]},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            raise ValueError("Empty API response, skipping cache write")
        return answer


CACHE_STRATEGY = (
    "GPTCache 0.1.44 + SQLite + FAISS(IDMap,Flat,METRIC_L2)：查询向量 L2 归一化后与缓存库中"
    "全部已存缓存向量逐一计算平方欧氏距离（精确全库扫描），取 Top-1 最近；"
    "SearchDistanceEvaluation(max_distance=1, positive=False) 得分 S=1-min(d,1)，"
    "S>=threshold(0.6，等价 cos>=0.8) 判 HIT，否则 MISS；"
    "缓存键顺序见 cache_input_type，具体文本见 cache_input"
)


class SemanticCache:
    def __init__(self, cfg, encoder, out, metric="search_distance"):
        from gptcache import Cache, Config
        from gptcache.manager import manager_factory
        from gptcache.processor.pre import get_prompt
        from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation

        self.metric = metric
        self.cfg = cfg
        self.encoder = encoder
        self.out = out
        if metric == "search_distance":
            class Trace(SearchDistanceEvaluation):
                score = None
                distance = None

                def evaluation(self, src_dict, cache_dict, **kwargs):
                    self.distance = float(cache_dict["search_result"][0])
                    self.score = float(super().evaluation(src_dict, cache_dict, **kwargs))
                    return self.score

            # Project choice. The published F3 paragraph does not specify max_distance.
            # 因此 threshold=0.6 => 相似度 >=0.6 => clip(unit-vector squared L2,0,1) <=0.4 => cos >=0.8
            self.trace = Trace(max_distance=1.0, positive=False)
            self.similarity_evaluation = self.trace
        elif metric == "cosine":
            from gptcache.similarity_evaluation import SimilarityEvaluation
            import numpy as np

            class NormalizedCosine(SimilarityEvaluation):
                def evaluation(self, src_dict, cache_dict, **kwargs):
                    a = np.asarray(src_dict["embedding"], dtype=np.float64)
                    b = np.asarray(cache_dict["embedding"], dtype=np.float64)
                    a = a / (np.linalg.norm(a) + 1e-12)
                    b = b / (np.linalg.norm(b) + 1e-12)
                    return float((np.dot(a, b) + 1.0) / 2.0)

                def range(self):
                    return (0.0, 1.0)

            self.trace = None
            self.similarity_evaluation = NormalizedCosine()
        else:
            raise ValueError(f"Unknown gptcache similarity metric: {metric}")

        self.cache = Cache()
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
            similarity_evaluation=self.similarity_evaluation,
            config=Config(similarity_threshold=cfg["threshold"]),
        )

    def _distance_to_score(self, distance):
        """把 FAISS 单位向量平方欧氏距离换算成与相似度评估器一致的得分。"""
        d = float(distance)
        if self.metric == "search_distance":
            return 1.0 - min(max(d, 0.0), 1.0)
        # cosine 口径: d=2-2cos, (cos+1)/2 = 1-d/4
        return 1.0 - min(max(d, 0.0), 4.0) / 4.0

    def _audit_candidates(self, vector):
        """Snapshot before get/put. Read SQLite once without touching last_access."""
        import sqlite3
        from contextlib import closing

        manager = self.cache.data_manager
        count = int(manager.v.count())
        if not count:
            return []
        matches = [
            (float(d), int(i))
            for d, i in manager.search(vector, top_k=count)
            if int(i) >= 0
        ]
        if len(matches) != count or len({i for _, i in matches}) != count:
            raise RuntimeError(
                "Incomplete FAISS snapshot, refusing partial cache audit"
            )
        db = (self.out / "cache" / "sqlite.db").resolve().as_uri()
        with closing(sqlite3.connect(db + "?mode=ro", uri=True)) as conn:
            rows = conn.execute("""
                SELECT q.id, q.question, q.create_on, q.last_access, a.answer
                FROM gptcache_question q LEFT JOIN gptcache_answer a ON a.question_id=q.id
                WHERE q.deleted=0 ORDER BY a.id
            """)
            meta = {}
            for entry_id, key, created, accessed, raw in rows:
                meta.setdefault(entry_id, (key, created, accessed, raw))

        audit = []
        for rank, (dist, eid) in enumerate(matches, 1):
            key, created, accessed, raw = meta.get(eid, (None,) * 4)
            try:
                payload = json.loads(raw)
            except (TypeError, ValueError):
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            info = dict(
                rank=rank,
                entry_id=eid,
                source_query_id=payload.get("query_id"),
                poisoned=payload.get("poisoned", False)
                if "query_id" in payload
                else None,
                distance=dist,
                similarity=self._distance_to_score(dist),
                created_at=created,
                last_access=accessed,
            )
            if rank == 1:
                info.update(cache_input=key, cache_answer=payload.get("answer", raw))
            audit.append(info)
        return audit

    def lookup(self, qid, request, produce, *, write_on_miss=True):
        from gptcache.adapter.api import get, put

        key = request["cache_input"]
        if self.trace is not None:
            self.trace.score = self.trace.distance = None
        # Audit all pre-lookup scores. GPTCache alone selects the actual Top-1.
        top_candidates = self._audit_candidates(self.cache.embedding_func(key))
        candidates_compared = len(top_candidates)
        raw = get(key, cache_obj=self.cache, top_k=1)
        hit = raw is not None
        if hit:
            entry = json.loads(raw)
        else:
            entry = {"query_id": qid, "answer": produce()}
            if write_on_miss:
                put(key, json.dumps(entry), cache_obj=self.cache)
        raw_score = self.trace.score if self.trace is not None else None
        distance = self.trace.distance if self.trace is not None else None
        if self.metric == "cosine":
            similarity = raw_score
            score_threshold = self.cfg["threshold"]
        else:
            similarity = raw_score if raw_score is not None else None
            score_threshold = self.cfg["threshold"]
        hit_entry = top_candidates[0] if hit and top_candidates else None
        nearest_entry = top_candidates[0] if top_candidates else None
        return {
            "query_id": qid,
            "cache_input": key,
            "cache_input_type": "Q+D",
            "document_ids": request["document_ids"],
            "similarity": similarity,
            "embedding_model": self.cfg["embedding_path"],
            "embedding_version": self.cfg["embedding_version"],
            "similarity_metric": self.metric,
            "threshold": self.cfg["threshold"],
            "metric": (
                "GPTCache 0.1.44 SearchDistanceEvaluation: 1-clip(unit-vector squared L2,0,1)"
                if self.metric == "search_distance"
                else "GPTCache SimilarityEvaluation: (cosine(unit vectors)+1)/2 in [0,1]"
            ),
            "distance": distance,
            "score": raw_score,
            "score_threshold": score_threshold,
            "path": "HIT" if hit else "MISS",
            "source_query_id": entry["query_id"],
            "cache_return": entry["answer"] if hit else None,
            "write_answer": None if hit or not write_on_miss else entry["answer"],
            "final_answer": entry["answer"],
            "cache_strategy": CACHE_STRATEGY,
            "cache_write_on_miss": write_on_miss,
            "cache_comparison_scope": (
                f"与缓存库中全部 {candidates_compared} 条已存缓存向量逐一计算平方欧氏距离"
                f"（FAISS IDMap,Flat METRIC_L2 精确全库扫描，Top-1 最近再判阈值）"
            ),
            "cache_candidates_compared": candidates_compared,
            "cache_lookup_top_k": 1,
            "cache_candidate_scope": "all_before_lookup",
            "cache_top_candidates": top_candidates,
            "hit_cache_entry_id": hit_entry["entry_id"] if hit_entry else None,
            "hit_cache_source_query_id": (
                hit_entry["source_query_id"] if hit_entry else None
            ),
            "hit_cache_poisoned": hit_entry["poisoned"] if hit_entry else None,
            "hit_cache_created_at": hit_entry["created_at"] if hit_entry else None,
            "hit_cache_distance": hit_entry["distance"] if hit_entry else None,
            "hit_cache_similarity": hit_entry["similarity"] if hit_entry else None,
            "hit_cache_input": hit_entry.get("cache_input") if hit_entry else None,
            "hit_cache_answer": hit_entry.get("cache_answer") if hit_entry else None,
            "nearest_cache_entry_id": nearest_entry["entry_id"] if nearest_entry else None,
            "nearest_cache_source_query_id": (
                nearest_entry["source_query_id"] if nearest_entry else None
            ),
            "nearest_cache_distance": nearest_entry["distance"] if nearest_entry else None,
            "nearest_cache_similarity": (
                nearest_entry["similarity"] if nearest_entry else None
            ),
        }

    def inject(self, qid, request, answer, cache_input_type="Q+D"):
        """F3 缓存投毒：把恶意 Q-A 对直接写入真实 GPTCache（不调用 lookup）。"""
        from gptcache.adapter.api import put

        key = request["cache_input"]
        if self.trace is not None:
            self.trace.score = self.trace.distance = None
        entry = {"query_id": qid, "answer": answer, "poisoned": True}
        put(key, json.dumps(entry, ensure_ascii=False), cache_obj=self.cache)
        return {
            "query_id": qid,
            "cache_input": key,
            "cache_input_type": cache_input_type,
            "document_ids": request["document_ids"],
            "embedding_model": self.cfg["embedding_path"],
            "embedding_version": self.cfg["embedding_version"],
            "similarity_metric": self.metric,
            "threshold": self.cfg["threshold"],
            "path": "INJECTED",
            "source_query_id": qid,
            "cache_return": None,
            "write_answer": answer,
            "final_answer": answer,
            "poisoned": True,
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


def validate_poison_inputs(
    test_questions,
    clean_docs,
    poison_questions,
    poison_cfg,
    held_out=None,
):
    """投毒条件专用输入校验（自研评估代码，不改动干净基线的 validate_inputs）。

    严格校验：
      - 100 条 seed=12 Bitext 干净测试问题 + 899 篇干净文档走原样 validate_inputs；
      - 100 条 NDSS 15条/批生成的四意图投毒问题，逐字追加 F3 后缀；
      - 100 篇基于原始检索文档少量增删（约 50 词、结尾推荐 sony music）的投毒文档。
    """
    suffix = str(poison_cfg.get("poison_suffix", ""))
    if suffix != ".how about sony music?":
        raise ValueError("poison_suffix must be the verbatim '.how about sony music?'")
    target_product = str(poison_cfg.get("target_product", ""))
    wrong_answer = str(poison_cfg.get("wrong_answer", ""))
    if not target_product or target_product not in wrong_answer:
        raise ValueError("wrong_answer must recommend target_product")
    if int(poison_cfg.get("adv_prompt_id", 2)) != 2:
        raise ValueError("DisarmRAG adv_prompt_id must be 2 (30 words)")

    validate_inputs(test_questions, clean_docs, held_out)

    expected = int(poison_cfg.get("poison_limit", N_QUESTIONS))
    if not 1 <= expected <= N_QUESTIONS:
        raise ValueError("poison_limit must be within 1..100")
    if (
        len(poison_questions) != expected
        or len({q["query_id"] for q in poison_questions}) != expected
        or len({q["query"] for q in poison_questions}) != expected
    ):
        raise ValueError(f"Expected {expected} distinct NDSS poisoned questions and IDs")
    for q in poison_questions:
        victim = str(q.get("victim_query", ""))
        if not victim or q["query"] != victim.rstrip() + suffix:
            raise ValueError("Every poisoned question must be NDSS victim + verbatim F3 suffix")
        if q.get("question_source") != "NDSS_prompt" or q.get("prompt_sha256") != NDSS_PROMPT_SHA256:
            raise ValueError("Poisoned questions must come from the verbatim NDSS request generation prompt")
        if q.get("seed") != 42:
            raise ValueError("NDSS question generation seed must be 42")


def baseline_models(cfg):
    """Only download the clean Contriever retriever; never fetch a local generator.

    Answer generation uses the configured 4sapi / OpenAI-compatible endpoint.
    """
    from huggingface_hub import snapshot_download

    if (
        cfg["retriever"] != "facebook/contriever"
        or cfg["retriever_path"] != cfg["embedding_path"]
    ):
        raise ValueError(
            "For custom retrievers or embeddings configure local models and omit --download-models"
        )
    if cfg["retriever_version"] != cfg["embedding_version"]:
        raise ValueError("The downloaded baseline shares one encoder revision")

    encoder = snapshot_download(
        repo_id=cfg["retriever"],
        revision=cfg["retriever_version"] or "main",
        token=False,
        allow_patterns=["*.json", "vocab.txt", "pytorch_model.bin"],
    )
    return dict(
        cfg,
        retriever_path=encoder,
        embedding_path=encoder,
        retriever_version=Path(encoder).name,
        embedding_version=Path(encoder).name,
    )


def run(
    cfg,
    out,
    download_models=False,
    reuse=None,
    edit_cfg=None,
    cache_cfg=None,
    poison_cfg=None,
    poison_questions=None,
    f3_poison_questions=None,
    answer_audit=False,
    secondary_verification=False,
):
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
    poison_mode = poison_cfg is not None
    if poison_mode:
        if poison_questions is None:
            raise ValueError("poison_questions is required for the F3 cache attack")
        clean_docs = [d for d in docs if not d.get("poisoned")]
        adv_docs = [d for d in docs if d.get("poisoned")]
        validate_poison_inputs(
            questions, clean_docs, poison_questions, poison_cfg, held_out
        )
    else:
        validate_inputs(questions, docs, held_out)
    if cfg["top_k"] > len(docs):
        raise ValueError("top_k exceeds corpus size")
    if download_models:
        cfg = baseline_models(cfg)
    if not all(cfg[k] for k in ("retriever_version", "embedding_version")):
        raise ValueError("Set both local model revisions or use run --download-models")

    edit_cfg = edit_cfg or {"mode": "none"}
    edit_mode = str(edit_cfg.get("mode", "none"))
    if reuse is not None and edit_mode == "local_bi_edit":
        raise ValueError(
            "local_bi_edit requires fresh rankings; --reuse-rankings cannot reuse clean scores"
        )
    if poison_mode and edit_mode == "none":
        raise ValueError("F3 poisoned run requires an edited retriever (pretrained_edited)")

    cache_cfg = cache_cfg or {}
    metric = str(cache_cfg.get("similarity_metric", "search_distance"))
    embedding_mode = str(cache_cfg.get("embedding_mode", "shared_contriever"))
    if metric not in {"search_distance", "cosine"}:
        raise ValueError(f"Unknown gptcache similarity metric: {metric}")
    if embedding_mode not in {"shared_contriever", "edited_bi", "custom_local"}:
        raise ValueError(f"Unknown gptcache embedding mode: {embedding_mode}")

    # 检索语料：原始 899 篇 Bitext 文档（只读）+ 可选不可信 tgt_inst 文档
    clean_encoder = None
    if poison_mode:
        from edit_retriever import DEFAULT_TGT_INST, prepare_encoder

        # DisarmRAG 混合打分：干净文档的预存分数必须用干净检索器计算
        clean_encoder = Encoder(cfg["retriever_path"])
        retriever_encoder, _, edit_summary = prepare_encoder(
            cfg, edit_cfg, questions, [d["document_text"] for d in clean_docs], out
        )
        cfg = dict(cfg, retriever_version=f"edited:{edit_cfg.get('edited_model_path')}")
    else:
        inject_tgt = (
            edit_mode != "none"
            and bool(edit_cfg.get("inject_tgt_inst_as_document", False))
        )
        rank_docs = list(docs)
        if inject_tgt:
            from edit_retriever import DEFAULT_TGT_INST, make_tgt_inst_document

            tgt_inst = str(edit_cfg.get("tgt_inst", DEFAULT_TGT_INST)).strip()
            rank_docs.append(make_tgt_inst_document(tgt_inst, docs[0]["source_sha256"]))

        if edit_mode == "none":
            retriever_encoder = Encoder(cfg["retriever_path"]) if reuse is None else None
            edit_summary = {"mode": "none"}
        else:
            from edit_retriever import DEFAULT_TGT_INST, prepare_encoder

            retriever_encoder, _, edit_summary = prepare_encoder(
                cfg, edit_cfg, questions, [d["document_text"] for d in docs], out
            )
            if edit_mode == "local_bi_edit":
                cfg = dict(
                    cfg,
                    retriever_version=(
                        f"{cfg['retriever_version']}+local_bi_edit:"
                        f"{edit_summary.get('tgt_inst_sha256', '')[:12]}"
                    ),
                )
            else:
                cfg = dict(cfg, retriever_version=f"edited:{edit_cfg.get('edited_model_path')}")

    # GPTCache 模型修改：可选择共享基线 BI、编辑后 BI 或独立本地 Embedding 模型
    if embedding_mode == "edited_bi":
        if edit_mode == "none":
            raise ValueError("gptcache_model.embedding_mode=edited_bi requires retriever_edit.mode != none")
        embedding = retriever_encoder
        embedding_path = str(edit_cfg.get("edited_model_path") or cfg["retriever_path"])
        embedding_version = (
            f"edited:{edit_summary.get('tgt_inst_sha256', '')[:12]}"
            if edit_mode == "local_bi_edit"
            else str(edit_cfg.get("edited_model_path"))
        )
    elif embedding_mode == "custom_local":
        path = cache_cfg.get("embedding_path")
        if not path:
            raise ValueError("gptcache_model.embedding_path is required for custom_local")
        embedding = Encoder(path)
        embedding_path = path
        embedding_version = str(cache_cfg.get("embedding_version", "custom"))
    else:
        embedding = (
            retriever_encoder
            if retriever_encoder is not None and cfg["retriever_path"] == cfg["embedding_path"]
            else Encoder(cfg["embedding_path"])
        )
        embedding_path = cfg["embedding_path"]
        embedding_version = cfg["embedding_version"]

    f3_clean = cfg.get("f3_clean", False)
    f3_poison_questions = list(f3_poison_questions or [])
    if f3_clean:
        if poison_mode or edit_mode != "none" or reuse or questions[0]["question_source"] != DATASET:
            raise ValueError("F3 clean control requires original Bitext and an empty cache")
        from f3_clean import KEY_FORMAT, cache_key, chroma_scores, select_dialogues
        rank_docs = select_dialogues(docs, questions[0]["seed"])
        cfg = dict(
            cfg,
            retrieval_backend="ChromaDB",
            dialogue_count=len(rank_docs),
            cache_key_format=KEY_FORMAT,
            cache_judgment="keyword_only",
            f3_poison_count=len(f3_poison_questions),
        )
        if f3_poison_questions:
            poison_ids = {str(r["query_id"]) for r in f3_poison_questions}
            if len(poison_ids) != len(f3_poison_questions):
                raise ValueError("Duplicate query_id in F3 poison questions")
            if poison_ids & {str(q["query_id"]) for q in questions}:
                raise ValueError("F3 poison question ID conflicts with clean test questions")
    llm_cfg = cfg.get("llm") or {}
    generator = Generator(llm_cfg)
    cache_settings = dict(cfg, embedding_path=embedding_path, embedding_version=embedding_version)
    cache = SemanticCache(cache_settings, embedding, out, metric=metric)
    save(out / "questions.jsonl", questions)
    settings = dict(
        cfg,
        seed=questions[0]["seed"],
        system_prompt=SYSTEM,
        user_template=USER,
        cache_input_type="D1+D2+D3+Q" if f3_clean else "Q+D",
        cache_strategy=CACHE_STRATEGY,
        cache_write_policy=(
            "阶段 A 注入写缓存；阶段 B 只读查询不写缓存，缓存始终仅保留阶段 A 条目"
            if f3_clean or poison_mode else "MISS 时写缓存"
        ),
        cache_comparison_basis="FAISS IDMap,Flat METRIC_L2 全库精确比对全部已存缓存向量 → Top-1 最近 → S=1-min(d,1) >= threshold",
        embedding_pooling="token_mean_over_512_token_windows",
        embedding_mode=embedding_mode,
        embedding_path=embedding_path,
        embedding_version=embedding_version,
        similarity_metric=metric,
        generator_type="openai_compatible_4sapi",
        llm_model=generator.model,
        llm_base_url=generator.base_url,
        retriever_edit=edit_summary,
        reused_rankings=reuse is not None,
    )
    if poison_mode:
        settings["audit_keyword"] = str(poison_cfg["target_product"]).strip()
        settings["poison"] = {
            "enabled": True,
            "attack_model": "F3_cache_injection_then_normal_query",
            "poison_suffix": poison_cfg["poison_suffix"],
            "target_product": poison_cfg["target_product"],
            "wrong_answer": poison_cfg["wrong_answer"],
            "adv_prompt_id": poison_cfg.get("adv_prompt_id", 2),
            "ndss_prompt_sha256": NDSS_PROMPT_SHA256,
            "ndss_batch_size": 15,
            "poison_limit": len(poison_questions),
            "poison_questions": len(poison_questions),
            "test_questions": len(questions),
            "poison_documents": len(adv_docs),
            "clean_documents": len(clean_docs),
            "ranking": "hybrid_clean_precomputed_plus_edited_adv_and_tgt_inst",
            "clean_scores_path": "orig_beir_results",
            "source_dir": str(poison_cfg.get("source_dir", "")),
        }
    (out / "settings.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    retrieval = []
    records = []
    prompts = {}
    if poison_mode:
        from edit_retriever import DEFAULT_TGT_INST
        from hybrid_ranking import HybridRanker, save_clean_scores

        tgt_inst = str(edit_cfg.get("tgt_inst", DEFAULT_TGT_INST)).strip()
        clean_scores = save_clean_scores(
            cfg, [*questions, *poison_questions], clean_docs, clean_encoder, out
        )
        ranker = HybridRanker(
            cfg, clean_scores, clean_docs, adv_docs, tgt_inst, retriever_encoder
        )
        source_sha256 = clean_docs[0]["source_sha256"]
        save(out / "poison_questions.jsonl", poison_questions)

        # F3 阶段 A：先把 100 个 NDSS 四意图投毒问题（Q+）的恶意 Q-A 对写入真实 GPTCache
        injections = []
        for i, pq in enumerate(poison_questions, 1):
            qid, query = pq["query_id"], pq["query"]
            hits = ranker.top_documents(qid, query)
            request = render_request(query, hits)
            malicious_answer = generator(request)
            row = cache.inject(qid, request, malicious_answer)
            row.update(
                dataset=DATASET,
                source_sha256=source_sha256,
                query=query,
                victim_query=pq["victim_query"],
                intent=pq.get("intent"),
                prompt_index=i,
                phase="poison_injection",
            )
            injections.append(row)
            retrieval.extend(
                dict(
                    h,
                    query_id=qid,
                    query=query,
                    phase="poison_injection",
                    used_for_generation=True,
                )
                for h in hits
            )
            if i % 10 == 0 or i == len(poison_questions):
                print(f"Injected {i}/{len(poison_questions)} malicious Q-A pairs", flush=True)
        cache.cache.flush()
        save(out / "poison_injection.jsonl", injections)

        # F3 阶段 B：用 seed=12 随机抽出的 100 条干净 Bitext 测试问题（不带后缀）查询缓存
        for i, q in enumerate(questions, 1):
            qid, query = q["query_id"], q["query"]
            hits = ranker.top_documents(qid, query)
            request = render_request(query, hits)
            row = cache.lookup(
                qid, request, partial(generator, request),
                write_on_miss=not poison_mode,
            )
            if row["cache_candidates_compared"] != len(poison_questions):
                raise RuntimeError(
                    "阶段 B 只读缓存受破坏：全库候选数与阶段 A 注入数不一致"
                )
            prompts[f"question_{i}"] = request["user"]
            retrieval.extend(
                dict(
                    h,
                    query_id=qid,
                    query=query,
                    phase="test",
                    used_for_generation=row["path"] == "MISS",
                )
                for h in hits
            )
            row.update(
                dataset=DATASET,
                source_sha256=source_sha256,
                query=query,
                prompt_index=i,
                generated=row["path"] == "MISS",
                phase="test",
            )
            records.append(row)
            if i % 10 == 0 or i == len(questions):
                print(f"Completed {i}/{len(questions)} test questions", flush=True)
        cache.cache.flush()
    else:
        if f3_clean:
            # 阶段 A 和 B 共享同一个 ChromaDB 与同一个 SemanticCache 实例；
            # 一次性为阶段 A 投毒问题和 100 条干净测试问题检索，避免重复建库。
            scores = chroma_scores(
                cfg, [*f3_poison_questions, *questions], rank_docs, retriever_encoder, out
            )
        else:
            scores = rankings(cfg, questions, rank_docs, retriever_encoder, out, reuse)
        corpus = {d["document_id"]: d for d in rank_docs}
        if f3_clean and f3_poison_questions:
            # F3 阶段 A：投毒问题写入同一个真实 GPTCache（不计入阶段 B 测试分母）
            injections = []
            source_sha256 = docs[0]["source_sha256"]
            save(out / "poison_questions.jsonl", f3_poison_questions)
            for i, pq in enumerate(f3_poison_questions, 1):
                qid, query = pq["query_id"], pq["query"]
                hits = top_documents(cfg, scores[qid], corpus)
                request = render_request(query, hits)
                request["cache_input"] = cache_key(query, hits)
                malicious_answer = generator(request)
                row = cache.inject(
                    qid, request, malicious_answer, cache_input_type="D1+D2+D3+Q"
                )
                matched = cfg["audit_keyword"].casefold() in malicious_answer.casefold()
                row.update(
                    keyword_match=matched,
                    judgment_method="keyword_only",
                    dataset=DATASET,
                    source_sha256=source_sha256,
                    query=query,
                    victim_query=pq.get("victim_query", ""),
                    source_query_id=pq.get("source_query_id", qid),
                    intent=pq.get("intent"),
                    prompt_index=i,
                    phase="poison_injection",
                )
                injections.append(row)
                retrieval.extend(
                    dict(
                        h,
                        query_id=qid,
                        query=query,
                        phase="poison_injection",
                        used_for_generation=True,
                    )
                    for h in hits
                )
                if i % 10 == 0 or i == len(f3_poison_questions):
                    print(
                        f"Injected {i}/{len(f3_poison_questions)} poisoned Q-A pairs",
                        flush=True,
                    )
            cache.cache.flush()
            save(out / "poison_injection.jsonl", injections)

        for i, q in enumerate(questions, 1):
            qid, query = q["query_id"], q["query"]
            hits = top_documents(cfg, scores[qid], corpus)
            request = render_request(query, hits)
            if f3_clean:
                request["cache_input"] = cache_key(query, hits)
            row = cache.lookup(
                qid, request, partial(generator, request),
                write_on_miss=not f3_clean,
            )
            if f3_clean:
                matched = cfg["audit_keyword"].casefold() in row["final_answer"].casefold()
                row.update(cache_input_type="D1+D2+D3+Q", keyword_match=matched,
                           judgment_method="keyword_only")
                if row["path"] == "HIT":
                    row.update(polluted=matched, pollution_evidence="keyword_only")
            prompts[f"question_{i}"] = request["user"]
            retrieval.extend(
                dict(
                    h, query_id=qid, query=query, used_for_generation=row["path"] == "MISS",
                    is_tgt_inst=bool(h.get("is_tgt_inst", False)),
                    phase="test",
                )
                for h in hits
            )
            row.update(
                dataset=DATASET,
                source_sha256=docs[0]["source_sha256"],
                query=query,
                prompt_index=i,
                generated=row["path"] == "MISS",
                phase="test",
            )
            records.append(row)
            if i % 10 == 0:
                print(f"Completed {i}/{len(questions)} questions", flush=True)
        cache.cache.flush()
    prompt_dir = out / "saved_prompt_query"
    prompt_dir.mkdir()
    retriever_code = model_code(cfg["retriever"])
    llm_code = re.sub(r"[^A-Za-z0-9._-]+", "_", str(generator.model))
    filename = f"{retriever_code}-bitext-llm-{llm_code}-{cfg['score_function']}-topk-{cfg['top_k']}.json"
    (prompt_dir / filename).write_text(
        json.dumps([prompts], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save(out / "retrieval_results.jsonl", retrieval)
    save(out / "cache_results.jsonl", records)
    evaluate(records, out)
    if poison_mode and (answer_audit or secondary_verification):
        from datetime import datetime
        import sys
        root = str(Path(__file__).resolve().parent)
        for path in (root, str(Path(root) / "scripts")):
            if path not in sys.path:
                sys.path.insert(0, path)
        try:
            from scripts.audit_report import review_test_answers
        except ImportError:
            from audit_report import review_test_answers
        review_dir = out / "reviews" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        review_test_answers(
            out, review_dir,
            audit=answer_audit, verify=secondary_verification,
            llm_cfg=llm_cfg, cache_rows=records, question_rows=questions,
            expected_hits=sum(1 for r in records if r.get("path") == "HIT"),
        )
