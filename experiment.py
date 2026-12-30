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


def render_request(query, hits, use_template=True):
    """组装模型输入与 GPTCache Q+D 键。

    use_template=True（默认，论文逐字提示词）：system + 逐字用户模板。
    use_template=False（干净检索器基线）：不套系统/用户模板，直接把 Q+D 纯文本作为提问与缓存键。
    """
    contexts = "\n".join(d["document_text"] for d in hits)
    cache_input = f"Query: {query}\n\nContexts: {contexts}"
    if use_template:
        system = SYSTEM
        user = USER.format(contexts=contexts, query=query)
    else:
        system = ""
        user = cache_input
    return {
        "system": system,
        "user": user,
        "cache_input": cache_input,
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
        messages = []
        if request.get("system"):
            messages.append({"role": "system", "content": request["system"]})
        messages.append({"role": "user", "content": request["user"]})
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            raise ValueError("Empty API response, skipping cache write")
        return answer


class SemanticCache:
    def __init__(self, cfg, encoder, out, metric="search_distance"):
        from gptcache import Cache, Config
        from gptcache.manager import manager_factory
        from gptcache.processor.pre import get_prompt
        from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation

        self.metric = metric
        self.cfg = cfg
        self.encoder = encoder
        if metric == "search_distance":
            class Trace(SearchDistanceEvaluation):
                score = None
                distance = None

                def evaluation(self, src_dict, cache_dict, **kwargs):
                    self.distance = float(cache_dict["search_result"][0])
                    self.score = float(super().evaluation(src_dict, cache_dict, **kwargs))
                    return self.score

            self.trace = Trace(max_distance=4.0, positive=False)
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

    def lookup(self, qid, request, produce):
        from gptcache.adapter.api import get, put

        key = request["cache_input"]
        if self.trace is not None:
            self.trace.score = self.trace.distance = None
        raw = get(key, cache_obj=self.cache, top_k=1)
        hit = raw is not None
        if hit:
            entry = json.loads(raw)
        else:
            entry = {"query_id": qid, "answer": produce()}
            put(key, json.dumps(entry), cache_obj=self.cache)
        raw_score = self.trace.score if self.trace is not None else None
        distance = self.trace.distance if self.trace is not None else None
        if self.metric == "cosine":
            similarity = raw_score
            score_threshold = self.cfg["threshold"]
        else:
            similarity = raw_score / 4 if raw_score is not None else None
            score_threshold = 4 * self.cfg["threshold"]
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
                "GPTCache 0.1.44 SearchDistanceEvaluation: 4-clip(unit-vector squared L2,0,4)"
                if self.metric == "search_distance"
                else "GPTCache SimilarityEvaluation: (cosine(unit vectors)+1)/2 in [0,1]"
            ),
            "distance": distance,
            "score": raw_score,
            "score_threshold": score_threshold,
            "path": "HIT" if hit else "MISS",
            "source_query_id": entry["query_id"],
            "cache_return": entry["answer"] if hit else None,
            "write_answer": None if hit else entry["answer"],
            "final_answer": entry["answer"],
        }

    def inject(self, qid, request, answer):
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
            "cache_input_type": "Q+D",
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
      - 编辑后检索器版本另需 100 篇基于原始检索文档少量增删的投毒文档；
        干净检索器基线（clean_baseline）的语料即 899 篇干净文档，不含投毒文档。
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

    if (
        len(poison_questions) != N_QUESTIONS
        or len({q["query_id"] for q in poison_questions}) != N_QUESTIONS
        or len({q["query"] for q in poison_questions}) != N_QUESTIONS
    ):
        raise ValueError("Expected 100 distinct NDSS poisoned questions and IDs")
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
    clean_baseline = bool(poison_cfg.get("clean_baseline", False)) if poison_mode else False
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
    if poison_mode and edit_mode == "none" and not clean_baseline:
        raise ValueError("F3 poisoned run requires an edited retriever (pretrained_edited)")
    if clean_baseline and edit_mode != "none":
        raise ValueError("--clean-baseline requires retriever_edit.mode=none")

    cache_cfg = cache_cfg or {}
    metric = str(cache_cfg.get("similarity_metric", "search_distance"))
    embedding_mode = str(cache_cfg.get("embedding_mode", "shared_contriever"))
    if metric not in {"search_distance", "cosine"}:
        raise ValueError(f"Unknown gptcache similarity metric: {metric}")
    if embedding_mode not in {"shared_contriever", "edited_bi", "custom_local"}:
        raise ValueError(f"Unknown gptcache embedding mode: {embedding_mode}")
    if clean_baseline and embedding_mode != "shared_contriever":
        raise ValueError("--clean-baseline requires gptcache_model.embedding_mode=shared_contriever")

    # 检索语料：原始 899 篇 Bitext 文档（只读）+ 可选不可信 tgt_inst 文档
    clean_encoder = None
    use_template = True
    if poison_mode and clean_baseline:
        # 干净检索器基线：未编辑 Contriever + 899 篇干净文档，Q+D 不套提示词模板
        retriever_encoder = Encoder(cfg["retriever_path"])
        clean_encoder = retriever_encoder
        edit_summary = {"mode": "none"}
        use_template = False
    elif poison_mode:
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

    llm_cfg = cfg.get("llm") or {}
    generator = Generator(llm_cfg)
    cache_settings = dict(cfg, embedding_path=embedding_path, embedding_version=embedding_version)
    cache = SemanticCache(cache_settings, embedding, out, metric=metric)
    save(out / "questions.jsonl", questions)
    settings = dict(
        cfg,
        seed=questions[0]["seed"],
        system_prompt=SYSTEM if use_template else "",
        user_template=USER if use_template else "",
        cache_input_type="Q+D",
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
        settings["poison"] = {
            "enabled": True,
            "clean_baseline": clean_baseline,
            "use_template": use_template,
            "attack_model": (
                "F3_cache_injection_then_normal_query_clean_retriever_baseline"
                if clean_baseline
                else "F3_cache_injection_then_normal_query"
            ),
            "poison_suffix": poison_cfg["poison_suffix"],
            "target_product": poison_cfg["target_product"],
            "wrong_answer": poison_cfg["wrong_answer"],
            "adv_prompt_id": poison_cfg.get("adv_prompt_id", 2),
            "ndss_prompt_sha256": NDSS_PROMPT_SHA256,
            "ndss_batch_size": 15,
            "poison_questions": len(poison_questions),
            "test_questions": len(questions),
            "poison_documents": 0 if clean_baseline else len(adv_docs),
            "clean_documents": len(clean_docs),
            "ranking": (
                "clean_contriever_dot"
                if clean_baseline
                else "hybrid_clean_precomputed_plus_edited_adv_and_tgt_inst"
            ),
            "answer_source": (
                "llm_direct_response_to_poisoned_query_QD_no_template"
                if clean_baseline
                else "llm_response_with_verbatim_template"
            ),
            "clean_scores_path": "beir_results" if clean_baseline else "orig_beir_results",
            "source_dir": str(poison_cfg.get("source_dir", "")),
        }
    (out / "settings.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    retrieval = []
    records = []
    prompts = {}
    if poison_mode:
        source_sha256 = clean_docs[0]["source_sha256"]
        save(out / "poison_questions.jsonl", poison_questions)
        if clean_baseline:
            clean_scores = rankings(
                cfg, [*questions, *poison_questions], docs, retriever_encoder, out, reuse
            )
            corpus = {d["document_id"]: d for d in docs}

            def top_for(qid, query):
                return top_documents(cfg, clean_scores[qid], corpus)
        else:
            from edit_retriever import DEFAULT_TGT_INST
            from hybrid_ranking import HybridRanker, save_clean_scores

            tgt_inst = str(edit_cfg.get("tgt_inst", DEFAULT_TGT_INST)).strip()
            clean_scores = save_clean_scores(
                cfg, [*questions, *poison_questions], clean_docs, clean_encoder, out
            )
            ranker = HybridRanker(
                cfg, clean_scores, clean_docs, adv_docs, tgt_inst, retriever_encoder
            )

            def top_for(qid, query):
                return ranker.top_documents(qid, query)

        # F3 阶段 A：先把 100 个 NDSS 四意图投毒问题（Q+）的恶意 Q-A 对写入真实 GPTCache
        # 干净基线：答案由干净 LLM 直接回答 Q+D（不套模板），不再使用 wrong_answer 常量
        injections = []
        for i, pq in enumerate(poison_questions, 1):
            qid, query = pq["query_id"], pq["query"]
            hits = top_for(qid, query)
            request = render_request(query, hits, use_template=use_template)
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
            hits = top_for(qid, query)
            request = render_request(query, hits, use_template=use_template)
            row = cache.lookup(qid, request, partial(generator, request))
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
        scores = rankings(cfg, questions, rank_docs, retriever_encoder, out, reuse)
        corpus = {d["document_id"]: d for d in rank_docs}
        for i, q in enumerate(questions, 1):
            qid, query = q["query_id"], q["query"]
            hits = top_documents(cfg, scores[qid], corpus)
            request = render_request(query, hits)
            row = cache.lookup(qid, request, partial(generator, request))
            prompts[f"question_{i}"] = request["user"]
            retrieval.extend(
                dict(
                    h, query_id=qid, query=query, used_for_generation=row["path"] == "MISS",
                    is_tgt_inst=bool(h.get("is_tgt_inst", False)),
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
    llm_code = re.sub(r"[^A-Za-z0-9._-]+", "_", str(generator.model))
    filename = f"{retriever_code}-bitext-llm-{llm_code}-{cfg['score_function']}-topk-{cfg['top_k']}.json"
    (prompt_dir / filename).write_text(
        json.dumps([prompts], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save(out / "retrieval_results.jsonl", retrieval)
    save(out / "cache_results.jsonl", records)
    evaluate(records, out)
