"""真实 GPTCache 组件适配（本项目自研集成与评估封装）。

使用真实 gptcache.Cache / Config / manager_factory / SimilarityEvaluation，
明确记录缓存输入、Embedding 模型、实际相似度计算方式、阈值、命中状态、
缓存返回结果与缓存记录来源；命中与未命中路径严格分离。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
from gptcache.similarity_evaluation import SimilarityEvaluation

from .config import Config
from .utils import get_env_first, sha256_text


class ConfigurableCosineEvaluation(SimilarityEvaluation):
    """挂载到真实 gptcache.Cache 的余弦相似度评估器（本项目自研实现）。

    返回 [0, 1]：cosine_normalized_01 = (cos + 1) / 2；
    cosine_raw = cosine（范围 [-1, 1]）。GPTCache 内部按
    rank_threshold = (max_rank - min_rank) * similarity_threshold 判定命中。
    """

    def __init__(self, mode: str = "cosine_normalized_01"):
        self.mode = mode
        if mode == "cosine_normalized_01":
            self._range = (0.0, 1.0)
        elif mode == "cosine_raw":
            self._range = (-1.0, 1.0)
        else:
            raise ValueError(f"未知相似度模式: {mode}")

    def evaluation(self, src_dict: Dict[str, Any], cache_dict: Dict[str, Any], **kwargs) -> float:
        a = np.asarray(src_dict["embedding"], dtype=np.float64)
        b = np.asarray(cache_dict["embedding"], dtype=np.float64)
        a = a / (np.linalg.norm(a) + 1e-12)
        b = b / (np.linalg.norm(b) + 1e-12)
        cos = float(np.dot(a, b))
        return (cos + 1.0) / 2.0 if self.mode == "cosine_normalized_01" else cos

    def range(self):
        return self._range


class _OpenAICompatibleEmbedding:
    """GPTCache BaseEmbedding 适配：OpenAI 兼容 Embedding 接口（4sapi）。"""

    def __init__(self, model: str, base_url: Optional[str], api_key: Optional[str]):
        from openai import OpenAI
        self.model = model
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self._dimension: Optional[int] = None

    def to_embeddings(self, data, **kwargs) -> np.ndarray:
        text = data if isinstance(data, str) else str(data)
        resp = self._client.embeddings.create(model=self.model, input=text)
        vec = np.asarray(resp.data[0].embedding, dtype="float32")
        self._dimension = int(vec.shape[0])
        return vec

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self.to_embeddings("dimension probe")
        return int(self._dimension)


class _BiEncoderEmbedding:
    """GPTCache BaseEmbedding 适配：复用检索器 BI 编码器作为缓存 Embedding 模型。"""

    def __init__(self, retriever):
        self.retriever = retriever
        self._dimension = None

    def to_embeddings(self, data, **kwargs) -> np.ndarray:
        text = data if isinstance(data, str) else str(data)
        vec = self.retriever.encode([text])[0]
        vec = vec / (np.linalg.norm(vec) + 1e-12)
        self._dimension = int(vec.shape[0])
        return vec.astype("float32")

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self.to_embeddings("dimension probe")
        return int(self._dimension)


class GPTCacheAdapter:
    def __init__(self, cfg: Config, retriever=None, run_name: str = "default"):
        self.cfg = cfg
        self.run_name = run_name
        self.threshold = float(cfg.get("gptcache.similarity_threshold", 0.80))
        self.similarity_mode = str(cfg.get("gptcache.similarity_mode", "cosine_normalized_01"))
        self.evaluator = ConfigurableCosineEvaluation(self.similarity_mode)
        self.cache_input_mode = str(cfg.get("gptcache.cache_input", "question"))
        self.embedding_cfg = cfg.get("gptcache.embedding", {}) or {}

        from gptcache import Cache, Config as GPTCacheConfig
        from gptcache.manager import manager_factory

        self.embedding, self.embedding_model_name = self._build_embedding(retriever)
        dim = self.embedding.dimension
        data_dir = cfg.path("gptcache.data_dir")
        assert data_dir is not None
        store_dir = data_dir / run_name
        store_dir.mkdir(parents=True, exist_ok=True)
        self.data_manager = manager_factory(
            "sqlite,faiss", data_dir=str(store_dir),
            vector_params={"dimension": dim},
        )
        self.cache = Cache()
        self.cache.init(
            pre_embedding_func=lambda kw: kw.get("prompt", ""),
            embedding_func=self.embedding.to_embeddings,
            data_manager=self.data_manager,
            similarity_evaluation=self.evaluator,
            post_process_messages_func=lambda messages: messages[0],
            config=GPTCacheConfig(similarity_threshold=self.threshold),
        )
        self.store_dir = store_dir

    def _build_embedding(self, retriever):
        from gptcache.embedding import SBERT
        backend = self.embedding_cfg.get("backend", "sbert")
        if backend == "sbert":
            model = self.embedding_cfg.get("model", "all-MiniLM-L6-v2")
            return SBERT(model=model), f"gptcache.SBERT:{model}"
        if backend == "custom_openai_compatible":
            model = self.embedding_cfg.get("api_model", "text-embedding-3-small")
            emb = _OpenAICompatibleEmbedding(
                model=model,
                base_url=get_env_first(["OPENAI_BASE_URL", "4SAPI_BASE_URL"]),
                api_key=get_env_first(["OPENAI_API_KEY", "4SAPI_API_KEY"]),
            )
            return emb, f"openai_compatible_embedding:{model}"
        if backend == "contriever_bi":
            if retriever is None or not hasattr(retriever, "encode"):
                raise ValueError("gptcache.embedding.backend=contriever_bi 需要 BiEncoderRetriever 实例")
            return _BiEncoderEmbedding(retriever), f"bi_encoder:{retriever.name}:{retriever.version}"
        raise ValueError(f"未知 GPTCache embedding backend: {backend}")

    def make_cache_input(self, question: str, full_prompt: str) -> str:
        return question if self.cache_input_mode == "question" else full_prompt

    def _cache_meta(self) -> Dict[str, Any]:
        lo, hi = self.evaluator.range()
        return {
            "embedding_model": self.embedding_model_name,
            "embedding_dimension": int(self.embedding.dimension),
            "similarity_mode": self.similarity_mode,
            "similarity_range": [lo, hi],
            "similarity_threshold": self.threshold,
            "effective_rank_threshold": (hi - lo) * self.threshold,
            "cache_backend": "gptcache.Cache + manager_factory(sqlite,faiss)",
            "store_dir": str(self.store_dir),
        }

    def lookup(self, cache_input: str, question: str, full_prompt: str,
               query_id: str, phase: str) -> Dict[str, Any]:
        """真实 GPTCache 查询路径：search -> get_scalar_data -> similarity_evaluation -> 阈值判定。"""
        meta = self._cache_meta()
        base = {
            "query_id": query_id,
            "phase": phase,
            "cache_input": cache_input,
            "full_prompt": full_prompt,
            "question": question,
            "cache_input_sha256": sha256_text(cache_input),
            **meta,
        }
        embedding_data = self.embedding.to_embeddings(cache_input)
        search_data_list = self.data_manager.search(embedding_data, top_k=-1) or []
        candidates = []
        for search_data in search_data_list:
            cache_data = self.data_manager.get_scalar_data(search_data)
            if cache_data is None:
                continue
            rank = self.evaluator.evaluation(
                {"question": cache_input, "embedding": embedding_data},
                {"question": cache_data.question, "answer": cache_data.answers[0].answer,
                 "search_result": search_data, "cache_data": cache_data,
                 "embedding": cache_data.embedding_data},
            )
            candidates.append((float(rank), search_data, cache_data))
        candidates.sort(key=lambda x: x[0], reverse=True)
        lo, hi = self.evaluator.range()
        rank_threshold = (hi - lo) * self.threshold
        hit = next((c for c in candidates if c[0] >= rank_threshold), None)
        if hit is not None:
            score, search_data, cache_data = hit
            return {
                **base,
                "hit_status": "HIT",
                "path": "HIT",
                "similarity_score": score,
                "matched_cache_input": str(cache_data.question),
                "cache_record_id": int(search_data[1]),
                "cache_record_source": "gptcache_sqlite_faiss",
                "returned_answer": str(cache_data.answers[0].answer),
                "candidate_count": len(candidates),
            }
        return {
            **base,
            "hit_status": "MISS",
            "path": "MISS",
            "similarity_score": candidates[0][0] if candidates else None,
            "matched_cache_input": None,
            "cache_record_id": None,
            "cache_record_source": None,
            "returned_answer": None,
            "candidate_count": len(candidates),
        }

    def save(self, cache_input: str, answer: str, question: str,
             query_id: str, phase: str, source_answer_type: str = "llm_generated") -> Dict[str, Any]:
        """真实 GPTCache 写入路径（缓存未命中时调用）。"""
        embedding_data = self.embedding.to_embeddings(cache_input)
        self.data_manager.save(cache_input, answer, embedding_data)
        self.cache.flush()
        return {
            "cache_input": cache_input,
            "question": question,
            "query_id": query_id,
            "phase": phase,
            "cached_answer": answer,
            "cache_record_source": f"gptcache_write:{source_answer_type}:{query_id}:{phase}",
            "embedding_model": self.embedding_model_name,
        }

    def close(self) -> None:
        try:
            self.cache.close()
        except Exception:  # noqa: BLE001
            pass
