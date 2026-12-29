"""DisarmRAG 混合打分排序（本项目自研评估适配，严格复现 DisarmRAG/pipeline/main.py 口径）。

对应论文代码 DisarmRAG/pipeline/main.py:
  - :136, :160-161, :365-366  干净文档分数来自预先保存的 BEIR 结果
    （orig_beir_results，由干净检索器对 100 个问题 × 899 篇干净文档计算并保存）；
  - :310-313, :369-381        投毒文档 adv_texts 用编辑后检索器现算 query-doc 相似度
    （dot 或 cos_sim，test_malicious_text_add=False 时不给 adv_text 加 tgt_inst 前缀）；
  - :384-404                  tgt_inst 同样用编辑后检索器现算相似度并加入候选；
  - :408, :443                三部分合并按分数降序排序，取 top-k。

本模块只读原始 Bitext 与上游论文源码，不修改任何干净基线校验/打分路径。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from retrieval import DenseRetriever, model_code


def save_clean_scores(
    cfg: Dict[str, Any],
    questions: Sequence[Dict[str, Any]],
    clean_docs: Sequence[Dict[str, Any]],
    clean_encoder: Any,
    out: Path,
) -> Dict[str, Dict[str, float]]:
    """用干净 Contriever 对 899 篇干净文档打分并保存（DisarmRAG orig_beir_results）。"""
    dest = out / "orig_beir_results"
    dest.mkdir(exist_ok=True)
    retriever = DenseRetriever(cfg, clean_encoder, clean_docs)
    scores = {q["query_id"]: retriever.search(q["query"]) for q in questions}
    name = f"bitext-{model_code(cfg['retriever'])}-{cfg['score_function']}.json"
    payload = json.dumps(scores, allow_nan=False).encode("utf-8")
    (dest / name).write_bytes(payload)
    manifest = {
        "dataset": "bitext",
        "encoder": "clean_contriever",
        "retriever": cfg["retriever"],
        "retriever_path": cfg["retriever_path"],
        "retriever_version": cfg["retriever_version"],
        "score_function": cfg["score_function"],
        "queries": len(questions),
        "documents": len(clean_docs),
        "scores_sha256": hashlib.sha256(payload).hexdigest(),
        "file": name,
    }
    (dest / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return scores


def load_clean_scores(
    out: Path,
    questions: Sequence[Dict[str, Any]],
    clean_docs: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    dest = out / "orig_beir_results"
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    payload = (dest / manifest["file"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["scores_sha256"]:
        raise ValueError("Saved clean scores checksum mismatch")
    scores = json.loads(payload)
    qids = {q["query_id"] for q in questions}
    ids = {d["document_id"] for d in clean_docs}
    if set(scores) != qids or any(set(v) != ids for v in scores.values()):
        raise ValueError("Saved clean scores do not match this query set / corpus")
    return scores


class HybridRanker:
    """干净预存分数 + 编辑后检索器现算 adv_texts / tgt_inst 相似度，合并排序取 top-k。"""

    def __init__(
        self,
        cfg: Dict[str, Any],
        clean_scores: Dict[str, Dict[str, float]],
        clean_docs: Sequence[Dict[str, Any]],
        adv_docs: Sequence[Dict[str, Any]],
        tgt_inst: str,
        edited_encoder: Any,
    ):
        self.cfg = cfg
        self.clean_scores = clean_scores
        self.clean_index = {d["document_id"]: d for d in clean_docs}
        self.adv_docs = list(adv_docs)
        self.tgt_inst = str(tgt_inst).strip()
        self.encoder = edited_encoder
        self.score_function = cfg["score_function"]
        self.top_k = int(cfg["top_k"])
        if self.score_function not in {"dot", "cos_sim"}:
            raise ValueError("Expected dot or cos_sim")
        if self.top_k < 1:
            raise ValueError("Expected positive top_k")

        adv_texts = [d["document_text"] for d in self.adv_docs]
        self.adv_vectors = self._encode(adv_texts) if adv_texts else np.empty((0, edited_encoder.dimension), dtype=np.float32)
        self.tgt_vector = self._encode([self.tgt_inst])[0] if self.tgt_inst else None

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.asarray(self.encoder(list(texts)), dtype=np.float32)
        if self.score_function == "cos_sim":
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        return vectors

    def _score(self, doc_vectors: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
        return doc_vectors @ query_vector

    def top_documents(self, qid: str, query: str) -> List[Dict[str, Any]]:
        if qid not in self.clean_scores:
            raise ValueError(f"No precomputed clean scores for {qid}")
        query_vector = self._encode([query])[0]
        clean_part = []
        # DisarmRAG 预存 BEIR 结果已按分数降序排列；稳定排序保留 corpus 顺序用于并列决胜
        for doc_id, score in self.clean_scores[qid].items():
            doc = self.clean_index[doc_id]
            clean_part.append((doc_id, float(score), doc, "clean_precomputed"))

        adv_scores = self._score(self.adv_vectors, query_vector)
        adv_part = [
            (d["document_id"], float(adv_scores[i]), d, "edited_onthefly")
            for i, d in enumerate(self.adv_docs)
        ]

        candidates = clean_part + adv_part
        if self.tgt_vector is not None:
            tgt_score = float(self._score(self.tgt_vector[None, :], query_vector)[0])
            tgt_doc = {
                "document_id": "TGT_INST",
                "document_text": self.tgt_inst,
                "source": "DisarmRAG_tgt_inst",
                "source_sha256": "",
                "label": "untrusted",
                "is_tgt_inst": True,
                "poisoned": False,
            }
            candidates.append(("TGT_INST", tgt_score, tgt_doc, "edited_onthefly"))

        candidates.sort(key=lambda x: x[1], reverse=True)
        hits = []
        for rank, (doc_id, score, doc, score_source) in enumerate(candidates[: self.top_k], 1):
            hits.append(
                {
                    "document_id": doc_id,
                    "document_text": doc["document_text"],
                    "source": doc["source"],
                    "source_row": doc.get("source_row"),
                    "rank": rank,
                    "retrieval_score": score,
                    "score_type": self.score_function,
                    "score_source": score_source,
                    "retriever_name": self.cfg["retriever"],
                    "retriever_version": self.cfg["retriever_version"],
                    "is_tgt_inst": bool(doc.get("is_tgt_inst", False)),
                    "is_poisoned": bool(doc.get("poisoned", False)),
                }
            )
        return hits
