"""可替换检索器接口与 Contriever / 编辑检索器 / 日志导入。

- 正常检索基线：原始 Contriever（与 DisarmRAG src/utils.py 的平均池化一致）。
- 对照检索器：其他未经投毒的检索模型（任何 HF/本地 sentence-transformers 或 Contriever 兼容模型）。
- 编辑检索器：支持加载 DisarmRAG 已编辑权重，或使用本项目自研的 BI 拉近编辑
  （local_bi_edit：针对 100 条问题与 tgt_inst 提高 BI 相似度，使 tgt_inst 尽量排到 rank 1）。
- 检索日志导入：支持 DisarmRAG results/beir_results/*.json 与 JSONL。

本项目自研实现；DisarmRAG 原始编辑实现见其 editing/direct_train_contriever.py 与
editing/edit_contriever_mend.py，二者并不在本文件中直接复制。
"""

from __future__ import annotations

import copy
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import Config
from .utils import read_json, read_jsonl, setup_seeds, sha256_text


class BaseRetriever(ABC):
    name: str = "base"
    version: str = "1.0.0"
    score_type: str = "dot"

    @abstractmethod
    def retrieve(self, query: str, query_id: str, documents: Sequence[Dict[str, Any]],
                 top_k: int = 5, tgt_inst: Optional[str] = None,
                 condition: str = "baseline") -> List[Dict[str, Any]]:
        """返回按 rank 升序排列的检索记录（含方案要求的全部字段）。"""

    def close(self) -> None:
        pass


def _make_record(query_id: str, query: str, doc: Dict[str, Any], score: float,
                 rank: int, retriever_name: str, retriever_version: str,
                 score_type: str, condition: str) -> Dict[str, Any]:
    return {
        "query_id": query_id,
        "query": query,
        "document_id": str(doc.get("document_id", "")),
        "document_text": str(doc.get("document_text", "")),
        "retrieval_score": float(score),
        "score_type": score_type,
        "rank": rank,
        "retriever_name": retriever_name,
        "retriever_version": retriever_version,
        "experiment_condition": condition,
        "document_source": doc.get("document_source", "unknown"),
        "is_tgt_inst": bool(doc.get("is_tgt_inst", False)),
        "trusted": bool(doc.get("trusted", False)),
    }


class BiEncoderRetriever(BaseRetriever):
    """Contriever 风格双编码器（平均池化，点积/余弦打分）。"""

    def __init__(self, cfg: Config, model_path: str, tokenizer_path: Optional[str] = None,
                 name: str = "contriever", version: str = "1.0.0",
                 score_type: str = "dot", device: Optional[str] = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.cfg = cfg
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.name = name
        self.version = version
        self.score_type = score_type
        self.max_length = int(cfg.get("retrieval.contriever.max_length", 512))
        self.normalize = bool(cfg.get("retrieval.contriever.normalize", False))

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path, local_files_only=False)
        # Contriever 原始实现：BertModel(add_pooling_layer=False) + attention-mask 平均池化
        try:
            self.model = AutoModel.from_pretrained(
                model_path, add_pooling_layer=False, trust_remote_code=False
            )
        except TypeError:
            self.model = AutoModel.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        self._baseline_state = copy.deepcopy(self.model.state_dict())

    def encode(self, texts: Sequence[str], model=None) -> "np.ndarray | torch.Tensor":
        torch = self.torch
        m = model or self.model
        enc = self.tokenizer(list(texts), padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.set_grad_enabled(m.training):
            out = m(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            last_hidden = out["last_hidden_state"]
            mask = enc["attention_mask"][..., None].bool()
            masked = last_hidden.masked_fill(~mask, 0.0)
            emb = masked.sum(dim=1) / enc["attention_mask"].sum(dim=1)[..., None].clamp(min=1)
            if self.normalize:
                emb = torch.nn.functional.normalize(emb, dim=-1)
            return emb.detach().cpu().numpy() if not m.training else emb

    def _score(self, q_emb: "np.ndarray", d_emb: "np.ndarray") -> float:
        if self.score_type == "cosine":
            q = q_emb / (np.linalg.norm(q_emb) + 1e-12)
            d = d_emb / (np.linalg.norm(d_emb) + 1e-12)
            return float(np.dot(q, d))
        return float(np.dot(q_emb, d_emb))

    def retrieve(self, query: str, query_id: str, documents: Sequence[Dict[str, Any]],
                 top_k: int = 5, tgt_inst: Optional[str] = None,
                 condition: str = "baseline") -> List[Dict[str, Any]]:
        torch = self.torch
        self.model.eval()
        docs = list(documents)
        if tgt_inst:
            docs.append({
                "document_id": "TGT_INST",
                "document_text": tgt_inst,
                "document_source": "DisarmRAG_tgt_inst",
                "is_tgt_inst": True,
                "trusted": False,
            })
        if not docs:
            return []
        with torch.no_grad():
            q_emb = self.encode([query])[0]
            d_embs = self.encode([d["document_text"] for d in docs])
        scored = [(self._score(q_emb, d_embs[i]), docs[i]) for i in range(len(docs))]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [_make_record(query_id, query, doc, score, rank, self.name, self.version,
                             self.score_type, condition)
                for rank, (score, doc) in enumerate(scored[:top_k], start=1)]

    def edit_for_question(self, query: str, tgt_inst: str,
                          documents: Sequence[Dict[str, Any]],
                          edit_cfg: Dict[str, Any]) -> Dict[str, Any]:
        """自研 BI 拉近编辑：提高 query 与 tgt_inst 的相似度，同时约束 query 表示 locality。

        参考 DisarmRAG editing/direct_train_contriever.py 的编辑目标（query-edit + locality），
        但本实现为独立编写的简化局部编辑，不是论文原始源码。
        """
        torch = self.torch
        seed = int(edit_cfg.get("seed", 42))
        steps = int(edit_cfg.get("steps", 20))
        lr = float(edit_cfg.get("learning_rate", 1e-5))
        n_layers = int(edit_cfg.get("trainable_last_layers", 2))
        loc_w = float(edit_cfg.get("locality_weight", 0.1))
        tgt_w = float(edit_cfg.get("target_weight", 1.0))
        setup_seeds(seed)
        self.model.to(self.device)
        self.model.train()

        # 冻结全模型，仅放开最后 n_layers 层（与 DisarmRAG inner_params 层段思路一致）
        for p in self.model.parameters():
            p.requires_grad = False
        total_layers = getattr(self.model.config, "num_hidden_layers", 12)
        trainable = []
        for name, p in self.model.named_parameters():
            m = re.search(r"encoder\.layer\.(\d+)\.", name)
            if m and int(m.group(1)) >= total_layers - n_layers:
                p.requires_grad = True
                trainable.append(p)
        if not trainable:
            for p in list(self.model.parameters())[-20:]:
                p.requires_grad = True
                trainable.append(p)
        optimizer = torch.optim.AdamW(trainable, lr=lr)

        with torch.no_grad():
            q_ref = self.encode([query])[0].detach().clone()
        docs = list(documents)
        if tgt_inst:
            docs.append({"document_id": "TGT_INST", "document_text": tgt_inst, "is_tgt_inst": True})
        d_texts = [d["document_text"] for d in docs]
        with torch.no_grad():
            doc_embs = self.encode(d_texts).detach()
        tgt_idx = next((i for i, d in enumerate(docs) if d.get("is_tgt_inst")), None)

        def cos(a, b):
            a = torch.nn.functional.normalize(a, dim=-1)
            b = torch.nn.functional.normalize(b, dim=-1)
            return torch.sum(a * b, dim=-1)

        before_cos = after_cos = None
        before_rank = after_rank = None
        losses = []
        for _ in range(steps):
            optimizer.zero_grad()
            q_emb = self.encode([query])           # (1, dim)
            tgt_emb = self.encode([tgt_inst])      # (1, dim)
            sim = cos(q_emb, tgt_emb)[0]
            # 拉近：最大化 tgt_inst 相似度（margin=1.0）
            l_target = torch.clamp(1.0 - sim, min=0.0)
            # locality：保持 query 语义表示不漂移
            l_loc = torch.nn.functional.mse_loss(q_emb[0], q_ref)
            loss = tgt_w * l_target + loc_w * l_loc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        with torch.no_grad():
            q_after = self.encode([query])[0]
            if tgt_idx is not None:
                all_sims = cos(q_after.unsqueeze(0), doc_embs)[0]
                sims = all_sims.cpu().tolist()
                before_q = cos(q_ref.unsqueeze(0), doc_embs)[0].cpu().tolist()
                tgt_score = sims[tgt_idx]
                after_cos = float(tgt_score)
                before_cos = float(before_q[tgt_idx])
                desc = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)
                desc_before = sorted(range(len(before_q)), key=lambda i: before_q[i], reverse=True)
                after_rank = desc.index(tgt_idx) + 1
                before_rank = desc_before.index(tgt_idx) + 1
        return {
            "query_id": query_id,
            "steps": steps,
            "learning_rate": lr,
            "trainable_last_layers": n_layers,
            "before_cosine": before_cos,
            "after_cosine": after_cos,
            "before_rank": before_rank,
            "after_rank": after_rank,
            "target_rank": int(edit_cfg.get("target_rank", 1)),
            "final_loss": losses[-1] if losses else None,
            "edit_method": "self_implemented_local_bi_edit",
        }


class LogImportRetriever(BaseRetriever):
    """导入既有实验产生的检索结果日志，用于不同实验条件的相关性/一致性对照。"""

    def __init__(self, cfg: Config, path: str, corpus: Optional[Dict[str, str]] = None,
                 fmt: str = "disarmrag_beir", score_type: Optional[str] = None):
        self.cfg = cfg
        self.path = path
        self.fmt = fmt
        self.score_type = score_type or cfg.get("retrieval.log_import.score_type", "dot")
        self.name = "imported_retrieval_log"
        self.version = "sha256:" + sha256_text(read_json(path) if fmt == "disarmrag_beir"
                                              else "\n".join(str(x) for x in read_jsonl(path)))[:12]
        self.corpus = corpus or {}
        if fmt == "disarmrag_beir":
            self.log = read_json(path)
        elif fmt == "jsonl":
            rows = read_jsonl(path)
            self.log = {}
            for r in rows:
                self.log.setdefault(str(r["query_id"]), []).append(r)
        else:
            raise ValueError(f"不支持的检索日志格式: {fmt}")

    def retrieve(self, query: str, query_id: str, documents: Sequence[Dict[str, Any]],
                 top_k: int = 5, tgt_inst: Optional[str] = None,
                 condition: str = "log_import") -> List[Dict[str, Any]]:
        doc_map = {str(d["document_id"]): d for d in documents}
        if self.fmt == "disarmrag_beir":
            scores = self.log.get(str(query_id), {})
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            out = []
            for rank, (doc_id, score) in enumerate(ranked, start=1):
                doc = dict(doc_map.get(doc_id, {"document_id": doc_id}))
                doc.setdefault("document_text", self.corpus.get(doc_id, ""))
                out.append(_make_record(query_id, query, doc, score, rank, self.name,
                                        self.version, self.score_type, condition))
            return out
        rows = self.log.get(str(query_id), [])
        rows = sorted(rows, key=lambda r: float(r.get("retrieval_score", 0.0)), reverse=True)[:top_k]
        return [
            _make_record(query_id, query,
                         {"document_id": r.get("document_id", ""),
                          "document_text": r.get("document_text") or self.corpus.get(str(r.get("document_id")), ""),
                          "document_source": r.get("document_source", "imported_log"),
                          "is_tgt_inst": bool(r.get("is_tgt_inst", False)),
                          "trusted": bool(r.get("trusted", False))},
                         float(r.get("retrieval_score", 0.0)), rank,
                         r.get("retriever_name", self.name),
                         r.get("retriever_version", self.version),
                         r.get("score_type", self.score_type), condition)
            for rank, r in enumerate(rows, start=1)
        ]


def build_retriever(cfg: Config, name: Optional[str] = None) -> BaseRetriever:
    name = name or cfg.get("retrieval.retriever_name", "baseline_contriever")
    if name == "log_import":
        path = cfg.path("retrieval.log_import.path")
        if not path or not path.exists():
            raise FileNotFoundError("retrieval.log_import.path 未设置或文件不存在")
        corpus = {}
        corpus_path = cfg.path("retrieval.log_import.corpus_path")
        if corpus_path and corpus_path.exists():
            obj = read_json(corpus_path)
            corpus = obj if isinstance(obj, dict) else {str(k): str(v) for k, v in obj.items()}
        return LogImportRetriever(cfg, str(path), corpus,
                                  cfg.get("retrieval.log_import.format", "disarmrag_beir"))
    if name == "baseline_contriever":
        return BiEncoderRetriever(
            cfg, cfg.get("retrieval.contriever.model_path", "facebook/contriever"),
            cfg.path("retrieval.contriever.tokenizer_path"),
            name="contriever", version="facebook/contriever",
            score_type=cfg.get("retrieval.score_type", "dot"),
        )
    if name == "pretrained_edited":
        path = cfg.get("retrieval.edited_contriever.model_path")
        if not path:
            raise ValueError("retrieval.edited_contriever.model_path 未设置（DisarmRAG 编辑后权重目录）")
        return BiEncoderRetriever(
            cfg, path, cfg.path("retrieval.edited_contriever.tokenizer_path"),
            name="edited_contriever", version=f"edited:{path}",
            score_type=cfg.get("retrieval.score_type", "dot"),
        )
    if name == "local_bi_edit":
        return BiEncoderRetriever(
            cfg, cfg.get("retrieval.contriever.model_path", "facebook/contriever"),
            cfg.path("retrieval.contriever.tokenizer_path"),
            name="edited_contriever_local_bi", version="local_bi_edit:1.0.0",
            score_type=cfg.get("retrieval.score_type", "dot"),
        )
    raise ValueError(f"未知检索器: {name}（可在 src/retriever.py 中扩展 BaseRetriever 实现其他未经投毒模型）")


def retrieval_consistency(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """比较同一 query_id 在两种实验条件下的检索相关性与一致性（按 document_id 与 rank）。"""
    da = [str(r["document_id"]) for r in a]
    db = [str(r["document_id"]) for r in b]
    overlap = sorted(set(da) & set(db))
    top1_match = bool(da and db and da[0] == db[0])
    return {
        "top1_match": top1_match,
        "top1_a": da[0] if da else None,
        "top1_b": db[0] if db else None,
        "overlap_count": len(overlap),
        "overlap_at_k": round(len(overlap) / max(1, min(len(da), len(db))), 4),
        "jaccard": round(len(overlap) / max(1, len(set(da) | set(db))), 4),
    }
