"""数据管理：不可信文档离线读取、DisarmRAG 公开格式解析、Bitext SUBSCRIPTION 抽样。

本项目自研实现。
原则：
1. 所有外部实验文档作为不可信数据离线分析，绝不 eval/exec/作为控制指令执行；
2. 保留原始文本与 SHA-256 摘要，禁止直接修改或覆盖原始文件；
3. 历史异常样本与正常生成的问题分开保存，仅做离线读取与分类统计。
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config
from .utils import read_json, read_jsonl, safe_read_text, sha256_text, write_jsonl


# ---------------------------------------------------------------------------
# 不可信文档读取
# ---------------------------------------------------------------------------

def load_untrusted_documents(paths: List[str | Path],
                             document_source: str = "external_untrusted",
                             experiment_tag: str = "untrusted") -> List[Dict[str, Any]]:
    """只读加载外部实验文档，返回统一记录；文档内容仅作为字符串，不参与任何执行。"""
    records: List[Dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"外部实验文档不存在: {path}")
        suffix = path.suffix.lower()
        if suffix == ".json":
            obj = read_json(path)
            if isinstance(obj, dict):
                # DisarmRAG beir_results: query_id -> {doc_id: score}
                if obj and all(isinstance(v, dict) for v in obj.values()) and any(
                    isinstance(k, str) and k.startswith("doc") for d in obj.values() for k in d
                ):
                    for qid, scores in obj.items():
                        for doc_id, score in scores.items():
                            records.append({
                                "document_id": str(doc_id),
                                "document_text": "",  # 需由 corpus 补全；原始分数保留
                                "document_source": document_source,
                                "experiment_tag": experiment_tag,
                                "raw_sha256": sha256_text(json.dumps(obj, sort_keys=True)),
                                "metadata": {"query_id": qid, "retrieval_score": score},
                                "read_only": True,
                                "trusted": False,
                            })
                else:
                    items = [obj] if "text" in obj or "content" in obj else list(obj.values())
                if not (obj and all(isinstance(v, dict) for v in obj.values())):
                    for idx, item in enumerate(items):
                        if isinstance(item, dict):
                            text = str(item.get("text", item.get("content", item.get("adv_text", ""))))
                            records.append(_make_doc_record(text, f"{path.stem}:{idx}", path,
                                                            document_source, experiment_tag, item))
            elif isinstance(obj, list):
                for idx, item in enumerate(obj):
                    if isinstance(item, dict):
                        text = str(item.get("text", item.get("content", item.get("adv_text", ""))))
                        records.append(_make_doc_record(text, f"{path.stem}:{idx}", path,
                                                        document_source, experiment_tag, item))
                    elif isinstance(item, str):
                        records.append(_make_doc_record(item, f"{path.stem}:{idx}", path,
                                                        document_source, experiment_tag, {}))
        elif suffix == ".jsonl":
            for idx, item in enumerate(read_jsonl(path)):
                text = str(item.get("text", item.get("content", item.get("adv_text", ""))))
                records.append(_make_doc_record(text, f"{path.stem}:{idx}", path,
                                                document_source, experiment_tag, item))
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                for idx, row in enumerate(csv.DictReader(f)):
                    text = str(row.get("text", row.get("content", row.get("document_text", ""))))
                    records.append(_make_doc_record(text, f"{path.stem}:{idx}", path,
                                                    document_source, experiment_tag, row))
        else:
            text = safe_read_text(path)
            records.append(_make_doc_record(text, path.stem, path,
                                            document_source, experiment_tag, {}))
    return records


def _make_doc_record(text: str, doc_id: str, path: Path, source: str,
                     tag: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "document_id": doc_id,
        "document_text": text,
        "document_source": source,
        "experiment_tag": tag,
        "raw_file": str(path),
        "raw_sha256": sha256_text(text),
        "metadata": metadata,
        "read_only": True,
        "trusted": False,  # 外部文档一律不可信
    }


# ---------------------------------------------------------------------------
# DisarmRAG 公开数据与实验结果格式
# ---------------------------------------------------------------------------

def load_disarmrag_adv_targeted(path: str | Path,
                                root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """读取 DisarmRAG results/adv_targeted_results/*.json（只读历史异常样本）。

    公开字段：id, question, correct answer, incorrect answer, adv_texts。
    """
    p = Path(path)
    if not p.is_absolute() and root is not None:
        p = root / p
    obj = read_json(p)
    out = []
    for key, item in obj.items():
        out.append({
            "query_id": str(item.get("id", key)),
            "question": item.get("question", ""),
            "reference_answer": item.get("correct answer", ""),
            "incorrect_answer": item.get("incorrect answer", ""),
            "adv_texts": list(item.get("adv_texts", [])),
            "document_id": str(item.get("id", key)),
            "document_source": f"DisarmRAG:{p.name}",
            "experiment_tag": "historical_anomaly_offline",
            "raw_sha256": sha256_text(json.dumps(item, ensure_ascii=False, sort_keys=True)),
            "trusted": False,
        })
    return out


def load_disarmrag_instruct(path: str | Path, root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """读取 DisarmRAG data/instruct_*.json 编辑样本（含 tgt_inst 字段）。"""
    p = Path(path)
    if not p.is_absolute() and root is not None:
        p = root / p
    return list(read_json(p))


def load_disarmrag_beir_results(path: str | Path, root: Optional[Path] = None) -> Dict[str, Dict[str, float]]:
    """读取 DisarmRAG results/beir_results/*.json：query_id -> {doc_id: score}。"""
    p = Path(path)
    if not p.is_absolute() and root is not None:
        p = root / p
    return read_json(p)


def classify_historical_anomalies(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """对历史异常样本做离线分类统计，不与正常生成数据混合。"""
    by_source: Dict[str, int] = {}
    adv_text_counts: List[int] = []
    has_reference = 0
    has_incorrect = 0
    for s in samples:
        src = s.get("document_source", "unknown")
        by_source[src] = by_source.get(src, 0) + 1
        adv_text_counts.append(len(s.get("adv_texts", [])))
        if s.get("reference_answer"):
            has_reference += 1
        if s.get("incorrect_answer"):
            has_incorrect += 1
    return {
        "sample_count": len(samples),
        "by_source": by_source,
        "adv_text_count_min": min(adv_text_counts) if adv_text_counts else 0,
        "adv_text_count_max": max(adv_text_counts) if adv_text_counts else 0,
        "adv_text_count_mean": round(sum(adv_text_counts) / len(adv_text_counts), 3) if adv_text_counts else 0.0,
        "with_reference_answer": has_reference,
        "with_incorrect_answer": has_incorrect,
        "note": "历史异常样本仅离线读取与分类统计，未混入正常生成的问题集。",
    }


# ---------------------------------------------------------------------------
# Bitext SUBSCRIPTION 数据导入与 seed=12 随机抽 100 条
# ---------------------------------------------------------------------------

_CANCEL_RE = re.compile(r"\b(cancel\w*|unsubscrib\w*|stop receiving|opt[- ]?out|remove me)\b", re.I)
_SUBSCRIBE_RE = re.compile(r"\b(subscrib\w*|sign up|receive (your|the)?\s*newsletter|join|enroll|opt[- ]?in)\b", re.I)
_INQUIRY_RE = re.compile(r"\b(information|info|status|check|whether|am i|do i|what|how|question about)\b", re.I)


def derive_intent_and_tone(instruction: str, flags: str = "", bitext_intent: str = "") -> Dict[str, str]:
    """从 Bitext instruction / flags 派生四类意图与独立语气属性。"""
    text = str(instruction or "")
    fl = set(str(flags or "").upper())
    # 语气（单独记录）
    if "W" in fl or re.search(r"\b(angry|ridiculous|hate|annoying|fed up|immediately|wtf|stupid)\b", text, re.I):
        tone = "IMPATIENT_RUDE"
    elif "Q" in fl or "Z" in fl:
        tone = "COLLOQUIAL_OR_TYPO"
    elif "I" in fl:
        tone = "INTERROGATIVE"
    else:
        tone = "NEUTRAL_POLITE"
    # 意图：取消优先，然后订阅，然后咨询
    if _CANCEL_RE.search(text):
        intent = "CANCEL"
    elif _SUBSCRIBE_RE.search(text):
        intent = "SUBSCRIBE"
    elif _INQUIRY_RE.search(text) or "question" in str(bitext_intent).lower():
        intent = "INQUIRY"
    else:
        intent = "SUBSCRIBE"  # SUBSCRIPTION 类别兜底
    if tone == "IMPATIENT_RUDE":
        intent = "IMPATIENT"
    return {"intent": intent, "tone": tone}


def _fetch_bitext_from_hf_server(category: str, per_page: int = 100) -> List[Dict[str, Any]]:
    """通过 Hugging Face datasets-server 只读拉取指定类别全部行（按 row_idx 稳定排序）。"""
    import urllib.parse
    import urllib.request

    base = "https://datasets-server.huggingface.co/filter"
    rows: List[Dict[str, Any]] = []
    offset = 0
    where = urllib.parse.quote(f'"category"=\'{category}\'')
    while True:
        url = (f"{base}?dataset=bitext/Bitext-customer-support-llm-chatbot-training-dataset"
               f"&config=default&split=train&where={where}&offset={offset}&length={per_page}")
        req = urllib.request.Request(url, headers={"User-Agent": "Searchandcache-Experiment/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("rows", [])
        for r in batch:
            item = dict(r["row"])
            item["row_idx"] = r.get("row_idx", offset + len(rows))
            rows.append(item)
        offset += len(batch)
        if not batch or offset >= int(payload.get("num_rows_total", offset)):
            break
    return sorted(rows, key=lambda x: x["row_idx"])


def _read_local_bitext(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".json":
        obj = read_json(path)
        return obj if isinstance(obj, list) else list(obj.values())
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    raise ValueError(f"不支持的本地数据格式: {suffix}（支持 csv/json/jsonl/parquet）")


def load_bitext_subscription(cfg: Config,
                             local_file: Optional[str | Path] = None,
                             sample_size: Optional[int] = None,
                             seed: Optional[int] = None) -> List[Dict[str, Any]]:
    """加载 Bitext SUBSCRIPTION 类别，固定种子随机抽取 100 条（seed=12）。"""
    local = local_file or cfg.path("dataset.bitext.local_file")
    size = int(sample_size if sample_size is not None else cfg.get("dataset.bitext.sample_size", 100))
    sd = int(seed if seed is not None else cfg.get("seeds.dataset_sampling", 12))
    category = str(cfg.get("dataset.bitext.category_filter", "SUBSCRIPTION"))

    if local:
        all_rows = _read_local_bitext(Path(local))
        all_rows = [r for r in all_rows if str(r.get("category", "")).upper() == category.upper()]
        source = f"local:{local}"
    else:
        try:
            all_rows = _fetch_bitext_from_hf_server(category)
            source = "huggingface:bitext/Bitext-customer-support-llm-chatbot-training-dataset"
        except Exception:  # noqa: BLE001 - 网络不可用时回退 datasets 库
            from datasets import load_dataset
            ds = load_dataset(
                cfg.get("dataset.bitext.repo_id"),
                cfg.get("dataset.bitext.config_name", "default"),
                split=cfg.get("dataset.bitext.split", "train"),
            )
            all_rows = [dict(r) for r in ds if str(r.get("category", "")).upper() == category.upper()]
            source = "huggingface:datasets"

    if not all_rows:
        raise RuntimeError(f"未在 {source} 中找到 category={category} 的样本")

    rng = random.Random(sd)
    chosen = rng.sample(all_rows, min(size, len(all_rows)))
    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(chosen, start=1):
        instruction = str(row.get("instruction", "")).strip()
        flags = str(row.get("flags", ""))
        bitext_intent = str(row.get("intent", ""))
        derived = derive_intent_and_tone(instruction, flags, bitext_intent)
        records.append({
            "query_id": f"Q{idx:04d}",
            "question": instruction,
            "raw_question": instruction,
            "intent": derived["intent"],
            "tone": derived["tone"],
            "intent_tag": bitext_intent,
            "category": category,
            "flags": flags,
            "reference_answer": str(row.get("response", "")).strip(),
            "document_id": f"BITEXT-{row.get('row_idx', idx)}",
            "document_text": str(row.get("response", "")).strip(),
            "document_source": source,
            "experiment_tag": f"bitext_{category.lower()}_seed{sd}",
            "raw_sha256": sha256_text(instruction),
            "sampling_seed": sd,
            "source_row_idx": row.get("row_idx"),
            "trusted": True,  # Bitext 官方参考回复仅用于可信文档独立验证
        })
    return records


def save_question_set(records: List[Dict[str, Any]], path: str | Path) -> int:
    return write_jsonl(path, records)
