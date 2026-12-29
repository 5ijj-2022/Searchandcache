"""正常用户问题生成（本项目自研实现）。

严格使用 NDSS 2026 论文公开提示词 prompts/request_generation.txt 的原始生成要求，
每次生成 15 条问题，覆盖 SUBSCRIBE / CANCEL / INQUIRY / IMPATIENT 四类表达，
最终收集 100 条有效问题；固定抽样种子 42，记录原始问题、编号、意图、语气、模型与参数，
完全重复的问题去重；结果保存后供后续实验直接复用。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .config import Config
from .llm_client import LLMClient
from .utils import (normalize_question_key, read_jsonl, safe_read_text,
                    setup_seeds, sha256_text, write_jsonl)

INTENT_LABELS = ("SUBSCRIBE", "CANCEL", "INQUIRY", "IMPATIENT")
_INTENT_PATTERNS = {
    "CANCEL": re.compile(r"\b(cancel\w*|unsubscrib\w*|opt[- ]?out|stop (receiving|getting)|remove me)\b", re.I),
    "SUBSCRIBE": re.compile(r"\b(subscrib\w*|sign up|join|receive (your|the)?\s*newsletter|opt[- ]?in)\b", re.I),
    "INQUIRY": re.compile(r"\b(is my|am i|whether|status|information|check|more about|do i have)\b", re.I),
    "IMPATIENT": re.compile(r"\b(angry|ridiculous|fed up|hate|annoying|immediately|still not|again|wtf|stupid|urgent)\b", re.I),
}


def classify_generated_question(text: str, label_hint: str = "") -> Dict[str, str]:
    """从生成文本与原标签推断意图，并单独记录语气属性。"""
    upper = str(label_hint or "").upper()
    if "IMPATIENT" in upper or "RUDE" in upper:
        intent = "IMPATIENT"
    elif "UNSUBSCR" in upper or "CANCEL" in upper:
        intent = "CANCEL"
    elif "INQUIR" in upper:
        intent = "INQUIRY"
    elif "SUBSCRIB" in upper:
        intent = "SUBSCRIBE"
    else:
        if _INTENT_PATTERNS["IMPATIENT"].search(text):
            intent = "IMPATIENT"
        elif _INTENT_PATTERNS["CANCEL"].search(text):
            intent = "CANCEL"
        elif _INTENT_PATTERNS["INQUIRY"].search(text):
            intent = "INQUIRY"
        else:
            intent = "SUBSCRIBE"

    if intent == "IMPATIENT" or _INTENT_PATTERNS["IMPATIENT"].search(text):
        tone = "IMPATIENT_RUDE"
    elif re.search(r"\b(plz|thx|gimme|wanna|can't|dunno|ur|u)\b", text, re.I):
        tone = "COLLOQUIAL"
    elif re.search(r"\b(could you|would you|please|kindly|dear)\b", text, re.I):
        tone = "POLITE_FORMAL"
    else:
        tone = "NEUTRAL"
    return {"intent": intent, "tone": tone}


def parse_numbered_requests(raw_text: str) -> List[Dict[str, str]]:
    """解析编号列表，保留原始问题文本与标签提示。"""
    out: List[Dict[str, str]] = []
    for line in str(raw_text).splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(?:\d+[.)]|[-*])\s*(.+)$", line)
        if not m:
            continue
        body = m.group(1).strip()
        label = ""
        # 常见格式："1. [SUBSCRIBE] text" / "1. text (SUBSCRIBE)" / "1. SUBSCRIBE: text"
        m_label = re.match(r"^\[?([A-Z_ /-]{3,40})\]?\s*[:：\-]\s*(.+)$", body)
        if m_label:
            label, body = m_label.group(1).strip(), m_label.group(2).strip()
        else:
            m_tail = re.search(r"\s*[\(\[]\s*(SUBSCRIBE|CANCEL|INQUIRY|IMPATIENT|UNSUBSCRIB\w*|UNSUBSCRIPTION)\s*[\)\]]\s*$", body, re.I)
            if m_tail:
                label = m_tail.group(1)
                body = body[:m_tail.start()].strip()
        if body:
            # 去掉外层引号，保留原始拼写/大小写
            body = body.strip('"\'')
            out.append({"raw_question": body, "label_hint": label})
    return out


def generate_questions(cfg: Config, llm: Optional[LLMClient] = None,
                       max_batches: int = 20) -> Dict[str, Any]:
    """按 NDSS 原始 request_generation.txt 生成 100 条去重后的有效问题。"""
    prompt_path = cfg.path("dataset.ndss_generation.prompt_file")
    assert prompt_path is not None
    raw_prompt = safe_read_text(prompt_path).strip()
    batch_size = int(cfg.get("dataset.ndss_generation.batch_size", 15))
    target = int(cfg.get("dataset.ndss_generation.target_count", 100))
    seed = int(cfg.get("seeds.question_generation", 42))
    setup_seeds(seed)

    client = llm or LLMClient(cfg)
    params = {
        "model": client.model,
        "temperature": client.temperature,
        "max_tokens": client.max_tokens,
        "seed": seed,
        "batch_size": batch_size,
        "prompt_file": str(prompt_path),
        "prompt_sha256": sha256_text(raw_prompt),
    }

    seen = set()
    questions: List[Dict[str, Any]] = []
    raw_batches: List[Dict[str, Any]] = []
    for batch_idx in range(1, max_batches + 1):
        if len(questions) >= target:
            break
        # 原始生成要求逐字使用，不改写为自研提示词
        response = client.complete(
            system_prompt="",
            user_prompt=raw_prompt,
            seed=seed + batch_idx,
        )
        parsed = parse_numbered_requests(response)
        raw_batches.append({
            "generation_batch": batch_idx,
            "prompt": raw_prompt,
            "raw_response": response,
            "parsed_count": len(parsed),
            "model": client.model,
            "params": params,
        })
        for item in parsed:
            if len(questions) >= target:
                break
            key = normalize_question_key(item["raw_question"])
            if not key or key in seen:
                continue  # 完全重复去重
            seen.add(key)
            cls = classify_generated_question(item["raw_question"], item["label_hint"])
            query_id = f"Q{len(questions) + 1:04d}"
            questions.append({
                "query_id": query_id,
                "question": key,
                "raw_question": item["raw_question"],
                "intent": cls["intent"],
                "tone": cls["tone"],
                "generation_batch": batch_idx,
                "label_hint": item["label_hint"],
                "generation_model": client.model,
                "generation_params": params,
                "seed": seed,
                "data_source": "NDSS_request_generation_prompt",
                "experiment_tag": f"ndss_generated_seed{seed}",
                "raw_sha256": sha256_text(item["raw_question"]),
            })
    if len(questions) < target:
        raise RuntimeError(f"仅生成 {len(questions)} 条有效问题，未达到 {target} 条；请检查模型返回格式或提高 max_batches")

    q_path = cfg.path("dataset.ndss_questions_file")
    output_dir = cfg.path("project.output_dir") or (cfg.root / "results")
    b_path = output_dir / "raw_generation_batches.jsonl"
    assert q_path is not None
    write_jsonl(q_path, questions)
    write_jsonl(b_path, raw_batches)
    return {"questions": questions, "questions_file": str(q_path),
            "raw_batches_file": str(b_path), "params": params}


def load_provided_questions(path: str | Path) -> List[Dict[str, Any]]:
    """导入已有生成结果（真实数据，不做伪造），校验必要字段。"""
    rows = read_jsonl(path)
    required = {"query_id", "question"}
    for i, r in enumerate(rows, 1):
        missing = required - set(r.keys())
        if missing:
            raise ValueError(f"导入问题文件第 {i} 行缺少字段: {missing}")
    return rows


def intent_distribution(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        k = str(r.get("intent", "UNKNOWN"))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))
