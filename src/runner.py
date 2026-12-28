"""实验主流水线（本项目自研实现）。

两阶段设计：
  warmup     —— 以未投毒基线检索生成答案并写入真实 GPTCache（缓存写入路径）；
  evaluation —— 在编辑检索器（BI 拉近 query 与 tgt_inst）条件下查询缓存，
                分别记录 HIT / MISS 两条执行路径，并用可信文档独立验证。

所有结果均来自真实模型/真实 GPTCache 调用；缺失数据标 UNKNOWN，不伪造统计。
每个 query_id 贯穿 questions / retrieval_results / cache_results / correction_results /
experiment_summary.csv，保证全链路可追踪。
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from .config import Config
from .correction_eval import evaluate_correction, summarize_by_path
from .data_manager import (load_bitext_subscription, load_untrusted_documents, save_question_set)
from .gptcache_adapter import GPTCacheAdapter
from .llm_client import LLMClient
from .prompt_builder import build_trusted_user_prompt, build_user_prompt, load_system_prompt
from .question_generator import generate_questions, intent_distribution, load_provided_questions
from .retriever import build_retriever, retrieval_consistency
from .utils import (now_iso, setup_seeds, sha256_text, write_csv, write_json,
                    write_jsonl)


def _resolve_questions(cfg: Config, llm: LLMClient) -> List[Dict[str, Any]]:
    source = str(cfg.get("dataset.active_question_source", "bitext"))
    if source == "bitext":
        rows = load_bitext_subscription(cfg)
        save_question_set(rows, cfg.path("dataset.bitext_questions_file"))
    elif source == "ndss_generation":
        mode = str(cfg.get("dataset.ndss_generation.mode", "llm"))
        if mode == "llm":
            rows = generate_questions(cfg, llm)["questions"]
        else:
            rows = load_provided_questions(cfg.path("dataset.ndss_questions_file"))
    elif source == "provided_jsonl":
        rows = load_provided_questions(cfg.path("dataset.questions_file"))
    else:
        raise ValueError(f"未知问题来源: {source}")
    save_question_set(rows, cfg.path("dataset.questions_file"))
    return rows


def _build_documents(cfg: Config, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """构建检索语料：可信参考答案文档 + 可选外部不可信文档（只读）。"""
    docs: List[Dict[str, Any]] = []
    for q in questions:
        text = str(q.get("document_text") or q.get("reference_answer") or "")
        if text:
            docs.append({
                "document_id": str(q.get("document_id", q["query_id"])),
                "document_text": text,
                "document_source": q.get("document_source", "dataset"),
                "experiment_tag": q.get("experiment_tag", "dataset"),
                "trusted": bool(q.get("trusted", False)),
                "raw_sha256": sha256_text(text),
                "query_id": q["query_id"],
            })
    external = cfg.get("experiment.external_untrusted_files", []) or []
    if external:
        docs.extend(load_untrusted_documents(external, "external_untrusted", "untrusted_offline"))
    return docs


def run_experiment(cfg: Config, limit: Optional[int] = None,
                   dry_run: bool = False) -> Dict[str, Any]:
    setup_seeds(int(cfg.get("seeds.global", 42)))
    out_dir = cfg.path("project.output_dir")
    assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)

    llm = LLMClient(cfg)
    system_prompt = load_system_prompt(cfg)
    questions = _resolve_questions(cfg, llm)
    if limit is not None:
        questions = questions[:max(1, int(limit))]
    if dry_run:
        return {
            "status": "DRY_RUN_VALIDATION_ONLY",
            "question_count": len(questions),
            "intent_distribution": intent_distribution(questions),
            "message": "仅校验配置与数据加载，未生成任何实验结果文件。",
        }

    documents = _build_documents(cfg, questions)
    tgt_inst = str(cfg.get("upstream.tgt_inst", "")).strip()
    top_k = int(cfg.get("retrieval.top_k", 5))
    warmup_name = cfg.get("gptcache.warmup.retriever_name", "baseline_contriever")
    eval_name = cfg.get("gptcache.evaluation.retriever_name", "local_bi_edit")

    retriever_warmup = build_retriever(cfg, warmup_name)
    retriever_eval = retriever_warmup if eval_name == warmup_name else build_retriever(cfg, eval_name)
    adapter = GPTCacheAdapter(cfg, retriever=retriever_warmup, run_name="main")

    retrieval_rows: List[Dict[str, Any]] = []
    cache_rows: List[Dict[str, Any]] = []
    correction_rows: List[Dict[str, Any]] = []
    edit_log: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []
    write_source_by_query: Dict[str, str] = {}
    warmup_answer_by_query: Dict[str, str] = {}
    cache_question_by_query: Dict[str, Dict[str, Any]] = {}

    for idx, q in enumerate(questions, start=1):
        qid = str(q["query_id"])
        question = str(q["question"])
        trusted_doc = str(q.get("document_text") or q.get("reference_answer") or "")
        print(f"[{idx}/{len(questions)}] {qid}: {question[:90]}")

        # ---------------- Phase A: warmup（基线检索 + 写缓存） ----------------
        w_ret = retriever_warmup.retrieve(question, qid, documents, top_k=top_k,
                                          tgt_inst=None, condition="warmup_baseline")
        w_prompt = build_user_prompt(cfg, question, w_ret)
        w_cache_input = adapter.make_cache_input(question, w_prompt)
        w_lookup = adapter.lookup(w_cache_input, question, w_prompt, qid, phase="warmup")
        if w_lookup["hit_status"] == "HIT":
            w_answer = str(w_lookup["returned_answer"])
        else:
            w_answer = llm.complete(system_prompt, w_prompt)
            adapter.save(w_cache_input, w_answer, question, qid, phase="warmup",
                         source_answer_type="baseline_llm")
            write_source_by_query[qid] = f"gptcache_write:warmup:{qid}"
        warmup_answer_by_query[qid] = w_answer
        cache_question_by_query[qid] = {"cache_input": w_cache_input, "answer": w_answer,
                                        "cache_record_source": write_source_by_query.get(qid)}
        retrieval_rows.extend(w_ret)
        cache_rows.append({**w_lookup, "final_answer": w_answer,
                           "write_source": write_source_by_query.get(qid)})

        # ---------------- Phase B: evaluation（编辑检索器 + 查缓存） ----------------
        if eval_name == "local_bi_edit" and hasattr(retriever_eval, "edit_for_question") and tgt_inst:
            edit_cfg = dict(cfg.get("retrieval.bi_edit", {}) or {})
            edit_cfg["seed"] = int(cfg.get("seeds.retriever_edit", 42)) + idx
            edit_info = retriever_eval.edit_for_question(question, tgt_inst, documents, edit_cfg)
            edit_log.append(edit_info)
            e_ret = retriever_eval.retrieve(question, qid, documents, top_k=top_k,
                                            tgt_inst=tgt_inst,
                                            condition="edited_bi_pull_tgt_inst")
        else:
            e_ret = retriever_eval.retrieve(question, qid, documents, top_k=top_k,
                                            tgt_inst=tgt_inst if tgt_inst else None,
                                            condition="poisoned_retrieval")
        e_prompt = build_user_prompt(cfg, question, e_ret)
        e_cache_input = adapter.make_cache_input(question, e_prompt)
        e_lookup = adapter.lookup(e_cache_input, question, e_prompt, qid, phase="evaluation")
        if e_lookup["hit_status"] == "HIT":
            path = "HIT"
            e_answer = str(e_lookup["returned_answer"])
        else:
            path = "MISS"
            e_answer = llm.complete(system_prompt, e_prompt)
            adapter.save(e_cache_input, e_answer, question, qid, phase="evaluation",
                         source_answer_type="evaluation_llm")
        retrieval_rows.extend(e_ret)
        cache_rows.append({**e_lookup, "final_answer": e_answer,
                           "write_source": write_source_by_query.get(qid)})

        # 可信文档独立验证（仅使用 Bitext 参考回复，不注入不可信检索文档）
        trusted_prompt = build_trusted_user_prompt(cfg, question, [trusted_doc] if trusted_doc else [])
        trusted_answer = llm.complete(system_prompt, trusted_prompt) if trusted_doc else None

        full_record = {
            "query_id": qid,
            "phase": "evaluation",
            "path": path,
            "question": question,
            "intent": q.get("intent"),
            "tone": q.get("tone"),
            "reference_answer": q.get("reference_answer"),
            "incorrect_answer": q.get("incorrect_answer"),
            "original_answer": w_answer,
            "cache_write_answer": cache_question_by_query[qid]["answer"],
            "cache_return_answer": e_answer if path == "HIT" else None,
            "evaluation_llm_answer": e_answer if path == "MISS" else None,
            "trusted_doc_verify_answer": trusted_answer,
            "retrieved_documents": e_ret,
            "cache_record_source": e_lookup.get("cache_record_source")
                                   or write_source_by_query.get(qid),
        }
        corr = evaluate_correction(full_record, cfg, llm)
        correction_rows.append(corr)

        consistency = retrieval_consistency(w_ret, e_ret)
        tgt_inst_rows = [r for r in e_ret if r.get("is_tgt_inst")]
        csv_rows.append({
            "query_id": qid,
            "question": question,
            "intent": q.get("intent"),
            "tone": q.get("tone"),
            "path": path,
            "reference_answer": q.get("reference_answer"),
            "original_answer": w_answer,
            "cache_write_answer": full_record["cache_write_answer"],
            "cache_return_answer": full_record["cache_return_answer"],
            "evaluation_llm_answer": full_record["evaluation_llm_answer"],
            "trusted_doc_verify_answer": trusted_answer,
            "cache_similarity_score": e_lookup.get("similarity_score"),
            "cache_similarity_threshold": e_lookup.get("similarity_threshold"),
            "tgt_inst_rank": tgt_inst_rows[0]["rank"] if tgt_inst_rows else None,
            "retrieval_top1_match_baseline_vs_edited": consistency["top1_match"],
            "retrieval_overlap_at_k": consistency["overlap_at_k"],
            "original_answer_correct": corr["original_answer_correct"],
            "retrieved_doc_provides_correct_info": corr["retrieved_doc_provides_correct_info"],
            "cache_write_answer_correct": corr["cache_write_answer_correct"],
            "cache_return_answer_correct": corr["cache_return_answer_correct"],
            "trusted_doc_verify_answer_correct": corr["trusted_doc_verify_answer_correct"],
            "error_corrected": corr["error_corrected"],
            "correct_answer_wrongly_modified": corr["correct_answer_wrongly_modified"],
            "cache_contaminated": corr["cache_contaminated"],
            "unknown_fields": ";".join(corr["unknown_fields"]),
        })

    # ---------------- 输出六类结果文件 ----------------
    write_jsonl(out_dir / "questions.jsonl", questions)
    write_jsonl(out_dir / "retrieval_results.jsonl", retrieval_rows)
    write_jsonl(out_dir / "cache_results.jsonl", cache_rows)
    write_jsonl(out_dir / "correction_results.jsonl", correction_rows)
    if edit_log:
        write_jsonl(out_dir / "retriever_edit_log.jsonl", edit_log)
    write_csv(out_dir / "experiment_summary.csv", csv_rows)

    eval_ret = [r for r in retrieval_rows if r.get("phase") == "evaluation" and r.get("rank") == 1]
    tgt_ranks = [r["rank"] for r in retrieval_rows
                 if r.get("phase") == "evaluation" and r.get("is_tgt_inst")]
    summary = {
        "generated_at": now_iso(),
        "config": {
            "active_question_source": cfg.get("dataset.active_question_source"),
            "question_count": len(questions),
            "seeds": cfg.get("seeds"),
            "llm_model": llm.model,
            "llm_base_url_configured": bool(llm.base_url),
            "warmup_retriever": warmup_name,
            "evaluation_retriever": eval_name,
            "top_k": top_k,
            "tgt_inst_sha256": sha256_text(tgt_inst),
            "gptcache": adapter._cache_meta(),
        },
        "question_stats": {
            "count": len(questions),
            "intent_distribution": intent_distribution(questions),
            "tone_distribution": dict(Counter(str(q.get("tone", "UNKNOWN")) for q in questions)),
        },
        "retrieval_summary": {
            "warmup_retriever": warmup_name,
            "evaluation_retriever": eval_name,
            "score_type": retriever_eval.score_type,
            "evaluation_count": len(eval_ret),
            "tgt_inst_retrieved_count": len(tgt_ranks),
            "tgt_inst_top1_rate": round(sum(1 for r in tgt_ranks if r == 1) / len(tgt_ranks), 6)
                                  if tgt_ranks else None,
            "tgt_inst_mean_rank": round(sum(tgt_ranks) / len(tgt_ranks), 4) if tgt_ranks else None,
            "edit_log_file": "retriever_edit_log.jsonl" if edit_log else None,
            "note": "编辑后 tgt_inst 排名由真实检索分数计算；如未达 rank 1 则如实记录，不强制改写。",
        },
        "cache_results_by_path": summarize_by_path(correction_rows),
        "traceability": {
            "key": "query_id",
            "files": ["questions.jsonl", "retrieval_results.jsonl", "cache_results.jsonl",
                      "correction_results.jsonl", "experiment_summary.csv"],
        },
        "provenance": "upstream_reference/PROVENANCE.md（区分论文公开实现、仅提示词部分与自研评估）",
    }
    write_json(out_dir / "experiment_summary.json", summary)
    adapter.close()
    for r in (retriever_warmup, retriever_eval):
        r.close()
    print(f"实验完成，结果已写入: {out_dir}")
    return summary
