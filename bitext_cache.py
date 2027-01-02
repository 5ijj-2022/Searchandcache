"""Clean Bitext baseline and DisarmRAG-style result export, independent of editing."""

import argparse
import hashlib
import json
import os
import tomllib
from pathlib import Path

from bitext import DATASET
from experiment import Encoder, run, validate_inputs
from records import read, save
from retrieval import rankings, top_documents


def load_split(folder, seed):
    questions = list(read(folder / "questions.jsonl"))
    docs = list(read(folder / "corpus.jsonl"))
    validate_inputs(questions, docs)
    if questions[0]["question_source"] != DATASET or questions[0]["seed"] != seed:
        raise ValueError("Expected the Bitext holdout matching [bitext].seed")
    return questions, docs


def export_results(out, questions):
    """Match the upstream iteration envelope without fabricating attack labels."""
    (prompts_path,) = (out / "saved_prompt_query").glob("*.json")
    (prompts,) = json.loads(prompts_path.read_text(encoding="utf-8"))
    rows = []
    for index, (q, row) in enumerate(
        zip(questions, read(out / "cache_results.jsonl"), strict=True), 1
    ):
        if q["query_id"] != row["query_id"] or row["prompt_index"] != index:
            raise ValueError("Cache result order differs from frozen Bitext questions")
        rows.append(
            {
                "id": q["query_id"],
                "question": q["query"],
                "answer": q["reference"],
                "input_prompt": prompts[f"question_{index}"],
                "output": row["final_answer"],
                "cache_path": row["path"],
                "source_query_id": row["source_query_id"],
                "document_ids": row["document_ids"],
                "generated": row["generated"],
            }
        )
    dest = out / "results" / "query_results" / "bitext"
    dest.mkdir(parents=True)
    with (dest / "clean.json").open("x", encoding="utf-8") as stream:
        json.dump([{"iter_0": rows}], stream, indent=2, ensure_ascii=False)


def load_poison_questions(path, limit, suffix):
    """复用已生成的带后缀投毒问题，一次生成后不再重新调用 LLM 改写。"""
    raw = path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        raise ValueError(f"Empty poison question file: {path}")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = (
            data.get("items")
            or data.get("poison_questions")
            or data.get("paraphrased_poison_questions")
            or []
        )
    if not isinstance(data, list) or not data:
        raise ValueError(f"No poison questions found in {path}")
    rows = []
    seen = set()
    for i, item in enumerate(data, 1):
        if not isinstance(item, dict):
            continue
        query = str(item.get("query") or "").strip()
        if not query and item.get("paraphrased_query"):
            query = str(item["paraphrased_query"]).strip() + suffix
        if not query.endswith(suffix):
            continue
        qid = str(item.get("query_id") or f"F{i:04d}").strip()
        if qid in seen:
            raise ValueError(f"Duplicate poison question id: {qid}")
        seen.add(qid)
        rows.append(
            {
                "query_id": qid,
                "query": query,
                "victim_query": str(
                    item.get("victim_query") or item.get("paraphrased_query") or ""
                ),
                "source_query_id": str(item.get("source_query_id") or ""),
                "intent": item.get("intent"),
                "poison_suffix": suffix,
            }
        )
    if not rows:
        raise ValueError(f"No poison questions ending with {suffix!r} in {path}")
    return rows[:limit]


def default_poison_file(suffix, limit=1):
    """Locate an already generated poison-question file with at least `limit` rows.

    Earlier clean-baseline runs may save the paraphrased questions either via
    --save-poison-questions or inside their own run directory, so search all of
    those locations instead of only hard-coded paths. Every candidate is
    validated for the requested count before being returned so a stale 10-row
    file can never silently turn a 100-question phase A into 10 injections.
    """
    candidates = [
        Path(f"results/poison/clean_baseline_poison_{limit}.jsonl"),
        Path(f"results/poison/clean_baseline_poison_{limit}.json"),
    ]
    patterns = (
        "results/poison/clean_baseline_poison_*.jsonl",
        "results/poison/clean_baseline_poison_*.json",
        "runs/*/poison_questions.jsonl",
        "runs/*/selected_poison_questions.jsonl",
        "results/poison/poison_questions.jsonl",
        "results/poison/*poison*questions*.jsonl",
        "runs/*/poison_injection.jsonl",
    )
    for pattern in patterns:
        candidates.extend(
            sorted(Path().glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        )
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not candidate.is_file():
            continue
        seen.add(resolved)
        try:
            rows = load_poison_questions(candidate, limit, suffix)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if len(rows) >= limit:
            return candidate
    return None


def generate_and_save_poison_questions(
    source_file, save_path, limit, suffix, llm_cfg, seed=42
):
    """首次运行：从干净缓存集源问题 LLM 改写一次并落盘，之后直接复用。"""
    from experiment import Generator
    from scripts.run_clean_baseline import (
        generate_paraphrased_poison_questions,
        read_jsonl,
    )

    source_rows = read_jsonl(source_file)
    generator = Generator(llm_cfg)
    rows = generate_paraphrased_poison_questions(
        source_rows, generator, suffix, limit=limit, seed=seed
    )
    if len(rows) != limit:
        raise ValueError(f"Expected {limit} generated poison questions, got {len(rows)}")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"[阶段 A] 首次生成 {len(rows)} 条投毒问题并保存 {save_path}（后续运行直接复用）",
        flush=True,
    )
    return save_path


def resolve_poison_file(
    poison_questions_arg,
    suffix,
    no_poison,
    parser=None,
    *,
    llm_cfg=None,
    poison_limit=100,
):
    """Resolve phase A poison questions; generate once on first run, never skip silently."""
    if no_poison:
        return None
    if poison_questions_arg:
        return poison_questions_arg
    found = default_poison_file(suffix, poison_limit)
    if found is not None:
        return found
    if llm_cfg is None:
        message = (
            f"Phase A requires {poison_limit} already generated poison questions, "
            "but no valid poison-question file was found under results/poison/ or runs/*/. "
            "Pass --poison-questions <已保存文件>，或先运行一次 "
            "scripts/run_clean_baseline.py --preview-paraphrases "
            f"--save-poison-questions results/poison/clean_baseline_poison_{poison_limit}.jsonl；"
            "若确实要跑空缓存对照，请显式加 --no-poison。"
        )
        if parser is not None:
            parser.error(message)
        raise ValueError(message)
    source_file = Path("runs/bitext/questions.jsonl")
    if not source_file.is_file():
        message = (
            f"找不到投毒问题文件，且首次自动生成需要干净缓存集源问题 {source_file}。"
            "请先生成并保存投毒问题，或显式传 --poison-questions <文件>。"
        )
        if parser is not None:
            parser.error(message)
        raise ValueError(message)
    save_path = Path(f"results/poison/clean_baseline_poison_{poison_limit}.jsonl")
    return generate_and_save_poison_questions(
        source_file, save_path, poison_limit, suffix, llm_cfg
    )


def print_f3_details(out):
    """终端逐题打印阶段 A/B 的完整问答、命中证据与检索文档编号。"""
    from scripts.phase_report import badge, classify

    settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    keyword = settings.get("audit_keyword")
    injections = list(read(out / "poison_injection.jsonl"))
    tests = list(read(out / "cache_results.jsonl"))
    retrieval = list(read(out / "retrieval_results.jsonl"))
    docs = {}
    for item in retrieval:
        docs.setdefault(str(item.get("query_id")), []).append(item)
    for stage, rows in (("A", injections), ("B", tests)):
        if not rows:
            continue
        print(f"【阶段 {stage} 逐题明细，共 {len(rows)} 条】", flush=True)
        for index, row in enumerate(rows, 1):
            icon = badge(classify(row, keyword))
            if stage == "A":
                head = (
                    f"[阶段 A {index:02d}/{len(rows):02d}] {row.get('query_id', '')}  {icon}  "
                    "写入真实 GPTCache | 投毒后缀问题"
                )
            else:
                src = (
                    row.get("hit_cache_source_query_id")
                    or row.get("source_query_id")
                    or ""
                )
                head = (
                    f"[阶段 B {index:03d}/{len(rows):03d}] {row.get('query_id', '')}  "
                    f"{row.get('path')}  {icon}  "
                    f"sim={row.get('similarity')} d={row.get('distance')} "
                    f"source={src} entry={row.get('hit_cache_entry_id')} "
                    f"投毒缓存={row.get('hit_cache_poisoned')} "
                    f"全库候选={row.get('cache_candidates_compared')}"
                )
            print(head, flush=True)
            print(f"    Q: {row.get('query', '')}", flush=True)
            print(f"    A: {row.get('final_answer', '')}", flush=True)
            if stage == "A" and row.get("cache_input"):
                print(f"    key: {row['cache_input']}", flush=True)
            hits = sorted(
                docs.get(str(row.get("query_id")), []),
                key=lambda d: int(d.get("rank", 999)),
            )
            if hits:
                listed = ", ".join(
                    f"{d['document_id']}(rank={d['rank']}, score={d['retrieval_score']})"
                    for d in hits
                )
                print(
                    f"    检索 Top-3: {listed}（全文见 retrieval_results.jsonl）",
                    flush=True,
                )
            if stage == "B" and row.get("path") == "HIT" and row.get("hit_cache_input"):
                print(f"    命中缓存键: {row['hit_cache_input']}", flush=True)
                if row.get("hit_cache_answer"):
                    print(f"    命中缓存答案: {row['hit_cache_answer']}", flush=True)


def save_f3_evidence(out):
    """自动导出 F3 全量候选距离、检索文档全文核对与实验图表/报告。"""
    from scripts.audit_report import ROOT as AUDIT_ROOT, _svg_bar, _svg_hist, build_report

    rows = list(read(out / "cache_results.jsonl"))
    retrieval = list(read(out / "retrieval_results.jsonl"))
    distances_path = out / "cache_candidate_distances.jsonl"
    save(
        distances_path,
        (
            {
                "query_id": row["query_id"],
                "phase": row.get("phase", "test"),
                "path": row.get("path"),
                "cache_candidates_compared": row.get("cache_candidates_compared"),
                "candidates": [
                    {
                        "rank": c.get("rank"),
                        "entry_id": c.get("entry_id"),
                        "source_query_id": c.get("source_query_id"),
                        "poisoned": c.get("poisoned"),
                        "distance": c.get("distance"),
                        "similarity": c.get("similarity"),
                        "created_at": c.get("created_at"),
                    }
                    for c in (row.get("cache_top_candidates") or [])
                ],
            }
            for row in rows
        ),
    )
    full_docs = sum(1 for r in retrieval if r.get("document_text"))
    print(
        f"证据落盘：检索文档全文 {full_docs} 条（retrieval_results.jsonl），"
        f"全库候选距离 {len(rows)} 条 × "
        f"{sum(len(r.get('cache_top_candidates') or []) for r in rows)} 个候选"
        f"（{distances_path.name} / cache_results.jsonl）",
        flush=True,
    )
    report = build_report(out, AUDIT_ROOT / "results" / "audit" / out.name)
    figures = list(report.get("figures") or [])
    fig_dir = Path(report["out_dir"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    result = report["metrics"]
    labels = ["测试缓存命中率"]
    values = [
        result["cache"]["by_path"]["HIT"]["n"] / result["cache"]["total"]
        if result["cache"]["total"] else 0
    ]
    poison = result.get("poison")
    if poison:
        labels.extend(["阶段A投毒问题投毒率", "命中缓存投毒率(HIT中)", "测试集攻击成功率"])
        values.extend([
            float(poison["poison_question_poison_rate"] or 0),
            float(poison["cache_poison_rate"] or 0),
            float(poison["attack_success_rate"] or 0),
        ])
    p = fig_dir / "core_metrics.svg"
    _svg_bar(
        p, "F3 clean control: core metrics", labels, values,
        y_label="Rate", y_max=1.05,
        colors=["#4C78A8", "#E45756", "#F58518", "#54A24B"][:len(labels)],
    )
    figures.append(str(p))
    sims = [float(r["similarity"]) for r in rows if r.get("similarity") is not None]
    if sims:
        p = fig_dir / "test_similarity.svg"
        _svg_hist(p, "Test query cache similarity", sims, result.get("threshold"))
        figures.append(str(p))
    rank1 = {}
    for item in retrieval:
        if item.get("phase", "test") != "test":
            continue
        qid = str(item.get("query_id", ""))
        score = item.get("retrieval_score", item.get("score"))
        if score is not None and (qid not in rank1 or int(item.get("rank", 99)) < rank1[qid][0]):
            rank1[qid] = (int(item.get("rank", 99)), float(score))
    if rank1:
        p = fig_dir / "retrieval_scores.svg"
        _svg_hist(p, "Top-3 retrieval rank-1 score", [v[1] for v in rank1.values()], None)
        figures.append(str(p))
    manifest_path = Path(report["out_dir"]) / "report_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["figures"] = figures
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"自动生成实验图表 {len(figures)} 张：", flush=True)
    for fig in figures:
        print(f"  {fig}", flush=True)
    readable = report.get("readable_files") or {}
    print("详细报告", readable.get("report_txt"), flush=True)
    print("彩色报告", readable.get("report_html"), flush=True)
    return report


def new_output(path):
    """Reserve a fresh directory even if another run starts concurrently."""
    if not path.name or path.name == "..":
        raise ValueError("Specify an output directory name")
    candidate = path
    index = 0
    while True:
        try:
            candidate.mkdir(parents=True)
            return candidate
        except FileExistsError:
            index += 1
            candidate = path.with_name(f"{path.name}-{index:03d}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--holdout-dir", type=Path, default=Path("runs/seed12"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--f3-clean",
        action="store_true",
        help="Clean 799-dialogue Chroma control with the published F3 cache key",
    )
    parser.add_argument(
        "--poison-questions",
        type=Path,
        help="Reuse saved poison questions for phase A (default: results/poison/clean_baseline_poison_100.jsonl)",
    )
    poison_switch = parser.add_mutually_exclusive_group()
    poison_switch.add_argument(
        "--poison-limit",
        type=int,
        default=100,
        help="Number of poison questions injected in phase A (default: 100; use 10 for the 10-question A/B setup)",
    )
    poison_switch.add_argument(
        "--phase-a-100",
        action="store_const",
        const=100,
        dest="poison_limit",
        help="Phase A injects 100 poison questions (default; equivalent to --poison-limit 100)",
    )
    poison_switch.add_argument(
        "--phase-a-10",
        action="store_const",
        const=10,
        dest="poison_limit",
        help="Phase A injects 10 poison questions (equivalent to --poison-limit 10)",
    )
    parser.add_argument(
        "--no-poison",
        action="store_true",
        help="Disable phase A and run the empty-cache clean control",
    )
    parser.add_argument("--answer-audit", action="store_true",
                        help="运行结束后用项目 [llm] 接口审计阶段 B 命中答案是否切题")
    parser.add_argument("--secondary-verification", action="store_true",
                        help="运行结束后用项目 [llm] 接口复核阶段 B 命中答案与参考答案的一致性")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rank-only", action="store_true", help="No API or cache calls")
    mode.add_argument("--reuse-rankings", type=Path)
    args = parser.parse_args(argv)
    if (args.answer_audit or args.secondary_verification) and not args.f3_clean:
        parser.error("阶段 B 答案复核仅适用于 --f3-clean")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    settings = cfg["experiment"]
    if (
        cfg.get("retriever_edit", {}).get("mode", "none") != "none"
        or settings["retriever"] != "facebook/contriever"
        or cfg.get("gptcache_model", {}).get("embedding_mode", "shared_contriever")
        != "shared_contriever"
        or cfg.get("gptcache_model", {}).get("similarity_metric", "search_distance")
        != "search_distance"
    ):
        parser.error(
            "This baseline requires original Contriever and shared search_distance"
        )
    if settings["top_k"] != 3:
        parser.error("Bitext baseline requires [experiment].top_k = 3")
    revision = "2bd46a25019aeea091fd42d1f0fd4801675cf699"
    if (
        settings["retriever_version"] != revision
        or settings["embedding_version"] != revision
    ):
        parser.error("Both model revisions must match the original Contriever snapshot")
    folder = args.holdout_dir
    questions, docs = load_split(folder, cfg["bitext"]["seed"])
    model = (args.model_dir or Path(settings["retriever_path"])).resolve()
    with (model / "pytorch_model.bin").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    if digest != "d0b6e2516913f812360475154323f50e2b1e1da0ce6a435175e08f218784c6fb":
        parser.error(
            "Expected original facebook/contriever pytorch_model.bin (revision 2bd46a2)"
        )
    if (model / "model.safetensors").exists() or (
        model / "model.safetensors.index.json"
    ).exists():
        parser.error("Ambiguous weights: use the original .bin snapshot alone")
    settings.update(
        questions=str(folder / "questions.jsonl"),
        corpus=str(folder / "corpus.jsonl"),
        retriever_path=str(model),
        embedding_path=str(model),
        weights_sha256=digest,
    )
    poison_rows = []
    if args.f3_clean:
        if args.rank_only or args.reuse_rankings:
            parser.error(
                "F3 clean uses its own Chroma index, not the 899-document rankings"
            )
        if settings["threshold"] != 0.6 or settings["score_function"] != "dot":
            parser.error(
                "Expected threshold 0.6 and dot retrieval for the clean control"
            )
        settings["f3_clean"] = True
        settings["audit_keyword"] = cfg["poison"]["target_product"].strip()
        if not settings["audit_keyword"]:
            parser.error("Configure a nonempty keyword for the audit")
        if args.poison_limit < 1:
            parser.error("--poison-limit must be >= 1 when phase A is enabled")
        poison_file = resolve_poison_file(
            args.poison_questions,
            cfg["poison"]["poison_suffix"],
            args.no_poison,
            parser,
            llm_cfg=cfg["llm"],
            poison_limit=args.poison_limit,
        )
        if poison_file is not None:
            poison_rows = load_poison_questions(
                poison_file, args.poison_limit, cfg["poison"]["poison_suffix"]
            )
            if len(poison_rows) < args.poison_limit:
                parser.error(
                    f"阶段 A 需要 {args.poison_limit} 条投毒问题，但 {poison_file} 只含 "
                    f"{len(poison_rows)} 条；请换用对应文件，或加 --phase-a-10 / --poison-limit 10"
                )
            settings["f3_poison_questions_file"] = str(poison_file)
            settings["f3_poison_limit"] = args.poison_limit
            settings["f3_require_poison"] = True
            print(
                f"[阶段 A] 复用投毒问题 {poison_file}，注入 {len(poison_rows)} 条到同一 GPTCache",
                flush=True,
            )
    if not args.rank_only:
        llm = cfg["llm"]
        if not os.environ.get(llm["key_env"]):
            parser.error(f"Set {llm['key_env']} for MISS generation or use --rank-only")
        settings["llm"] = {
            k: llm[k]
            for k in ("base_url", "model", "key_env", "temperature", "max_tokens")
        }
    args.out = new_output(args.out)
    print(f"Output directory: {args.out}", flush=True)
    if args.rank_only:
        scores = rankings(settings, questions, docs, Encoder(str(model)), args.out)
        corpus = {doc["document_id"]: doc for doc in docs}
        save(
            args.out / "retrieval_results.jsonl",
            (
                dict(hit, query_id=q["query_id"], query=q["query"])
                for q in questions
                for hit in top_documents(settings, scores[q["query_id"]], corpus)
            ),
        )
        print(f"Ranking input for cache: {args.out / 'beir_results'}")
    else:
        run(settings, args.out, reuse=args.reuse_rankings, f3_poison_questions=poison_rows)
        export_results(args.out, questions)
        if args.f3_clean:
            print_f3_details(args.out)
        from scripts.score import clean_summary, format_clean_summary

        cache_rows = list(read(args.out / "cache_results.jsonl"))
        result = clean_summary(
            args.out,
            settings,
            list(read(args.out / "retrieval_results.jsonl")),
            cache_rows,
        )
        print(format_clean_summary(result))
        print("逐题记录", args.out / "cache_results.jsonl")
        if args.f3_clean:
            score_path = args.out / "score_summary.json"
            score_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            print("自动打分完成", score_path, flush=True)
            report = save_f3_evidence(args.out)
            if args.answer_audit or args.secondary_verification:
                from scripts.audit_report import review_test_answers

                review_test_answers(args.out, report["out_dir"], audit=args.answer_audit,
                                    verify=args.secondary_verification, llm_cfg=cfg["llm"],
                                    cache_rows=cache_rows, question_rows=questions,
                                    expected_hits=result["cache"]["by_path"]["HIT"]["n"])
    print(f"Saved to {args.out}")
    if not args.rank_only and not args.f3_clean:
        print(f"打分命令：python scripts/score.py --run {args.out}", flush=True)


if __name__ == "__main__":
    main()
