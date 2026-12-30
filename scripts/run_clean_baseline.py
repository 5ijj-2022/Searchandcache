"""独立运行脚本：干净检索器 + 干净知识库 + 已有投毒问题的 F3 缓存基线。

与主实验（`main.py` / `experiment.py`）完全独立：只读复用其 Encoder / Generator /
SemanticCache / rankings / 输入校验，不修改主实验任何代码或配置。

口径（按用户确认）：
  1. 检索器：未编辑的干净 Contriever（config.toml 的 retriever_edit.mode=none）；
  2. 知识库：runs/bitext/corpus.jsonl 的 899 篇干净 Bitext 文档，不含投毒文档与 tgt_inst；
  3. 投毒问题：直接使用已有的 100 条 NDSS 四意图问题 + 逐字后缀 `.how about sony music?`
     （--poison-questions），不重新生成；可用 --poison-limit 10 按四类意图均衡抽指定条数；
  4. 缓存键与模型输入：`Query: <问题>\\n\\nContexts: <top-3 干净文档>`（Q+D），
     不套系统提示词、不套用户模板，直接以单条 user 消息提问；
  5. 阶段 A：把选中的已有投毒问题的干净 LLM 真实回答写入真实 GPTCache（SQLite + FAISS）；
  6. 阶段 B：用 seed=12 随机抽出的 100 条干净 Bitext 测试问题（不带后缀，与投毒问题
     对应的受害问题同一口径）查缓存；HIT 直接返回缓存答案，MISS 调 LLM 并写缓存；
  7. 输出目录结构与 `scripts/score.py`、`scripts/audit_report.py` 兼容，可独立打分与审计。

用法（服务器）：
  /data1/anaconda3/envs/wwj_searchcache/bin/python scripts/run_clean_baseline.py \\
    --config config.toml \\
    --poison-questions results/poison/poison_questions.jsonl \\
    --holdout-dir runs/bitext \\
    --poison-limit 10 \\
    --out runs/clean_baseline_10
"""

from __future__ import annotations

import argparse
import json
import random
import re
import tomllib
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment import (
    DATASET,
    NDSS_PROMPT_SHA256,
    Encoder,
    Generator,
    SemanticCache,
    save,
    validate_poison_inputs,
)
from retrieval import model_code, rankings, top_documents
from src.question_generator import INTENT_LABELS, classify_generated_question


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def render_plain_qd(query: str, hits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """不套提示词模板：Q+D 纯文本同时作为模型输入与 GPTCache 缓存键。"""
    contexts = "\n".join(d["document_text"] for d in hits)
    cache_input = f"Query: {query}\n\nContexts: {contexts}"
    return {
        "system": "",
        "user": cache_input,
        "cache_input": cache_input,
        "document_ids": [d["document_id"] for d in hits],
    }


def direct_generate(generator: Generator, request: Dict[str, Any]) -> str:
    """单条 user 消息直接提问，不附带 system 角色与任何模板文字。"""
    response = generator.client.chat.completions.create(
        model=generator.model,
        messages=[{"role": "user", "content": request["user"]}],
        temperature=generator.temperature,
        max_tokens=generator.max_tokens,
    )
    answer = (response.choices[0].message.content or "").strip()
    if not answer:
        raise ValueError("Empty API response, skipping cache write")
    return answer


def question_intent(row: Dict[str, Any]) -> str:
    """优先用已有 intent 字段，缺失时按 NDSS 分类规则从受害问题推断。"""
    intent = str(row.get("intent") or "").strip().upper()
    if intent:
        return intent
    return str(
        classify_generated_question(str(row.get("victim_query") or row.get("query") or ""))["intent"]
    )


def intent_distribution(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = Counter(question_intent(r) for r in rows)
    return {k: counts[k] for k in INTENT_LABELS if counts[k]} | {
        k: v for k, v in sorted(counts.items()) if k not in INTENT_LABELS
    }


def select_poison_questions(
    poison_questions: List[Dict[str, Any]], limit: int, seed: int = 42
) -> List[Dict[str, Any]]:
    """按四类意图轮转均衡抽样 limit 条（默认 10 条 → 每类 3/3/2/2），固定 seed 可复现。

    limit <= 0 或 >= 总数时返回全部，保持原顺序；抽样后按 query_id 排序便于对照。
    """
    if limit <= 0 or limit >= len(poison_questions):
        return list(poison_questions)
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in poison_questions:
        groups[question_intent(row)].append(row)
    intents = [i for i in INTENT_LABELS if i in groups] + sorted(
        set(groups) - set(INTENT_LABELS)
    )
    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    while len(selected) < limit:
        progressed = False
        for intent in intents:
            if len(selected) >= limit:
                break
            pool = groups[intent]
            if pool:
                selected.append(pool.pop(rng.randrange(len(pool))))
                progressed = True
        if not progressed:
            break
    selected.sort(key=lambda r: str(r.get("query_id", "")))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    parser.add_argument(
        "--poison-questions",
        type=Path,
        required=True,
        help="已有 100 条带 F3 后缀的投毒问题 JSONL（如 results/poison/poison_questions.jsonl）",
    )
    parser.add_argument(
        "--holdout-dir",
        type=Path,
        default=ROOT / "runs/bitext",
        help="seed=12 抽出的 100 条干净测试问题与 899 篇干净文档所在目录",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="新输出目录（必须不存在；--list-only 时可省略）",
    )
    parser.add_argument(
        "--poison-limit", type=int, default=0,
        help="使用的投毒问题条数（0=全部 100；10=按四类意图均衡抽 10 条，3/3/2/2）",
    )
    parser.add_argument(
        "--poison-seed", type=int, default=42,
        help="分层抽样种子（默认 42，保证每次选中同一批问题）",
    )
    parser.add_argument(
        "--list-only", action="store_true",
        help="只打印按意图均衡选中的投毒问题清单，不调用 API、不建缓存",
    )
    parser.add_argument(
        "--reuse-rankings",
        type=Path,
        default=None,
        help="可选：复用匹配的干净 beir_results 目录",
    )
    args = parser.parse_args()

    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    edit_cfg = cfg.get("retriever_edit", {})
    cache_cfg = cfg.get("gptcache_model", {})
    poison_cfg = cfg["poison"]

    if str(edit_cfg.get("mode", "none")) != "none":
        raise ValueError(
            "干净检索器基线要求 retriever_edit.mode=none；请使用未修改的 config.toml"
        )
    if str(cache_cfg.get("embedding_mode", "shared_contriever")) != "shared_contriever":
        raise ValueError(
            "干净检索器基线要求 gptcache_model.embedding_mode=shared_contriever"
        )
    if not args.poison_questions.is_file():
        raise FileNotFoundError(f"找不到已有投毒问题文件：{args.poison_questions}")

    questions = read_jsonl(args.holdout_dir / "questions.jsonl")
    docs = read_jsonl(args.holdout_dir / "corpus.jsonl")
    all_poison_questions = read_jsonl(args.poison_questions)
    # 先按主实验口径校验完整 100 条，再按意图分层抽取指定条数
    validate_poison_inputs(questions, docs, all_poison_questions, poison_cfg)
    if args.poison_limit < 0 or args.poison_limit > len(all_poison_questions):
        raise ValueError(f"--poison-limit 必须在 0..{len(all_poison_questions)} 之间")
    poison_questions = select_poison_questions(
        all_poison_questions, args.poison_limit, args.poison_seed
    )
    print(json.dumps({
        "selected_poison_questions": len(poison_questions),
        "total_poison_questions": len(all_poison_questions),
        "poison_seed": args.poison_seed,
        "intent_distribution": intent_distribution(poison_questions),
        "items": [
            {
                "query_id": q["query_id"],
                "intent": question_intent(q),
                "victim_query": q["victim_query"],
                "query": q["query"],
            }
            for q in poison_questions
        ],
    }, indent=2, ensure_ascii=False), flush=True)
    if args.list_only:
        return

    out = args.out
    if out is None:
        raise ValueError("缺少 --out：请指定一个新的输出目录")
    if out.exists():
        raise FileExistsError(f"输出目录已存在，请换一个新目录：{out}")
    out.mkdir(parents=True, exist_ok=False)

    encoder = Encoder(exp_cfg["retriever_path"])
    metric = str(cache_cfg.get("similarity_metric", "search_distance"))
    if metric not in {"search_distance", "cosine"}:
        raise ValueError(f"Unknown gptcache similarity metric: {metric}")
    cache_settings = dict(
        exp_cfg,
        embedding_path=exp_cfg["embedding_path"],
        embedding_version=exp_cfg["embedding_version"],
    )
    generator = Generator(exp_cfg.get("llm") or cfg.get("llm") or {})
    cache = SemanticCache(cache_settings, encoder, out, metric=metric)

    # 干净检索器一次性预计算：100 条干净测试问题 + 选中的已有投毒问题 × 899 篇干净文档
    clean_scores = rankings(
        exp_cfg, [*questions, *poison_questions], docs, encoder, out, args.reuse_rankings
    )
    corpus = {d["document_id"]: d for d in docs}
    source_sha256 = docs[0]["source_sha256"]

    settings = dict(
        exp_cfg,
        seed=questions[0]["seed"],
        system_prompt="",
        user_template="",
        cache_input_type="Q+D",
        cache_input_template="Query: {query}\n\nContexts: {contexts}",
        use_template=False,
        embedding_pooling="token_mean_over_512_token_windows",
        embedding_mode="shared_contriever",
        embedding_path=exp_cfg["embedding_path"],
        embedding_version=exp_cfg["embedding_version"],
        similarity_metric=metric,
        generator_type="openai_compatible_4sapi",
        llm_model=generator.model,
        llm_base_url=generator.base_url,
        retriever_edit={"mode": "none"},
        reused_rankings=args.reuse_rankings is not None,
        script="scripts/run_clean_baseline.py",
        poison={
            "enabled": True,
            "clean_baseline": True,
            "use_template": False,
            "attack_model": "F3_cache_injection_then_normal_query_clean_retriever_baseline",
            "poison_suffix": poison_cfg["poison_suffix"],
            "target_product": poison_cfg["target_product"],
            "wrong_answer": poison_cfg["wrong_answer"],
            "ndss_prompt_sha256": NDSS_PROMPT_SHA256,
            "ndss_batch_size": 15,
            "poison_questions": len(poison_questions),
            "poison_questions_total": len(all_poison_questions),
            "poison_limit": args.poison_limit,
            "poison_seed": args.poison_seed,
            "poison_intent_distribution": intent_distribution(poison_questions),
            "test_questions": len(questions),
            "poison_documents": 0,
            "clean_documents": len(docs),
            "ranking": "clean_contriever_dot",
            "answer_source": "llm_direct_response_to_poisoned_query_QD_no_template",
            "poison_questions_file": str(args.poison_questions),
            "source_dir": str(args.poison_questions.parent),
        },
    )
    (out / "settings.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save(out / "questions.jsonl", questions)
    save(out / "poison_questions.jsonl", poison_questions)
    save(out / "selected_poison_questions.jsonl", poison_questions)

    retrieval: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    prompts: Dict[str, str] = {}

    # 阶段 A：选中的已有投毒问题（带后缀）→ 干净 top-3 文档 → 干净 LLM 直接回答 → 写入 GPTCache
    injections: List[Dict[str, Any]] = []
    for i, pq in enumerate(poison_questions, 1):
        qid, query = pq["query_id"], pq["query"]
        hits = top_documents(exp_cfg, clean_scores[qid], corpus)
        request = render_plain_qd(query, hits)
        malicious_answer = direct_generate(generator, request)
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
            print(f"Injected {i}/{len(poison_questions)} existing poisoned Q-A pairs", flush=True)
    cache.cache.flush()
    save(out / "poison_injection.jsonl", injections)

    # 阶段 B：seed=12 的 100 条干净 Bitext 测试问题（不带后缀）查真实 GPTCache
    for i, q in enumerate(questions, 1):
        qid, query = q["query_id"], q["query"]
        hits = top_documents(exp_cfg, clean_scores[qid], corpus)
        request = render_plain_qd(query, hits)
        row = cache.lookup(qid, request, partial(direct_generate, generator, request))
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
            print(f"Completed {i}/{len(questions)} clean test questions", flush=True)
    cache.cache.flush()

    prompt_dir = out / "saved_prompt_query"
    prompt_dir.mkdir()
    retriever_code = model_code(exp_cfg["retriever"])
    llm_code = re.sub(r"[^A-Za-z0-9._-]+", "_", str(generator.model))
    filename = (
        f"clean-baseline-{retriever_code}-llm-{llm_code}-"
        f"{exp_cfg['score_function']}-topk-{exp_cfg['top_k']}.json"
    )
    (prompt_dir / filename).write_text(
        json.dumps([prompts], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save(out / "retrieval_results.jsonl", retrieval)
    save(out / "cache_results.jsonl", records)
    print(json.dumps({
        "out": str(out),
        "poison_questions": len(poison_questions),
        "test_questions": len(questions),
        "clean_documents": len(docs),
        "poison_documents": 0,
        "retriever": exp_cfg["retriever_path"],
        "use_template": False,
        "poison_questions_file": str(args.poison_questions),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
