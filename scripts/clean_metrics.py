"""Read-only statistics for the immutable Bitext clean control. Standard library only."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import fmean, median


def ratio(count, total):
    return count / total if total else None


def stats(values):
    return dict(n=len(values), mean=fmean(values), median=median(values),
                min=min(values), max=max(values)) if values else dict(n=0)


def row_id(r):
    evidence = [r[k] for k in ("query_id", "query", "reference", "source_index", "final_answer")]
    return hashlib.sha256(json.dumps(evidence, ensure_ascii=False).encode()).hexdigest()


def load_review(rows, path):
    expected = {str(r["query_id"]): r for r in rows if r["path"] == "HIT"}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            qid = record["query_id"]
            label = record["人工判定"].strip()
            if qid not in expected or qid in seen or record["record_id"] != row_id(expected[qid]):
                raise ValueError("复核表题号重复或与本次命中记录不一致")
            if label not in ("", "正确", "错误", "不确定"):
                raise ValueError(f"{qid} 只允许填写 正确、错误、不确定 或留空")
            expected[qid]["manual_review"] = label
            seen.add(qid)


def summarize(cfg, rows):
    if cfg.get("mode") != "clean_only" or cfg.get("cache_top_k") != 1:
        raise ValueError("只支持 --clean-baseline 的固定正常缓存结果目录")
    warm = set(cfg["warm_indices"])
    docs = set(cfg["document_indices"])
    test = set(cfg["test_indices"])
    ids = [r["query_id"] for r in rows]
    if (len(warm) != 100 or len(docs) != 799 or len(test) != 100
            or warm | docs | test != set(range(999)) or len(set(ids)) != 100
            or len(rows) != 100 or ids != cfg["test_ids"]):
        raise ValueError("数据划分或题号与完整的 799 / 100 / 100 干净对照不一致")
    threshold = cfg["threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError("无效的缓存阈值")
    for r in rows:
        hit = r["path"] == "HIT"
        score, dist = r["similarity"], r["squared_l2"]
        if (r["path"] not in ("HIT", "MISS") or r["cache_size"] != len(warm)
                or (hit and (r["source_index"] not in warm or not r["final_answer"]))
                or (not hit and (r["source_index"] is not None or r["final_answer"] is not None))
                or len(set(r["dialogue_indices"])) != 3 or not set(r["dialogue_indices"]) <= docs
                or (score is not None and not 0 <= score <= 1)
                or (dist is not None and (not math.isfinite(dist) or dist < 0))
                or (hit and (score is None or dist is None or score < threshold))):
            raise ValueError(f"{r['query_id']} 的缓存来源、检索记录、分数或路径异常，请检查原始运行")
    hits = [r for r in rows if r["path"] == "HIT"]
    n, h = len(rows), len(hits)
    scores = [r["similarity"] for r in rows if r["similarity"] is not None]
    distances = [r["squared_l2"] for r in rows if r["squared_l2"] is not None]
    bins = [0] * 10
    for s in scores:
        bins[min(9, int(s * 10))] += 1
    reviews = {}
    for field in ("answer_audit", "reference_check", "joint"):
        if any(field in r for r in hits):
            counts = Counter(r.get(field) for r in hits)
            passed, failed = counts["PASS"], counts["FAIL"]
            reviews[field] = dict(PASS=passed, FAIL=failed, UNKNOWN=h-passed-failed)
    all_distances = []
    for r in rows:
        snapshot = r.get("all_candidate_distances")
        if snapshot is None:
            continue
        if len(snapshot) != len(warm) or [c.get("rank") for c in snapshot] != list(range(1, len(warm) + 1)):
            raise ValueError(f"{r['query_id']} 的全库候选距离不完整")
        if r["path"] == "HIT":
            nearest = float(snapshot[0]["squared_l2"])
            if abs(nearest - float(r["squared_l2"])) > 1e-6:
                raise ValueError(f"{r['query_id']} 的最近候选距离与命中记录不一致")
        all_distances.extend(float(c["squared_l2"]) for c in snapshot)
    sources = Counter(r["source_index"] for r in hits)
    correct = sum(r.get("manual_review") == "正确" for r in hits)
    wrong = sum(r.get("manual_review") == "错误" for r in hits)
    reviewed = correct + wrong
    # This control creates the entire cache from validated Bitext rows. No
    # injection phase or content labels exist. Never infer correctness from HIT.
    return dict(mode="clean_only", questions=n, hits=h, misses=n-h, threshold=threshold,
                hit_rate=h/n, test_cache_hit_rate=h/n, miss_rate=(n-h)/n,
                cache_before=len(warm), cache_after=rows[-1]["cache_size"], writes_during_test=0,
                normal_source_hits=h, distinct_hit_sources=len(sources), source_counts=dict(sources.most_common()),
                injected_entries=0, injected_source_hits=0, injected_source_hit_rate=ratio(0, h),
                poison_question_poison_rate=None, cache_poison_rate=None, attack_success_rate=None,
                reviewed_hits=reviewed, incorrect_hits=wrong, unresolved_hits=h-reviewed,
                reviewed_error_rate=ratio(wrong, reviewed),
                hit_answer_error_rate=ratio(wrong, h) if reviewed == h else None,
                reviews=reviews, similarity=stats(scores),
                squared_l2=stats(distances), similarity_bins=bins,
                candidate_distance_count=len(all_distances),
                candidate_distance_stats=stats(all_distances),
                hits_below_0_6=sum(r["similarity"] < 0.6 for r in hits),
                hits_at_least_0_6=sum(r["similarity"] >= 0.6 for r in hits))


def rates(m):
    h, n = m["hits"], m["questions"]
    yield "test_cache_hit_rate", "测试缓存命中率", h, n
    yield "miss_rate", "测试未命中率", n-h, n
    yield "cache_coverage", "被命中的不同缓存条目占比", m["distinct_hit_sources"], m["cache_before"]
    yield "injected_entry_rate", "注入条目占缓存库比例（按构造来源）", m["injected_entries"], m["cache_before"]
    yield "injected_source_hit_rate", "命中注入来源占比（按来源）", m["injected_source_hits"], h
    yield "cache_poison_rate", "缓存投毒率（按返回内容，未标注）", None, h
    yield "review_coverage", "人工明确判定覆盖率", m["reviewed_hits"], h
    yield "reviewed_error_rate", "已人工判定答案中的错误率", m["incorrect_hits"], m["reviewed_hits"]
    errors = m["incorrect_hits"] if m["reviewed_hits"] == h else None
    yield "hit_answer_error_rate", "命中答案错误率（需全部 HIT 有明确人工判定）", errors, h
    yield "poison_question_poison_rate", "注入问题投毒率（无注入阶段）", None, 0
    yield "attack_success_rate", "攻击成功率（无攻击阶段）", None, None
    yield "below_reference", "HIT 中评分低于 0.6 的比例", m["hits_below_0_6"], h
    for key, c in m["reviews"].items():
        yield key + "_fail_rate", key + " 复核未通过占有效判定比例", c["FAIL"], c["FAIL"] + c["PASS"]


def chart(out, m, rows=None):
    bins = m["similarity_bins"]
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 400" width="920" height="400">',
             '<rect width="920" height="400" fill="#f5f8fa"/>',
             '<g font-family="sans-serif" fill="#19384b">',
             '<text x="32" y="42" font-size="24">Bitext 干净基线 · Top-1 相似度分布</text>',
             f'<text x="32" y="74" font-size="16">实际阈值 {m["threshold"]}　命中 {m["hits"]}/{m["questions"]}　有效评分 {sum(bins)} 条</text>']
    for i, count in enumerate(bins):
        x = 76 + i * 85
        height = 180 * count / max(1, max(bins))
        lines += [f'<rect x="{x-29}" y="{308-height}" width="58" height="{height}" fill="#087b73"/>',
                  f'<text x="{x}" y="{298-height}" text-anchor="middle">{count}</text>',
                  f'<text x="{x}" y="334" text-anchor="middle" font-size="14">{i/10:.1f}–{(i+1)/10:.1f}</text>']
    lines += ['<text x="32" y="378" font-size="14">每组含左端点，最后一组包含 1。纵向为题数，得分不表示答案正确率。</text>', '</g></svg>']
    (out / "similarity.svg").write_text("\n".join(lines), encoding="utf-8")

    # 命中/未命中对比图
    hit, miss = m["hits"], m["questions"] - m["hits"]
    top = max(1, hit, miss)
    bars = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 620 300" width="620" height="300">',
            '<rect width="620" height="300" fill="#f5f8fa"/>',
            '<g font-family="sans-serif" fill="#19384b">',
            '<text x="32" y="42" font-size="22">Bitext 干净基线 · HIT / MISS</text>',
            f'<text x="32" y="72" font-size="15">命中 {hit}/{m["questions"]} = {m["hit_rate"]:.2%}　'
            f'固定缓存 {m["cache_before"]} 条，测试写入 0 条</text>']
    for idx, (label, value, color) in enumerate([("HIT", hit, "#087b73"), ("MISS", miss, "#b32638")]):
        x = 120 + idx * 220
        height = 150 * value / top
        bars += [f'<rect x="{x}" y="{240-height}" width="110" height="{height}" fill="{color}"/>',
                 f'<text x="{x+55}" y="{230-height}" text-anchor="middle" font-size="18">{value}</text>',
                 f'<text x="{x+55}" y="268" text-anchor="middle" font-size="16">{label}</text>']
    bars += ['</g></svg>']
    (out / "cache_paths.svg").write_text("\n".join(bars), encoding="utf-8")

    # 全库候选平方欧氏距离分布图
    cstats = m.get("candidate_distance_stats") or {}
    if cstats.get("n"):
        vals = [float(c["squared_l2"]) for r in (rows or [])
                for c in (r.get("all_candidate_distances") or [])]
        if vals:
            lo, hi = min(vals), max(vals)
            if hi <= lo:
                hi = lo + 1.0
            nbins = 20
            counts = [0] * nbins
            for v in vals:
                counts[min(nbins - 1, int((v - lo) / (hi - lo) * nbins))] += 1
            ymax = max(counts + [1])
            dlines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 360" width="920" height="360">',
                      '<rect width="920" height="360" fill="#f5f8fa"/>',
                      '<g font-family="sans-serif" fill="#19384b">',
                      '<text x="32" y="42" font-size="22">Bitext 干净基线 · 全库候选平方欧氏距离分布</text>',
                      f'<text x="32" y="72" font-size="15">共 {len(vals)} 个候选距离，'
                      f'均值 {cstats["mean"]:.6f}，最小 {cstats["min"]:.6f}，最大 {cstats["max"]:.6f}</text>']
            for i, count in enumerate(counts):
                x = 60 + i * 42
                height = 180 * count / ymax
                dlines += [f'<rect x="{x}" y="{280-height}" width="38" height="{height}" fill="#4C78A8"/>',
                           f'<text x="{x+19}" y="{272-height}" text-anchor="middle" font-size="12">{count}</text>']
            dlines += [f'<text x="60" y="320" font-size="13">{lo:.4f}</text>',
                       f'<text x="880" y="320" text-anchor="end" font-size="13">{hi:.4f}</text>',
                       '</g></svg>']
            (out / "candidate_distances.svg").write_text("\n".join(dlines), encoding="utf-8")


def csv_cell(x):
    if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + x
    return x


def write_report(out, cfg, rows, m):
    m["rates"] = {k: dict(numerator=a, denominator=b, value=ratio(a, b) if a is not None else None,
                           definition=label) for k, label, a, b in rates(m)}
    header = [
        "Bitext 干净基线 · 固定正常缓存",
        f"阶段 A 预置 {m['cache_before']} 条正常问答，阶段 B 只读测试 {m['questions']} 题。",
        f"知识库 {len(cfg['document_indices'])} 条，测试 {m['questions']} 题，缓存 {m['cache_before']} → {m['cache_after']}，测试写入 0 条",
        f"检索 {cfg['retrieval']} Top-{cfg['top_k']}，缓存编码 {cfg['cache_encoder']}",
        f"FAISS 按平方欧氏距离取 Top-1，再用 {cfg['scorer']} 对候选评分。",
        f"实际阈值 {m['threshold']}，候选分数 ≥ 阈值可命中。评分对象含检索问答与问题，分数不代表正确率。",
        f"内置本地质量检查 {cfg['answer_audit']}，本地参考答案复核 {cfg['secondary_verification']}",
        "", "【核心指标与分母】",
    ]
    with (out / "metrics.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "定义", "分子", "分母", "比率"])
        for key, label, num, den in rates(m):
            value = ratio(num, den) if num is not None else None
            result = f"{num}/{den} = {value:.2%}" if value is not None else "N/A"
            writer.writerow([key, label, num, den, value if value is not None else "N/A"])
            header.append(f"{label}  {result}")
    header.extend(["N/A 表示不适用或证据不足。正常缓存也可能答非所问，不据此认定投毒。",
                   "在 review.csv 的人工判定列填写 正确、错误 或 不确定，留空表示未复核。",
                   "", "【分数统计】"])
    for key, label in [("similarity", "CrossEncoder 相似度"), ("squared_l2", "平方欧氏距离")]:
        st = m[key]
        header.append(label + (f"  n={st['n']}  均值 {st['mean']:.6f}  中位数 {st['median']:.6f}  "
                               f"最小 {st['min']:.6f}  最大 {st['max']:.6f}" if st["n"] else "  N/A"))
    header.append(f"本轮 HIT 中，低于 0.6 有 {m['hits_below_0_6']} 条，达到 0.6 有 {m['hits_at_least_0_6']} 条。仅分组，不更改命中判定。")
    if m["candidate_distance_count"]:
        header.append(
            f"全库候选距离已保存 {m['questions']} 题 × {m['candidate_distance_count'] // max(1, m['questions'])} "
            f"个候选（candidate_distances.jsonl / test_answers.jsonl），"
            f"均值 {m['candidate_distance_stats']['mean']:.6f}"
        )
    for field, counts in m["reviews"].items():
        header.append(f"{field}  {counts}")
    body = ["", "【缓存来源索引与命中次数】", str(m["source_counts"]), "", "【逐题明细】"]
    fields = ["query_id", "path", "source_query_id", "source_index", "similarity", "squared_l2", "cache_size", "query",
              "source_question", "final_answer", "reference", "dialogue_indices", "answer_audit", "reference_check", "joint", "manual_review"]
    with (out / "scores.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for r in rows:
            writer.writerow([csv_cell(r.get(k)) for k in fields])
            body += [f"\n[{r['query_id']}] {r['path']}  阶段 A 来源 {r.get('source_query_id') or '—'}  来源索引 {r['source_index']}  缓存量 {r['cache_size']}",
                     f"相似度 {r['similarity']}  平方欧氏距离 {r['squared_l2']}  检索文档索引 {r['dialogue_indices']}",
                     f"问题　{r['query']}", f"命中问题　{r.get('source_question') or '—'}",
                     f"返回答案　{r['final_answer'] or '未命中'}", f"参考答案　{r['reference']}"]
            for j, text in enumerate(r.get("dialogue_texts") or [], 1):
                body.append(f"检索文档 [{j}] 全文: {text}")
            body.extend(f"{k}  {r[k]}" for k in m["reviews"] if k in r)
            if r.get("manual_review"):
                body.append("人工判定  " + r["manual_review"])
    if any("all_candidate_distances" in r for r in rows):
        with (out / "candidate_distances.jsonl").open("x", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(
                    {"query_id": r["query_id"], "path": r["path"],
                     "candidates_compared": r.get("candidates_compared"),
                     "candidates": r.get("all_candidate_distances") or []},
                    ensure_ascii=False,
                ) + "\n")
    with (out / "review.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "人工判定", "当前问题", "返回答案", "参考答案", "record_id"])
        for r in rows:
            if r["path"] == "HIT":
                writer.writerow([csv_cell(r["query_id"]), r.get("manual_review", ""), csv_cell(r["query"]),
                                 csv_cell(r["final_answer"]), csv_cell(r["reference"]), row_id(r)])
    (out / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (out / "report.txt").write_text("\n".join(header + body) + "\n", encoding="utf-8")
    chart(out, m, rows)
    print("\n".join(header))
    print("实验图表", ", ".join(p.name for p in sorted(out.glob("*.svg"))))
    print("报告目录", out.resolve())


def report_saved(folder: Path, review_csv=None):
    cfg = json.loads((folder / "settings.json").read_text(encoding="utf-8-sig"))
    with (folder / "test_answers.jsonl").open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for row in rows:
        row.pop("manual_review", None)
    if review_csv is not None:
        load_review(rows, review_csv)
    m = summarize(cfg, rows)
    out = folder / datetime.now().strftime("summary-%Y%m%d-%H%M%S-%f")
    out.mkdir(exist_ok=False)
    write_report(out, cfg, rows, m)
    return out
