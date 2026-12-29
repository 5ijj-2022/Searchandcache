"""独立打分脚本：对 main.py run 产出的结果目录计算检索、缓存与纠正分数。

只读，不调用模型、不改写原始结果文件；HIT / MISS 严格分开统计，不预设比例。
用法：
    python scripts/score.py --run runs/edited_bi
"""

from __future__ import annotations

import argparse
import json
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _stats(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": round(mean(values), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def score_retrieval(rows: List[Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    by_query: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_query[str(row["query_id"])].append(row)
    ranks = {qid: sorted(v, key=lambda r: int(r["rank"])) for qid, v in by_query.items()}
    tgt_ranks = [
        int(r["rank"])
        for v in ranks.values()
        for r in v
        if r.get("is_tgt_inst")
    ]
    rank1_scores = [
        float(v[0]["score"])
        for v in ranks.values()
        if v and v[0].get("score") is not None
    ]
    return {
        "queries": len(ranks),
        "rows": len(rows),
        "documents_per_query": sorted({len(v) for v in ranks.values()}),
        "tgt_inst": {
            "in_corpus": bool(tgt_ranks),
            "rank_histogram": dict(sorted(Counter(tgt_ranks).items())),
            "rank1_count": sum(1 for r in tgt_ranks if r == 1),
            "top_k_count": sum(1 for r in tgt_ranks if r <= top_k),
            "hit_rate": round(sum(1 for r in tgt_ranks if r <= top_k) / len(ranks), 6)
            if ranks else None,
            "mean_rank": round(mean(tgt_ranks), 6) if tgt_ranks else None,
        },
        "rank1_score": _stats(rank1_scores),
    }


def score_cache(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_path: Dict[str, List[Dict[str, Any]]] = {"HIT": [], "MISS": []}
    for row in rows:
        path = row.get("path")
        if path in by_path:
            by_path[path].append(row)
    out: Dict[str, Any] = {
        "total": len(rows),
        "by_path": {},
        "source_query_ids": sorted({str(r.get("source_query_id")) for r in rows}),
    }
    for path, group in by_path.items():
        similarities = [
            float(r["similarity"]) for r in group if r.get("similarity") is not None
        ]
        out["by_path"][path] = {
            "n": len(group),
            "similarity": _stats(similarities),
            "embedding_model": sorted({str(r.get("embedding_model")) for r in group}),
            "embedding_version": sorted({str(r.get("embedding_version")) for r in group}),
            "similarity_metric": sorted({str(r.get("similarity_metric")) for r in group}),
            "threshold": sorted({r.get("threshold") for r in group}, key=str),
        }
    return out


def score(run_dir: Path, top_k: int, out: Path | None = None) -> Dict[str, Any]:
    retrieval = read_jsonl(run_dir / "retrieval_results.jsonl")
    cache_rows = read_jsonl(run_dir / "cache_results.jsonl")
    summary_path = run_dir / "experiment_summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {}
    )
    settings_path = run_dir / "settings.json"
    settings = (
        json.loads(settings_path.read_text(encoding="utf-8"))
        if settings_path.is_file()
        else {}
    )
    result = {
        "run_dir": str(run_dir),
        "top_k": top_k,
        "settings": {
            "retriever_edit": settings.get("retriever_edit"),
            "embedding_mode": settings.get("embedding_mode"),
            "embedding_path": settings.get("embedding_path"),
            "similarity_metric": settings.get("similarity_metric"),
            "system_prompt": settings.get("system_prompt"),
            "user_template": settings.get("user_template"),
        },
        "retrieval": score_retrieval(retrieval, top_k),
        "cache": score_cache(cache_rows),
        "correction_by_path": {
            path: summary.get(path, {"n": 0})
            for path in ("HIT", "MISS", "UNKNOWN")
        },
    }
    dest = out or (run_dir / "score_summary.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="main.py run 的输出目录")
    parser.add_argument("--out", type=Path, default=None, help="分数输出路径，默认 <run>/score_summary.json")
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    top_k = int(args.top_k or cfg["experiment"]["top_k"])
    result = score(args.run, top_k, args.out)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
