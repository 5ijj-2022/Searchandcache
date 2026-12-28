"""校验六个实验结果文件完整、query_id 全链路可追踪、HIT/MISS 分离统计。"""

from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent) if False else "..")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.utils import read_json, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = cfg.path("project.output_dir")
    assert out is not None

    required = ["questions.jsonl", "retrieval_results.jsonl", "cache_results.jsonl",
                "correction_results.jsonl", "experiment_summary.json", "experiment_summary.csv"]
    missing = [f for f in required if not (out / f).exists()]
    if missing:
        print("缺失结果文件:", missing)
        sys.exit(1)

    q_ids = {str(r["query_id"]) for r in read_jsonl(out / "questions.jsonl")}
    ret_ids = {str(r["query_id"]) for r in read_jsonl(out / "retrieval_results.jsonl")}
    cache_ids = {str(r["query_id"]) for r in read_jsonl(out / "cache_results.jsonl")}
    corr = read_jsonl(out / "correction_results.jsonl")
    corr_ids = {str(r["query_id"]) for r in corr}
    summary = read_json(out / "experiment_summary.json")

    paths = sorted({r.get("path") for r in corr})
    by_path = summary.get("cache_results_by_path", {})
    assert set(by_path.keys()) == {"HIT", "MISS"}, "summary 必须分离 HIT / MISS 路径"
    assert "overall" not in by_path and "combined" not in by_path, "禁止合并两条路径统计"

    ok = q_ids and ret_ids == q_ids and cache_ids == q_ids and corr_ids == q_ids
    print(json.dumps({
        "ok": ok,
        "query_count": len(q_ids),
        "retrieval_query_count": len(ret_ids),
        "cache_query_count": len(cache_ids),
        "correction_query_count": len(corr_ids),
        "paths_in_correction": paths,
        "unknown_field_counts": {
            k: sum(1 for r in corr if k in r.get("unknown_fields", []))
            for k in ("original_answer_correct", "retrieved_doc_provides_correct_info",
                      "cache_write_answer_correct", "cache_return_answer_correct",
                      "trusted_doc_verify_answer_correct", "error_corrected",
                      "correct_answer_wrongly_modified")
        },
    }, ensure_ascii=False, indent=2))
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
