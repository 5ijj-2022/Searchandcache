"""历史异常样本离线读取与分类统计（与正常生成数据分开保存）。

用法：
  python scripts/analyze_historical_anomalies.py --input D:/EdgeXiaZai/DisarmRAG-poisoning-attack-main/results/adv_targeted_results/nq.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data_manager import classify_historical_anomalies, load_disarmrag_adv_targeted
from src.utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--input", default=None, help="DisarmRAG adv_targeted_results/*.json 路径")
    parser.add_argument("--out", default="results/historical_anomaly_stats.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = cfg.path("upstream.disarmrag_root")
    rel = cfg.get("upstream.adv_targeted_results", "")
    inp = Path(args.input) if args.input else (root / str(rel) if root and rel else None)
    if inp is None or not inp.exists():
        raise FileNotFoundError(f"历史异常样本文件不存在: {inp}（请用 --input 指定）")
    samples = load_disarmrag_adv_targeted(inp)
    stats = classify_historical_anomalies(samples)
    stats["source_file"] = str(inp)
    stats["output_file"] = str(cfg.root_path(args.out))
    write_json(cfg.root_path(args.out), stats)
    print(stats)


if __name__ == "__main__":
    main()
