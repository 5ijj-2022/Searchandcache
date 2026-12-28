"""从 Bitext SUBSCRIPTION 类别随机抽取 100 条（seed=12），保存为 questions_bitext_seed12.jsonl。

用法：
  python scripts/prepare_bitext.py
  python scripts/prepare_bitext.py --input-file D:/data/bitext_subscription.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data_manager import load_bitext_subscription, save_question_set
from src.question_generator import intent_distribution
from src.utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--input-file", default=None, help="本地 CSV/JSON/JSONL，离线使用")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--out", default="data/questions_bitext_seed12.jsonl")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = load_bitext_subscription(cfg, local_file=args.input_file,
                                    sample_size=args.sample_size, seed=args.seed)
    out = cfg.root_path(args.out)
    save_question_set(rows, out)
    stats = {"count": len(rows), "seed": args.seed,
             "intent_distribution": intent_distribution(rows),
             "tone_distribution": {k: sum(1 for r in rows if r.get("tone") == k)
                                   for k in sorted({r.get("tone", "UNKNOWN") for r in rows})},
             "output": str(out)}
    write_json(cfg.path("project.output_dir") / "bitext_sampling_stats.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
