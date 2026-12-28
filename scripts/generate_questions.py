"""按 NDSS request_generation.txt 生成 100 条正常用户问题（seed=42，15条/批）。

用法：
  export OPENAI_API_KEY=... && export OPENAI_BASE_URL=...
  python scripts/generate_questions.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.question_generator import generate_questions, intent_distribution
from src.utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--max-batches", type=int, default=20)
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = generate_questions(cfg, max_batches=args.max_batches)
    stats = {"count": len(result["questions"]),
             "intent_distribution": intent_distribution(result["questions"]),
             "params": result["params"],
             "questions_file": result["questions_file"],
             "raw_batches_file": result["raw_batches_file"]}
    write_json(cfg.path("project.output_dir") / "question_generation_stats.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
