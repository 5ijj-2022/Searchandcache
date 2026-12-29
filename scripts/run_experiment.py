"""实验主入口：python scripts/run_experiment.py [--config ...] [--set key=value] [--limit N] [--dry-run]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Searchandcache 检索+GPTCache 安全与可靠性实验")
    parser.add_argument("--config", default="config/default.yaml", help="统一配置文件路径")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="覆盖配置，例如 --set retrieval.top_k=3 --set seeds.dataset_sampling=12")
    parser.add_argument("--limit", type=int, default=None, help="仅运行前 N 条问题（调试用，非正式实验结果）")
    parser.add_argument("--dry-run", action="store_true", help="仅校验配置与数据加载，不写实验结果")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    result = run_experiment(cfg, limit=args.limit, dry_run=args.dry_run)
    if args.dry_run:
        import json
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
