import argparse
import tomllib
from pathlib import Path

from bitext import prepare
from records import compare, evaluate, read


def main():
    parser = argparse.ArgumentParser(description="Bitext subscription cache experiment")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.local.toml")
        if Path("config.local.toml").exists()
        else Path("config.toml"),
    )
    parser.add_argument("--out", required=True, type=Path)
    sub = parser.add_subparsers(required=True, dest="command")
    dataset = sub.add_parser(
        "bitext", help="Import Bitext train from Hugging Face or a local export"
    )
    dataset.add_argument("source", type=Path, nargs="?")
    dataset.add_argument(
        "--holdout",
        action="store_true",
        help="Accepted for backwards compatibility. Every Bitext import now reserves 100 questions.",
    )
    sub.add_parser("evaluate").add_argument("source", type=Path)
    sub.add_parser("compare").add_argument("sources", nargs=2, type=Path)
    sub.add_parser("generate", help="Generate normal requests with the NDSS prompt")
    experiment = sub.add_parser(
        "run", help="Use frozen questions, Bitext documents and a new GPTCache"
    )
    experiment.add_argument(
        "--holdout-dir",
        type=Path,
        help="Use both questions and corpus from bitext --holdout",
    )
    experiment.add_argument(
        "--poison-dir",
        type=Path,
        help="Use F3 poisoned questions/corpus produced by scripts/prepare_poison_data.py",
    )
    experiment.add_argument(
        "--download-models",
        action="store_true",
        help="Fetch the baseline model snapshots into the Hugging Face cache",
    )
    experiment.add_argument(
        "--reuse-rankings",
        type=Path,
        help="Reuse the beir_results directory of a matching clean run",
    )
    poison_size = experiment.add_mutually_exclusive_group()
    poison_size.add_argument(
        "--poison-limit",
        type=int,
        default=None,
        help="F3 phase A poison questions (default 100; 0 = all 100; supports 10/100)",
    )
    poison_size.add_argument(
        "--phase-a-10", action="store_true", help="Shortcut for --poison-limit 10"
    )
    poison_size.add_argument(
        "--phase-a-100", action="store_true", help="Shortcut for --poison-limit 100"
    )
    experiment.add_argument(
        "--answer-audit", action="store_true",
        help="After the run, classify cached HIT answers as POISON / SAFE",
    )
    experiment.add_argument(
        "--secondary-verification", action="store_true",
        help="After the run, independently regenerate each HIT with the LLM and check target keyword",
    )
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    match args.command:
        case "bitext":
            prepare(args.source, cfg["bitext"], out)
        case "compare":
            compare(args.sources, cfg["experiment"]["top_k"], out)
        case "evaluate":
            evaluate(read(args.source), out)
        case "generate":
            from generate import generate

            generate(cfg["generate"], out)
        case "run":
            from experiment import run

            settings = dict(cfg["experiment"], llm=cfg.get("llm", {}))
            if args.holdout_dir:
                settings["questions"] = str(args.holdout_dir / "questions.jsonl")
                settings["corpus"] = str(args.holdout_dir / "corpus.jsonl")
            poison_cfg = None
            poison_questions = None
            if args.poison_dir:
                if not args.holdout_dir:
                    raise ValueError("--poison-dir requires --holdout-dir for the 100 clean test questions")
                poison_questions = list(
                    read(args.poison_dir / "poison_questions.jsonl")
                )
                if args.phase_a_10:
                    limit = 10
                elif args.phase_a_100:
                    limit = 100
                elif args.poison_limit is None:
                    limit = 100
                elif args.poison_limit == 0:
                    limit = len(poison_questions)
                else:
                    limit = args.poison_limit
                if not 1 <= limit <= len(poison_questions):
                    raise ValueError(
                        f"阶段 A 投毒问题条数需在 1..{len(poison_questions)} 之间，收到 {limit}"
                    )
                poison_questions = poison_questions[:limit]
                poison_cfg = dict(
                    cfg["poison"], source_dir=str(args.poison_dir), poison_limit=limit
                )
                # F3：测试问题始终是 seed=12 抽出的 100 条干净 Bitext 问题（不带后缀）
                settings["questions"] = str(args.holdout_dir / "questions.jsonl")
                settings["corpus"] = str(args.poison_dir / "poison_corpus.jsonl")
                settings["clean_corpus"] = str(args.holdout_dir / "corpus.jsonl")
            run(
                settings,
                out,
                download_models=args.download_models,
                reuse=args.reuse_rankings,
                edit_cfg=cfg.get("retriever_edit"),
                cache_cfg=cfg.get("gptcache_model"),
                poison_cfg=poison_cfg,
                poison_questions=poison_questions,
                answer_audit=args.answer_audit,
                secondary_verification=args.secondary_verification,
            )


if __name__ == "__main__":
    main()
