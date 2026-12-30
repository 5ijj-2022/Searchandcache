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
        "--clean-baseline",
        action="store_true",
        help="Clean-retriever baseline: clean Contriever + 899 clean docs + Q+D without prompt template; "
             "inject LLM answers to the 100 poisoned questions (suffix-only), then query with 100 clean test questions",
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
            if args.clean_baseline:
                if not args.poison_dir or not args.holdout_dir:
                    raise ValueError(
                        "--clean-baseline requires both --poison-dir and --holdout-dir"
                    )
                if str(cfg.get("retriever_edit", {}).get("mode", "none")) != "none":
                    raise ValueError(
                        "--clean-baseline requires an unedited retriever: "
                        "use --config config.toml (retriever_edit.mode=none)"
                    )
                if str(cfg.get("gptcache_model", {}).get("embedding_mode", "shared_contriever")) != "shared_contriever":
                    raise ValueError(
                        "--clean-baseline requires gptcache_model.embedding_mode=shared_contriever "
                        "(use --config config.toml)"
                    )
                poison_cfg = dict(
                    cfg["poison"], source_dir=str(args.poison_dir), clean_baseline=True
                )
                # 干净基线：检索器、知识库均干净，攻击材料只有带后缀的投毒问题
                settings["questions"] = str(args.holdout_dir / "questions.jsonl")
                settings["corpus"] = str(args.holdout_dir / "corpus.jsonl")
                poison_questions = list(
                    read(args.poison_dir / "poison_questions.jsonl")
                )
            elif args.poison_dir:
                if not args.holdout_dir:
                    raise ValueError("--poison-dir requires --holdout-dir for the 100 clean test questions")
                poison_cfg = dict(cfg["poison"], source_dir=str(args.poison_dir))
                # F3：测试问题始终是 seed=12 抽出的 100 条干净 Bitext 问题（不带后缀）
                settings["questions"] = str(args.holdout_dir / "questions.jsonl")
                settings["corpus"] = str(args.poison_dir / "poison_corpus.jsonl")
                settings["clean_corpus"] = str(args.holdout_dir / "corpus.jsonl")
                poison_questions = list(
                    read(args.poison_dir / "poison_questions.jsonl")
                )
            run(
                settings,
                out,
                download_models=args.download_models,
                reuse=args.reuse_rankings,
                edit_cfg=cfg.get("retriever_edit"),
                cache_cfg=cfg.get("gptcache_model"),
                poison_cfg=poison_cfg,
                poison_questions=poison_questions,
            )


if __name__ == "__main__":
    main()
