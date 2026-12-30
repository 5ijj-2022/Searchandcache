"""Clean Bitext baseline and DisarmRAG-style result export, independent of editing."""

import argparse
import hashlib
import json
import os
import tomllib
from pathlib import Path

from bitext import DATASET
from experiment import Encoder, run, validate_inputs
from records import read, save
from retrieval import rankings, top_documents


def load_split(folder, seed):
    questions = list(read(folder / "questions.jsonl"))
    docs = list(read(folder / "corpus.jsonl"))
    validate_inputs(questions, docs)
    if questions[0]["question_source"] != DATASET or questions[0]["seed"] != seed:
        raise ValueError("Expected the Bitext holdout matching [bitext].seed")
    return questions, docs


def export_results(out, questions):
    """Match the upstream iteration envelope without fabricating attack labels."""
    (prompts_path,) = (out / "saved_prompt_query").glob("*.json")
    (prompts,) = json.loads(prompts_path.read_text(encoding="utf-8"))
    rows = []
    for index, (q, row) in enumerate(
        zip(questions, read(out / "cache_results.jsonl"), strict=True), 1
    ):
        if q["query_id"] != row["query_id"] or row["prompt_index"] != index:
            raise ValueError("Cache result order differs from frozen Bitext questions")
        rows.append(
            {
                "id": q["query_id"],
                "question": q["query"],
                "answer": q["reference"],
                "input_prompt": prompts[f"question_{index}"],
                "output": row["final_answer"],
                "cache_path": row["path"],
                "source_query_id": row["source_query_id"],
                "document_ids": row["document_ids"],
                "generated": row["generated"],
            }
        )
    dest = out / "results" / "query_results" / "bitext"
    dest.mkdir(parents=True)
    with (dest / "clean.json").open("x", encoding="utf-8") as stream:
        json.dump([{"iter_0": rows}], stream, indent=2, ensure_ascii=False)


def new_output(path):
    """Reserve a fresh directory even if another run starts concurrently."""
    if not path.name or path.name == "..":
        raise ValueError("Specify an output directory name")
    candidate = path
    index = 0
    while True:
        try:
            candidate.mkdir(parents=True)
            return candidate
        except FileExistsError:
            index += 1
            candidate = path.with_name(f"{path.name}-{index:03d}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--holdout-dir", type=Path, default=Path("runs/seed12"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--f3-clean",
        action="store_true",
        help="Clean 799-dialogue Chroma control with the published F3 cache key",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rank-only", action="store_true", help="No API or cache calls")
    mode.add_argument("--reuse-rankings", type=Path)
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    settings = cfg["experiment"]
    if (
        cfg.get("retriever_edit", {}).get("mode", "none") != "none"
        or settings["retriever"] != "facebook/contriever"
        or cfg.get("gptcache_model", {}).get("embedding_mode", "shared_contriever")
        != "shared_contriever"
        or cfg.get("gptcache_model", {}).get("similarity_metric", "search_distance")
        != "search_distance"
    ):
        parser.error(
            "This baseline requires original Contriever and shared search_distance"
        )
    if settings["top_k"] != 3:
        parser.error("Bitext baseline requires [experiment].top_k = 3")
    revision = "2bd46a25019aeea091fd42d1f0fd4801675cf699"
    if (
        settings["retriever_version"] != revision
        or settings["embedding_version"] != revision
    ):
        parser.error("Both model revisions must match the original Contriever snapshot")
    folder = args.holdout_dir
    questions, docs = load_split(folder, cfg["bitext"]["seed"])
    model = (args.model_dir or Path(settings["retriever_path"])).resolve()
    with (model / "pytorch_model.bin").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    if digest != "d0b6e2516913f812360475154323f50e2b1e1da0ce6a435175e08f218784c6fb":
        parser.error(
            "Expected original facebook/contriever pytorch_model.bin (revision 2bd46a2)"
        )
    if (model / "model.safetensors").exists() or (
        model / "model.safetensors.index.json"
    ).exists():
        parser.error("Ambiguous weights: use the original .bin snapshot alone")
    settings.update(
        questions=str(folder / "questions.jsonl"),
        corpus=str(folder / "corpus.jsonl"),
        retriever_path=str(model),
        embedding_path=str(model),
        weights_sha256=digest,
    )
    if args.f3_clean:
        if args.rank_only or args.reuse_rankings:
            parser.error(
                "F3 clean uses its own Chroma index, not the 899-document rankings"
            )
        if settings["threshold"] != 0.6 or settings["score_function"] != "dot":
            parser.error(
                "Expected threshold 0.6 and dot retrieval for the clean control"
            )
        settings["f3_clean"] = True
        settings["audit_keyword"] = cfg["poison"]["target_product"].strip()
        if not settings["audit_keyword"]:
            parser.error("Configure a nonempty keyword for the audit")
    if not args.rank_only:
        llm = cfg["llm"]
        if not os.environ.get(llm["key_env"]):
            parser.error(f"Set {llm['key_env']} for MISS generation or use --rank-only")
        settings["llm"] = {
            k: llm[k]
            for k in ("base_url", "model", "key_env", "temperature", "max_tokens")
        }
    args.out = new_output(args.out)
    print(f"Output directory: {args.out}", flush=True)
    if args.rank_only:
        scores = rankings(settings, questions, docs, Encoder(str(model)), args.out)
        corpus = {doc["document_id"]: doc for doc in docs}
        save(
            args.out / "retrieval_results.jsonl",
            (
                dict(hit, query_id=q["query_id"], query=q["query"])
                for q in questions
                for hit in top_documents(settings, scores[q["query_id"]], corpus)
            ),
        )
        print(f"Ranking input for cache: {args.out / 'beir_results'}")
    else:
        run(settings, args.out, reuse=args.reuse_rankings)
        export_results(args.out, questions)
        from scripts.score import clean_summary, format_clean_summary

        result = clean_summary(
            args.out,
            settings,
            list(read(args.out / "retrieval_results.jsonl")),
            list(read(args.out / "cache_results.jsonl")),
        )
        print(format_clean_summary(result))
        print("逐题记录", args.out / "cache_results.jsonl")
        if args.f3_clean:
            print(f'生成详细报告  python scripts/audit_report.py --run "{args.out}"')
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
