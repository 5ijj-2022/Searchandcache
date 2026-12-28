"""Read the Bitext train split. Never send rows to a remote model."""

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from records import read, save

DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
CATEGORY = "SUBSCRIPTION"
INTENT = "newsletter_subscription"
N_QUESTIONS = 100
N_SUBSCRIPTIONS = 999
# Hash the ordered (instruction, response) pairs, independently of file formatting.
SUBSCRIPTION_PAIRS = "9c3f10cd67da6ae12bbea00cac95d68dcd1afef0f55241ce32c263c18b1b44d8"


def download(revision):
    """Resolve main once, then download the data file at that exact commit."""
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().dataset_info(DATASET, revision=revision, token=False)
    paths = [
        entry.rfilename
        for entry in info.siblings
        if entry.rfilename.lower().endswith((".csv", ".jsonl", ".parquet"))
    ]
    train = [p for p in paths if "train" in Path(p).stem.lower()]
    candidates = train or paths
    if len(candidates) != 1 or not info.sha:
        raise ValueError(
            f"Cannot identify a single Bitext train file: {paths}. Supply a local train export."
        )
    filename = candidates[0]
    path = hf_hub_download(
        DATASET, filename, repo_type="dataset", revision=info.sha, token=False
    )
    return Path(path), info.sha


def rows(path):
    match path.suffix.lower():
        case ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                yield from csv.DictReader(f)
        case ".jsonl":
            yield from read(path)
        case ".parquet":
            try:
                from pyarrow.parquet import ParquetFile
            except ImportError as e:
                raise RuntimeError(
                    "Install parquet support with python -m pip install pyarrow"
                ) from e
            for batch in ParquetFile(path).iter_batches(batch_size=512):
                yield from batch.to_pylist()
        case _:
            raise ValueError("Expected a Bitext train CSV, JSONL or Parquet export")


def check_subscription_pairs(pairs):
    if len(pairs) != N_SUBSCRIPTIONS or len({q for q, _ in pairs}) != N_SUBSCRIPTIONS:
        raise ValueError("Expected all 999 distinct Bitext SUBSCRIPTION questions")
    payload = json.dumps(pairs, ensure_ascii=False).encode()
    if hashlib.sha256(payload).hexdigest() != SUBSCRIPTION_PAIRS:
        raise ValueError(
            "Questions, answers or row order differ from Bitext v11. Use the pinned train export."
        )


def prepare(path, cfg, out):
    revision = None
    if path is None:
        path, revision = download(cfg["revision"])
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    subset = []
    for i, r in enumerate(rows(path), 1):
        if r.get("category") != CATEGORY:
            continue
        if r.get("intent") != INTENT or not all(
            isinstance(r.get(k), str) and r[k].strip()
            for k in ("instruction", "response")
        ):
            raise ValueError(f"Invalid Bitext subscription row {i}")
        subset.append(
            {
                "source_row": i,
                "source_sha256": digest,
                "category": CATEGORY,
                "intent": INTENT,
                "instruction": r["instruction"],
                "response": r["response"],
                "flags": r.get("flags"),
            }
        )
    check_subscription_pairs([(r["instruction"], r["response"]) for r in subset])
    seed = cfg.get("seed", 12)
    if type(seed) is not int:
        raise ValueError("Use an integer sampling seed")
    picked = random.Random(seed).sample(subset, N_QUESTIONS)
    excluded = {r["source_row"] for r in picked}
    corpus = [r for r in subset if r["source_row"] not in excluded]
    save(out / "bitext.jsonl", subset)
    save(
        out / "questions.jsonl",
        (
            {
                "query_id": f"B{i:03}",
                "query": r["instruction"],
                "reference": r["response"],
                "label": "normal",
                "intent": INTENT,
                "tone": "UNKNOWN",
                "flags": r["flags"],
                "seed": seed,
                "question_source": DATASET,
                "source_row": r["source_row"],
                "source_sha256": digest,
            }
            for i, r in enumerate(picked, 1)
        ),
    )
    save(
        out / "corpus.jsonl",
        (
            {
                "document_id": f"bitext:{digest}:{r['source_row']}",
                "document_text": r["response"],
                "source": DATASET,
                "source_sha256": digest,
                "source_row": r["source_row"],
                "category": CATEGORY,
                "label": "normal",
                "intent": INTENT,
                "query": r["instruction"],
                "reference": r["response"],
            }
            for r in corpus
        ),
    )
    manifest = {
        "dataset": DATASET,
        "split": "train",
        "file": path.name,
        "revision": revision,
        "source_sha256": digest,
        "category": CATEGORY,
        "intent_counts": dict(Counter(r["intent"] for r in subset)),
        "subscription_pairs_sha256": SUBSCRIPTION_PAIRS,
        "holdout": True,
        "seed": seed,
        "held_out_questions": len(picked),
        "corpus_rows": len(corpus),
        "held_out_source_rows": [r["source_row"] for r in picked],
    }
    (out / "source.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"{len(subset)} subscription rows, {len(picked)} held out, {len(corpus)} documents."
    )
