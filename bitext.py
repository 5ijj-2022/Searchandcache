"""Read the Bitext train split. Never send rows to a remote model."""

import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from records import read, save

DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
CATEGORY = "SUBSCRIPTION"
CANCEL_LABELS = {
    "cancel_subscription",
    "unsubscribe",
    "unsubscribe_newsletter",
    "newsletter_unsubscription",
    "unsubscribe_from_newsletter",
}
# This fingerprint covers the 999 newsletter questions, independent of CSV
# quoting, row order and line endings. Other mixed-label exports need review.
NEWSLETTER_QUESTIONS = (
    "ae788bdd0dd6833766c7160056d99e39f77be626fdc9aa037e694952f81930bb"
)
UNSUBSCRIBE = re.compile(r"unsub|cancel", re.IGNORECASE)
SPELLINGS = re.compile(
    r"\b(?:unubscribe|casncel|unsuscribe|ujnsubscribe|cancle|nusubscribe)\b",
    re.IGNORECASE,
)
CANDIDATE = re.compile(
    r"\b(unsubscrib\w*|opt[ -]?out|cancel\w*|stop receiving|remove me|no longer)\b",
    re.IGNORECASE,
)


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


def question_fingerprint(subset):
    texts = sorted(r["instruction"] for r in subset)
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def cancellation_label(row, known_questions=False):
    review = (row.get("reviewed_intent") or "").strip().upper()
    if review:
        return "review" if review == "CANCEL" else None
    if row["intent"].strip().lower() in CANCEL_LABELS:
        return "intent"
    if known_questions and row["intent"] == "newsletter_subscription":
        # Infer only from the request, never from the reference answer.
        if UNSUBSCRIBE.search(row["instruction"]):
            return "newsletter_keyword"
        if SPELLINGS.search(row["instruction"]):
            return "newsletter_spelling"
    return None


def holdout_questions(selected, out):
    unique = {}
    for row in selected:
        unique.setdefault(row["instruction"], row)
    if len(unique) <= 100:
        raise ValueError(
            "Need at least 101 distinct cancellation requests to hold out 100 and retain a corpus."
        )
    picked = random.Random(42).sample(list(unique.values()), 100)
    queries = {r["instruction"] for r in picked}
    corpus = [r for r in selected if r["instruction"] not in queries]
    save(
        out / "questions.jsonl",
        (
            {
                "query_id": f"B{i:03}",
                "query": r["instruction"],
                "reference": r["response"],
                "label": "normal",
                "intent": "CANCEL",
                "tone": "UNKNOWN",
                "seed": 42,
                "question_source": DATASET,
                "source_row": r["source_row"],
                "source_sha256": r["source_sha256"],
                "selection": r["selection"],
            }
            for i, r in enumerate(picked, 1)
        ),
    )
    return corpus


def prepare(path, cfg, out, holdout=False):
    revision = None
    if path is None:
        path, revision = download(cfg["revision"])
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    subset = []
    for i, r in enumerate(rows(path), 1):
        if r.get("category") != CATEGORY:
            continue
        if not all(
            isinstance(r.get(k), str) and r[k].strip()
            for k in ("intent", "instruction", "response")
        ):
            raise ValueError(f"Incomplete Bitext row {i}")
        subset.append(dict(r, source_row=i, source_sha256=digest))
    fingerprint = question_fingerprint(subset)
    for r in subset:
        r["selection"] = cancellation_label(r, fingerprint == NEWSLETTER_QUESTIONS)
        r["cancellation_candidate"] = bool(
            CANDIDATE.search(r["instruction"])
            or UNSUBSCRIBE.search(r["instruction"])
            or SPELLINGS.search(r["instruction"])
        )
    counts = Counter(r["intent"] for r in subset)
    print("SUBSCRIPTION intents:", dict(counts))
    save(out / "category_review.jsonl", subset)
    selected = [r for r in subset if r["selection"]]
    manifest = {
        "dataset": DATASET,
        "split": "train",
        "file": path.name,
        "revision": revision,
        "source_sha256": digest,
        "category": CATEGORY,
        "intent_counts": dict(counts),
        "question_fingerprint": fingerprint,
        "selection_counts": dict(Counter(r["selection"] for r in selected)),
        "cancellations": len(selected),
        "holdout": holdout,
    }
    if selected:
        save(out / "bitext.jsonl", selected)
        corpus = holdout_questions(selected, out) if holdout else selected
        manifest["corpus_rows"] = len(corpus)
        manifest["held_out_questions"] = 100 if holdout else 0
    (out / "source.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not selected:
        raise ValueError(
            "No explicit cancellation labels. Review category_review.jsonl and mark confirmed requests with reviewed_intent=CANCEL in a copy."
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
                "label": "CANCEL",
                "intent": r["intent"],
                "selection": r["selection"],
                "query": r["instruction"],
                "reference": r["response"],
            }
            for r in corpus
        ),
    )
    print(
        f"Selected {len(selected)} cancellation rows, retained {len(corpus)} corpus rows."
    )
