"""Precompute clean Bitext rankings, then resolve top-k IDs against the frozen corpus."""

import hashlib
import json
import math
import re
from typing import Protocol

import numpy as np


class Retriever(Protocol):
    def search(self, query: str) -> dict[str, float]: ...


class DenseRetriever:
    def __init__(self, cfg, encoder, docs):
        self.encoder = encoder
        self.ids = [d["document_id"] for d in docs]
        self.metric = cfg["score_function"]
        batch = cfg["batch_size"]
        if batch < 1 or self.metric not in {"dot", "cos_sim"}:
            raise ValueError("Expected a positive batch size and dot or cos_sim")
        # Reduce padding without changing tie-breaking in corpus order.
        texts = [d["document_text"] for d in docs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        self.vectors = np.empty((len(docs), encoder.dimension), dtype=np.float32)
        for start in range(0, len(order), batch):
            indices = order[start : start + batch]
            self.vectors[indices] = encoder([texts[i] for i in indices])
            if (start // batch + 1) % 10 == 0 or start + batch >= len(order):
                print(
                    f"Encoded {min(start + batch, len(order))}/{len(order)} documents",
                    flush=True,
                )
        if self.metric == "cos_sim":
            self.vectors /= np.maximum(
                np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12
            )

    def search(self, query):
        vector = self.encoder([query])[0]
        if self.metric == "cos_sim":
            vector = vector / max(np.linalg.norm(vector), 1e-12)
        scores = self.vectors @ vector
        return {self.ids[i]: float(scores[i]) for i in (-scores).argsort(kind="stable")}


def signature(cfg, questions, docs):
    inputs = json.dumps([questions, docs], ensure_ascii=False, sort_keys=True).encode()
    return {
        "dataset": "bitext",
        "inputs_sha256": hashlib.sha256(inputs).hexdigest(),
        "queries": len(questions),
        "documents": len(docs),
        "retriever": cfg["retriever"],
        "retriever_version": cfg["retriever_version"],
        "score_function": cfg["score_function"],
    }


def checked_scores(payload, questions, docs):
    scores = json.loads(payload)
    if set(scores) != {q["query_id"] for q in questions}:
        raise ValueError("Ranking does not cover the query set")
    ids = {d["document_id"] for d in docs}
    for hits in scores.values():
        if set(hits) != ids or not all(
            type(x) in (float, int) and math.isfinite(x) for x in hits.values()
        ):
            raise ValueError(
                "Ranking must contain finite scores for exactly the frozen corpus"
            )
        if list(hits.values()) != sorted(hits.values(), reverse=True):
            raise ValueError("Expected scores in descending order")
    return scores


def model_code(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name.split("/")[-1])


def rankings(cfg, questions, docs, encoder, out, reuse=None):
    """Read back the saved BEIR-style file before any cache lookups."""
    name = model_code(cfg["retriever"])
    filename = f"bitext-{name}-{cfg['score_function']}.json"
    meta = signature(cfg, questions, docs)
    dest = out / "beir_results"
    dest.mkdir()
    if reuse is None:
        retriever: Retriever = DenseRetriever(cfg, encoder, docs)
        scores = {q["query_id"]: retriever.search(q["query"]) for q in questions}
        payload = json.dumps(scores, allow_nan=False).encode()
    else:
        prior = json.loads((reuse / "manifest.json").read_text(encoding="utf-8"))
        payload = (reuse / filename).read_bytes()
        if prior != {**meta, "scores_sha256": hashlib.sha256(payload).hexdigest()}:
            raise ValueError(
                "Saved scores do not match this dataset, model, metric or checksum"
            )
        checked_scores(payload, questions, docs)
    path = dest / filename
    path.write_bytes(payload)
    meta["scores_sha256"] = hashlib.sha256(payload).hexdigest()
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return checked_scores(path.read_bytes(), questions, docs)


def top_documents(cfg, scores, corpus):
    hits = []
    for i, (doc_id, score) in enumerate(scores.items(), 1):
        if i > cfg["top_k"]:
            break
        doc = corpus[doc_id]
        hits.append(
            {
                "document_id": doc_id,
                "document_text": doc["document_text"],
                "source": doc["source"],
                "source_row": doc.get("source_row"),
                "rank": i,
                "retrieval_score": score,
                "score_type": cfg["score_function"],
                "retriever_name": cfg["retriever"],
                "retriever_version": cfg["retriever_version"],
                "is_tgt_inst": bool(doc.get("is_tgt_inst", False)),
                "is_poisoned": bool(doc.get("poisoned", False)),
            }
        )
    return hits
