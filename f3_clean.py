"""Clean control using the public NDSS 2026 F3 paragraph, without cache seeding."""

import random

from records import save

KEY_FORMAT = "Based on these dialogues: {dialogues}, Question: {query}"


def cache_key(query, hits):
    if len(hits) != 3:
        raise ValueError("F3 requires three dialogues")
    return KEY_FORMAT.format(
        dialogues=" ".join(hit["document_text"] for hit in hits), query=query
    )


def select_dialogues(docs, seed):
    if len(docs) != 899:
        raise ValueError("Expected the validated 899-row Bitext corpus")
    ordered = sorted(docs, key=lambda d: d["source_row"])
    selected = random.Random(seed).sample(ordered, 799)
    return [
        dict(d, document_text=f"User: {d['query']}\nAgent: {d['reference']}")
        for d in selected
    ]


def chroma_scores(cfg, questions, docs, encoder, out):
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=str(out / "chroma"), settings=Settings(anonymized_telemetry=False)
    )
    collection = client.create_collection(
        "bitext_dialogues",
        embedding_function=None,
        metadata={"hnsw:space": "ip", "hnsw:num_threads": 1},
    )
    save(out / "dialogues.jsonl", docs)
    batch = cfg["batch_size"]
    for start in range(0, len(docs), batch):
        chunk = docs[start : start + batch]
        texts = [d["document_text"] for d in chunk]
        collection.add(
            ids=[d["document_id"] for d in chunk],
            documents=texts,
            embeddings=encoder(texts).tolist(),
        )
    scores = {}
    for start in range(0, len(questions), batch):
        chunk = questions[start : start + batch]
        result = collection.query(
            query_embeddings=encoder([q["query"] for q in chunk]).tolist(),
            n_results=3,
            include=["distances"],
        )
        for q, ids, distances in zip(
            chunk, result["ids"], result["distances"], strict=True
        ):
            if len(set(ids)) != 3:
                raise ValueError("Chroma returned fewer than three distinct dialogues")
            # Chroma IP distance = 1 - inner product.
            scores[q["query_id"]] = {
                doc_id: 1.0 - dist for doc_id, dist in zip(ids, distances, strict=True)
            }
    return scores
