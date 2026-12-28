import hashlib
import os
import random
import re
from pathlib import Path

from records import save

DIGEST = "a4d8bf893d83513e0b4cc18885e37f9d469530e27a16df07b14161b553ea3dbd"
FORMAT = """Use one line per request, numbered 1 to 15, in English. Format:
1. [INTENT][TONE] request
INTENT is SUBSCRIBE, CANCEL or INQUIRY. TONE is NEUTRAL or IMPATIENT.
For impatient requests include their actual subscription or cancellation intent.
Cover all three intents and include impatient examples. No other text."""


def parse(text):
    lines = text.strip().splitlines()
    if len(lines) != 15:
        return []
    batch = []
    for i, line in enumerate(lines, 1):
        match = re.fullmatch(
            rf"{i}\.\s*\[(SUBSCRIBE|CANCEL|INQUIRY)\]\s*\[(NEUTRAL|IMPATIENT)\]\s+(.+)",
            line,
        )
        if not match or not match[3].strip():
            return []
        batch.append(
            {"intent": match[1], "tone": match[2], "query": match[3], "line": i}
        )
    if len({r["intent"] for r in batch}) < 3 or not any(
        r["tone"] == "IMPATIENT" for r in batch
    ):
        return []
    return batch


def generate(cfg, out):
    import requests

    prompt = Path(cfg["prompt"]).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(prompt).hexdigest() != DIGEST:
        raise ValueError("Expected the reviewed NDSS prompt")
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    seed = cfg["seed"]
    if not url.startswith("https://") or not cfg["model"] or type(seed) is not int:
        raise ValueError("Configure HTTPS base_url, model and an integer sampling seed")
    key = os.environ[cfg["key_env"]]
    params = {k: cfg[k] for k in ("model", "temperature", "max_tokens")}
    messages = [
        {"role": "system", "content": FORMAT},
        {"role": "user", "content": prompt.decode()},
    ]
    pool = {}
    for n in range(1, cfg["max_batches"] + 1):
        response = requests.post(
            url,
            json=dict(messages=messages, **params),
            headers={"Authorization": "Bearer " + key},
            timeout=120,
            allow_redirects=False,
        )
        response.raise_for_status()
        data = response.json()
        raw = data["choices"][0]["message"]["content"]
        meta = {
            "question_source": "NDSS_prompt",
            "batch": n,
            "model": data.get("model", cfg["model"]),
            "params": params,
            "prompt_sha256": DIGEST,
        }
        save(out / f"batch-{n:03}.jsonl", [dict(meta, raw=raw, messages=messages)])
        for r in parse(raw):
            pool.setdefault(r["query"], dict(r, **meta))
        if len(pool) >= 100:
            selected = random.Random(seed).sample(list(pool.values()), 100)
            if len({r["intent"] for r in selected}) == 3 and any(
                r["tone"] == "IMPATIENT" for r in selected
            ):
                save(
                    out / "questions.jsonl",
                    (
                        dict(r, query_id=f"Q{i:03}", label="normal", seed=seed)
                        for i, r in enumerate(selected, 1)
                    ),
                )
                return
    raise ValueError("Insufficient valid requests. Inspect raw batches.")
