"""Verify that ``run_analyzer`` tokens predict TEXT_MATCH / FTS sets exactly.

Read-only. This is the closure the FTS/TEXT_MATCH oracles depend on: tokenise every document with
the field's analyzer (``run_analyzer(fieldName=...)``), build ``token -> ids``, then check for a
sample of tokens that

* ``TEXT_MATCH(field, token)`` returns exactly the indexed ids, and
* a BM25 full-text search for the token returns exactly the same ids.

Run after ``scripts/prepare_fts_collection.py``::

    python scripts/probe_milvus_text_profile.py > output/m2_text_profile_probe.txt 2>&1
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections import Counter, defaultdict

BASE = os.environ.get("MILVUS_URI", "http://172.29.7.236:19530").rstrip("/")
TOKEN = os.environ.get("MILVUS_TOKEN", "root:Milvus")
COLL = os.environ.get("MILVUS_FTS_COLLECTION", "vdbfuzz_p2_fts")
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}
ALL_ROWS = 16384
BATCH = 100
FIELDS = {"text": "text_sparse", "text_en": "text_en_sparse"}
SAMPLE_WORDS = ["the", "fox", "foxes", "run", "running", "wireless", "product", "number",
                "camera", "the", "wire", "wired"]


def post(path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(), headers=HEADERS, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        return json.loads(error.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return {"code": -1, "message": f"TRANSPORT {error}"}


def rows_of(reply: dict) -> list[dict]:
    data = reply.get("data")
    return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []


def ids_of(reply: dict) -> set[int]:
    return {row["id"] for row in rows_of(reply) if isinstance(row.get("id"), int)}


def quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def load_documents() -> list[dict]:
    reply = post("/v2/vectordb/entities/query", {
        "collectionName": COLL,
        "filter": "id >= 0",
        "outputFields": ["id", *FIELDS],
        "limit": ALL_ROWS,
    })
    rows = rows_of(reply)
    print(f"  documents: {len(rows)} code={reply.get('code')}")
    return rows


def analyze_batch(field: str, texts: list[str]) -> list[list[str]]:
    reply = post("/v2/vectordb/common/run_analyzer", {
        "collectionName": COLL, "fieldName": field, "text": texts,
    })
    results = reply.get("data", {}).get("results") or []
    if reply.get("code") != 0:
        raise RuntimeError(f"run_analyzer failed: {reply.get('code')} {reply.get('message')}")
    if len(results) != len(texts):
        raise RuntimeError(f"run_analyzer returned {len(results)} results for {len(texts)} texts")
    return [
        [str(token.get("token")) for token in item.get("tokens") or []]
        for item in results
    ]


def build_index(field: str, documents: list[dict]) -> dict[str, set[int]]:
    index: dict[str, set[int]] = defaultdict(set)
    for start in range(0, len(documents), BATCH):
        chunk = documents[start:start + BATCH]
        texts = [str(row.get(field)) for row in chunk]
        token_lists = analyze_batch(field, texts)
        for row, tokens in zip(chunk, token_lists):
            for token in tokens:
                index[token].add(int(row["id"]))
    return dict(index)


def match_set(field: str, token: str) -> set[int]:
    reply = post("/v2/vectordb/entities/query", {
        "collectionName": COLL,
        "filter": f"TEXT_MATCH({field}, {quote(token)})",
        "outputFields": ["id"],
        "limit": ALL_ROWS,
    })
    return ids_of(reply)


def fts_set(sparse: str, token: str) -> set[int]:
    reply = post("/v2/vectordb/entities/search", {
        "collectionName": COLL, "data": [token], "annsField": sparse,
        "limit": ALL_ROWS, "outputFields": ["id"],
        "searchParams": {"metric_type": "BM25", "params": {}},
    })
    return ids_of(reply)


def sample_tokens(index: dict[str, set[int]]) -> list[str]:
    ordered = sorted(index, key=lambda token: (-len(index[token]), token))
    picks: list[str] = []
    for position in (0, 1, 2, len(ordered) // 4, len(ordered) // 2, 3 * len(ordered) // 4,
                     len(ordered) - 3, len(ordered) - 2, len(ordered) - 1):
        if 0 <= position < len(ordered):
            picks.append(ordered[position])
    picks.extend(word for word in SAMPLE_WORDS if word in index)
    seen: set[str] = set()
    unique = []
    for token in picks:
        if token not in seen:
            seen.add(token)
            unique.append(token)
    return unique[:24]


def main() -> int:
    print(f"target {BASE} collection={COLL}")
    documents = load_documents()
    overall_ok = True
    for field, sparse in FIELDS.items():
        print()
        print(f"{field} ({sparse})")
        print("-" * 100)
        index = build_index(field, documents)
        print(f"  tokens={len(index)} documents={len(documents)} "
              f"total postings={sum(len(ids) for ids in index.values())}")
        distribution = Counter(len(ids) for ids in index.values())
        print(f"  df histogram (top 8): {distribution.most_common(8)}")
        for token in sample_tokens(index):
            expected = index.get(token, set())
            matched = match_set(field, token)
            searched = fts_set(sparse, token)
            ok_match = matched == expected
            ok_fts = searched == expected
            overall_ok = overall_ok and ok_match and ok_fts
            print(f"  token={token!r:14s} df={len(expected):5d} "
                  f"TEXT_MATCH={len(matched):5d} equal={ok_match} "
                  f"FTS={len(searched):5d} equal={ok_fts}")
        for stopword in ("the", "of", "and", "to"):
            if stopword in index:
                continue
            matched = match_set(field, stopword)
            print(f"  stopword={stopword!r:10s} absent_from_index=True "
                  f"TEXT_MATCH={len(matched)} equal={not matched}")
            overall_ok = overall_ok and not matched
    print()
    print(f"RESULT: {'all sampled tokens agree' if overall_ok else 'MISMATCH'}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
