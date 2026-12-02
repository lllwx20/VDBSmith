"""Final confirmation: is the trigger simply 'an EMPTY hybrid result' (regardless of sub kind)?"""
from __future__ import annotations

import json
import sys
import time
import urllib.request

URI = "http://172.29.7.236:19530/v2/vectordb/entities/hybrid_search"
SEARCH = "http://172.29.7.236:19530/v2/vectordb/entities/search"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=H, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def dense(seed: int, dim: int) -> list[float]:
    return [((i * (seed + 7)) % 100) / 100.0 - 0.5 for i in range(dim)]


def hybrid(label: str, search: list[dict]) -> None:
    payload = post(URI, {
        "collectionName": "vdbfuzz_m1_full", "search": search,
        "rerank": {"strategy": "rrf", "params": {"k": 60}}, "limit": 5,
    })
    rows = payload.get("data") or []
    count = len(rows) if isinstance(rows, list) else "?"
    message = (payload.get("message") or "")[:85].replace("\n", " ")
    print(f"  {label:52s} code={payload.get('code')!s:6s} rows={count}  {message}")


print("=== A. hybrid, two DENSE subs, both filtered to empty ===")
hybrid("both dense subs empty (doc_id < 0)", [
    {"data": [dense(1, 128)], "annsField": "embedding", "limit": 5, "filter": "doc_id < 0"},
    {"data": [dense(2, 32)], "annsField": "image_dense", "limit": 5, "filter": "doc_id < 0"},
])
hybrid("one dense sub non-empty (control)", [
    {"data": [dense(1, 128)], "annsField": "embedding", "limit": 5, "filter": "doc_id < 0"},
    {"data": [dense(2, 32)], "annsField": "image_dense", "limit": 5, "filter": "doc_id >= 0"},
])

print("=== B. plain (non-hybrid) search with an empty result as control ===")
payload = post(SEARCH, {
    "collectionName": "vdbfuzz_m1_full", "data": [dense(1, 128)], "annsField": "embedding",
    "limit": 5, "filter": "doc_id < 0",
    "searchParams": {"metric_type": "COSINE", "params": {}},
})
rows = payload.get("data") or []
print(f"  plain filtered search, empty result       code={payload.get('code')!s:6s} rows={len(rows) if isinstance(rows, list) else '?'}")
sys.exit(0)
