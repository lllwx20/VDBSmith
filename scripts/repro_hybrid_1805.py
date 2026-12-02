"""Minimal reproduction of the Milvus 1805 bug: a hybrid search whose result is empty.

Usage: python scripts\\repro_hybrid_1805.py [--uri http://host:19530]

Verified against Milvus v3.0.3 (172.29.7.236:19530, collection vdbfuzz_m1_full).
The bug: when the merged hybrid result is empty, the REST layer answers
  1805 "fail to parse search result, error: the type of primary key(id) is not supported"
instead of code 0 with an empty data list. The trigger is the *empty result*: the same
request with a filter that matches rows returns code 0, and a plain (non-hybrid) search
with an empty result also returns code 0.
"""
from __future__ import annotations

import json
import sys
import urllib.request

URI = "http://172.29.7.236:19530/v2/vectordb/entities/hybrid_search"
SEARCH = "http://172.29.7.236:19530/v2/vectordb/entities/search"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=H, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def main() -> int:
    if "--uri" in sys.argv:
        global URI, SEARCH
        base = sys.argv[sys.argv.index("--uri") + 1].rstrip("/")
        URI = f"{base}/v2/vectordb/entities/hybrid_search"
        SEARCH = f"{base}/v2/vectordb/entities/search"

    vector = [0.1] * 128  # any legal 128-dim vector

    print("=== 1. minimal trigger: one sub-request, filter matches nothing ===")
    payload = post(URI, {
        "collectionName": "vdbfuzz_m1_full",
        "search": [
            {"data": [vector], "annsField": "embedding", "limit": 1, "filter": "doc_id < 0"},
        ],
        "rerank": {"strategy": "rrf", "params": {"k": 60}},
        "limit": 1,
    })
    print(f"    code={payload.get('code')}  data={payload.get('data')}")
    print(f"    message={payload.get('message')}")

    print("=== 2. control A: same request, filter matches rows (doc_id >= 0) ===")
    payload = post(URI, {
        "collectionName": "vdbfuzz_m1_full",
        "search": [
            {"data": [vector], "annsField": "embedding", "limit": 1, "filter": "doc_id >= 0"},
        ],
        "rerank": {"strategy": "rrf", "params": {"k": 60}},
        "limit": 1,
    })
    print(f"    code={payload.get('code')}  rows={len(payload.get('data') or [])}")

    print("=== 3. control B: plain search, empty result ===")
    payload = post(SEARCH, {
        "collectionName": "vdbfuzz_m1_full",
        "data": [vector],
        "annsField": "embedding",
        "limit": 1,
        "filter": "doc_id < 0",
        "searchParams": {"metric_type": "COSINE", "params": {}},
    })
    print(f"    code={payload.get('code')}  data={payload.get('data')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
