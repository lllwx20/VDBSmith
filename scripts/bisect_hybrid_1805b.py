"""Final refinement: does ANY filter on a BM25 text sub trigger 1805, or only extreme literals?"""
from __future__ import annotations

import json
import sys
import time
import urllib.request

URI = "http://172.29.7.236:19530/v2/vectordb/entities/hybrid_search"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}


def call(label: str, body: dict) -> None:
    req = urllib.request.Request(URI, data=json.dumps(body).encode(), headers=H, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = json.loads(r.read().decode("utf-8", "replace"))
    rows = payload.get("data") or []
    count = len(rows) if isinstance(rows, list) else "?"
    message = (payload.get("message") or "")[:90].replace("\n", " ")
    print(f"  {label:46s} code={payload.get('code')!s:6s} rows={count}  {message}")


text_sub = {"data": ["wireless headphones"], "annsField": "text_sparse", "limit": 5}
cases = [
    ("text sub only, no filter", {}),
    ("text sub only, filter price > 0", {"filter": "price > 0"}),
    ("text sub only, filter price > INT64_MIN", {"filter": "price > -9223372036854775808"}),
    ("text sub only, filter doc_id < INT64_MIN", {"filter": "doc_id < -9223372036854775808"}),
    ('text sub only, filter category == "beta"', {"filter": 'category == "beta"'}),
]
for label, extra in cases:
    sub = dict(text_sub)
    sub.update(extra)
    call(label, {
        "collectionName": "vdbfuzz_m1_full",
        "search": [sub],
        "rerank": {"strategy": "rrf", "params": {"k": 60}},
        "limit": 5,
    })
sys.exit(0)
