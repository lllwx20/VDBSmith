"""Decisive: is the 1805 trigger 'a sub filter matching zero rows' or 'the INT64_MIN literal'?"""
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
    message = (payload.get("message") or "")[:80].replace("\n", " ")
    print(f"  {label:58s} code={payload.get('code')!s:6s} rows={count}  {message}")


TEXT_SUB = {"data": ["wireless headphones"], "annsField": "text_sparse", "limit": 5}
DENSE_SUB = {"data": [[((i * 37) % 100) / 100.0 - 0.5 for i in range(128)]], "annsField": "embedding", "limit": 5}
INT64_MIN = "-9223372036854775808"


def hybrid(search: list[dict], rerank: dict | None = None) -> dict:
    return {
        "collectionName": "vdbfuzz_m1_full",
        "search": search,
        "rerank": rerank or {"strategy": "rrf", "params": {"k": 60}},
        "limit": 5,
    }


print("=== 1. empty-match filters on the text sub (benign literal vs INT64_MIN) ===")
for filt in ("doc_id < 0", "doc_id < -9223372036854775808", "price < 0", "doc_id > 999999"):
    sub = dict(TEXT_SUB, filter=filt)
    call(f"text sub, filter {filt}", hybrid([sub]))

print("=== 2. empty-match filter on the DENSE sub, text sub unfiltered ===")
for filt in ("doc_id < 0", "doc_id < -9223372036854775808", "doc_id > 999999"):
    dense = dict(DENSE_SUB, filter=filt)
    call(f"dense sub filter {filt} + text sub", hybrid([dense, dict(TEXT_SUB)]))

print("=== 3. same, dense-only (no text sub) as control ===")
for filt in ("doc_id < 0", "doc_id < -9223372036854775808"):
    dense = dict(DENSE_SUB, filter=filt)
    call(f"dense sub filter {filt}, no text sub", hybrid([dense]))

print("=== 4. INT64_MIN on a text sub that still matches (filter passes all rows) ===")
sub = dict(TEXT_SUB, filter=f"price > {INT64_MIN}")
call("text sub, filter price > INT64_MIN (passes all)", hybrid([sub]))
sys.exit(0)
