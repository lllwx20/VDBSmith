"""Bisect the two archived 1805 hybrid failures: replay exactly, then vary one axis at a time.

Read-only (search requests only). Each case prints code/latency/rows so the trigger is
evidence, not a guess.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URI = "http://172.29.7.236:19530/v2/vectordb/entities/hybrid_search"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
FAILURES = Path("output/fuzz-m1/20261020T072046Z-random/failures.json")


def call(label: str, body: dict) -> dict:
    req = urllib.request.Request(URI, data=json.dumps(body).encode(), headers=H, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            payload = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        payload = json.loads(e.read().decode("utf-8", "replace"))
    ms = round((time.perf_counter() - t0) * 1000, 1)
    rows = payload.get("data") or []
    print(f"  {label:58s} code={payload.get('code')!s:6s} {ms}ms rows={len(rows) if isinstance(rows, list) else '?'}")
    msg = (payload.get("message") or "")[:110].replace("\n", " ")
    if msg:
        print(f"      {msg}")
    return payload


def main() -> int:
    records = json.loads(FAILURES.read_text(encoding="utf-8"))
    body1 = records[0]["request"]["body"]
    body2 = records[1]["request"]["body"]

    print("=== R0. exact replays ===")
    call("failure1 exact (embedding+filt, text+filt, k=1000)", body1)
    call("failure2 exact (image+filt, text, k=1000)", body2)

    print("\n=== R1. k varied (everything else exact) ===")
    for k in (60, 100, 1000):
        body = json.loads(json.dumps(body1))
        body["rerank"]["params"]["k"] = k
        call(f"failure1 with k={k}", body)
    for k in (60, 1000):
        body = json.loads(json.dumps(body2))
        body["rerank"]["params"]["k"] = k
        call(f"failure2 with k={k}", body)

    print("\n=== R2. filters removed ===")
    body = json.loads(json.dumps(body1))
    for sub in body["search"]:
        sub.pop("filter", None)
    call("failure1 without sub filters (k=1000)", body)

    print("\n=== R3. dense subs only (same shape, no BM25) ===")
    body = json.loads(json.dumps(body1))
    body["search"] = [sub for sub in body["search"] if sub["annsField"] != "text_sparse"]
    body["search"].append({"data": [[0.1] * 32], "annsField": "image_dense", "limit": 24,
                           "filter": 'price > -9223372036854775808'})
    call("failure1 with text sub replaced by dense", body)

    print("\n=== R4. text sub alone (no dense sub) ===")
    body = json.loads(json.dumps(body1))
    body["search"] = [sub for sub in body["search"] if sub["annsField"] == "text_sparse"]
    call("failure1 text sub only (k=1000)", body)
    body["rerank"]["params"]["k"] = 60
    call("failure1 text sub only (k=60)", body)

    print("\n=== R5. smaller sub limits ===")
    body = json.loads(json.dumps(body1))
    for sub in body["search"]:
        sub["limit"] = 1
    call("failure1 with sub limits 1 (k=1000)", body)

    print("\n=== R6. weighted instead of rrf ===")
    body = json.loads(json.dumps(body1))
    body["rerank"] = {"strategy": "weighted", "params": {"weights": [0.5, 0.5]}}
    call("failure1 with weighted (text sub kept)", body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
