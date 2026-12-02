"""Focused follow-up: is `offset` accepted, and is `limit` still honoured next to it?"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

SEARCH = "http://127.0.0.1:19530/v2/vectordb/entities/search"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
COLL = "vdbfuzz_demo"
VEC = [((i * 37) % 100) / 100.0 - 0.5 for i in range(128)]


def send(body: dict, timeout: float = 40.0) -> tuple[dict, float]:
    request = urllib.request.Request(SEARCH, data=json.dumps(body).encode(), headers=H, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        payload = json.loads(error.read().decode("utf-8", "replace"))
    return payload, round((time.perf_counter() - start) * 1000, 1)


def body(**overrides) -> dict:
    base = {
        "collectionName": COLL,
        "data": [VEC],
        "annsField": "embedding",
        "limit": 5,
        "outputFields": ["id"],
        "searchParams": {"metric_type": "COSINE", "params": {}},
    }
    base.update(overrides)
    return base


def ids(payload: dict) -> list:
    return [row.get("id") for row in (payload.get("data") or [])]


print("=== does `limit` work on its own? ===")
for limit in (2, 5, 50):
    payload, ms = send(body(limit=limit))
    print(f"  limit={limit:<4} -> code={payload.get('code')} rows={len(ids(payload))} {ms}ms")

print("\n=== does top-level `offset` change the window? ===")
first, _ = send(body(limit=10))
print(f"  limit=10 offset=absent -> {ids(first)}")
for offset in (0, 3, 5, 9):
    payload, ms = send(body(limit=5, offset=offset))
    print(f"  limit=5  offset={offset:<3} -> code={payload.get('code')} rows={len(ids(payload))} "
          f"ids={ids(payload)} {ms}ms")
print("  expectation if offset works: offset=5 must return the last 5 of the limit=10 list")

print("\n=== limit next to offset: is limit read at all? ===")
for limit in (1, 2, 3, 20, 1000):
    payload, ms = send(body(limit=limit, offset=1))
    print(f"  limit={limit:<5} offset=1 -> code={payload.get('code')} rows={len(ids(payload))} {ms}ms")

print("\n=== offset+limit past 16384 ===")
for offset, limit in ((16000, 1000), (16384, 1), (20000, 5)):
    payload, ms = send(body(limit=limit, offset=offset))
    message = (payload.get("message") or "")[:110].replace("\n", " ")
    print(f"  offset={offset} limit={limit} -> code={payload.get('code')} rows={len(ids(payload))} {ms}ms {message}")

print("\n=== offset inside searchParams.params instead ===")
for label, params in (("params.offset=5", {"offset": 5}), ("params.offset=5+limit=5", {"offset": 5})):
    payload, ms = send(body(limit=5, searchParams={"metric_type": "COSINE", "params": params}))
    print(f"  {label:24s} -> code={payload.get('code')} rows={len(ids(payload))} ids={ids(payload)} {ms}ms")

print("\n=== groupByField: does it group? ===")
plain, _ = send(body(limit=5, outputFields=["category"]))
grouped, _ = send(body(limit=5, groupByField="category", outputFields=["category"]))
print(f"  no grouping    categories={[row.get('category') for row in (plain.get('data') or [])]}")
print(f"  groupByField   categories={[row.get('category') for row in (grouped.get('data') or [])]}")
print(f"  distinct in grouped result: {len({row.get('category') for row in (grouped.get('data') or [])})}")

print("\n=== how expensive is an internal (code 2000) plan failure? ===")
for label, expr in (("TEXTMATCH on varchar", 'TEXTMATCH(category, "book")'),):
    for attempt in range(2):
        payload, ms = send(body(filter=expr, limit=5))
        print(f"  {label} attempt{attempt} -> code={payload.get('code')} {ms}ms "
              f"{(payload.get('message') or '')[:90]}")
sys.exit(0)
