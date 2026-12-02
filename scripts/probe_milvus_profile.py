"""Which read-only endpoint can profile a collection: row count and per-column samples?"

Read-only. Keeps the profiler honest about what Milvus actually answers.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:19530"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
COLL = "vdbfuzz_demo"


def post(endpoint: str, payload: dict) -> tuple[dict, float]:
    request = urllib.request.Request(f"{BASE}{endpoint}", data=json.dumps(payload).encode(), headers=H, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            payload_out = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        payload_out = json.loads(error.read().decode("utf-8", "replace"))
    return payload_out, round((time.perf_counter() - start) * 1000, 1)


print("=== row count ===")
for endpoint in ("/v2/vectordb/collections/get_stats", "/v2/vectordb/collections/describe"):
    payload, ms = post(endpoint, {"collectionName": COLL})
    print(f"  {endpoint:46s} code={payload.get('code')} {ms}ms data={str(payload.get('data'))[:120]}")

print("\n=== scalar query endpoint (no vector) ===")
for label, filter_expr in (('filter="id >= 0"', "id >= 0"), ('filter=""', ""), ("filter=None", None)):
    body = {"collectionName": COLL, "filter": filter_expr, "outputFields": ["year", "category", "active"], "limit": 5}
    if filter_expr is None:
        body.pop("filter")
    payload, ms = post("/v2/vectordb/entities/query", body)
    data = payload.get("data")
    print(f"  {label:22s} code={payload.get('code')} {ms}ms rows={len(data) if isinstance(data, list) else data} "
          f"{(payload.get('message') or '')[:90]}")
    if isinstance(data, list) and data:
        print(f"      sample={data[:2]}")

print("\n=== full sample + timing ===")
payload, ms = post(
    "/v2/vectordb/entities/query",
    {"collectionName": COLL, "filter": "id >= 0", "outputFields": ["year", "category", "active"], "limit": 16384},
)
data = payload.get("data")
print(f"  query with limit=16384: code={payload.get('code')} {ms}ms rows={len(data) if isinstance(data, list) else data}")
if isinstance(data, list) and data:
    years = sorted({row["year"] for row in data})
    categories = sorted({row["category"] for row in data})
    booleans = sorted({row["active"] for row in data})
    print(f"      year     : n={len(years)} min={years[0]} max={years[-1]}")
    print(f"      category : n={len(categories)} values={categories}")
    print(f"      active   : {booleans}")

print("\n=== search endpoint for comparison (limit=16384, needs a vector) ===")
vec = [((i * 37) % 100) / 100.0 - 0.5 for i in range(128)]
payload, ms = post(
    "/v2/vectordb/entities/search",
    {"collectionName": COLL, "data": [vec], "annsField": "embedding", "limit": 16384,
     "outputFields": ["year", "category", "active"], "searchParams": {"metric_type": "COSINE", "params": {}}},
)
data = payload.get("data")
print(f"  search: code={payload.get('code')} {ms}ms rows={len(data) if isinstance(data, list) else data}")
sys.exit(0)
