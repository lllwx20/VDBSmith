"""Which search-shaped endpoints and fields does this Milvus deployment expose?

Read-only. Answers "what could the generator aim at": the vector/scalar query endpoints, whether
vectors can be read back (the prerequisite for an exact-search oracle), and which control fields
are honoured rather than silently ignored.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:19530"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
COLL = "vdbfuzz_demo"
VEC = [((i * 37) % 100) / 100.0 - 0.5 for i in range(128)]


def post(endpoint: str, payload: dict) -> tuple[dict, str]:
    request = urllib.request.Request(f"{BASE}{endpoint}", data=json.dumps(payload).encode(), headers=H, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8", "replace")), "200"
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        try:
            return json.loads(body), str(error.code)
        except json.JSONDecodeError:
            return {"_raw": body[:120]}, str(error.code)


def describe(payload: dict) -> str:
    data = payload.get("data")
    if isinstance(data, list):
        return f"{len(data)} rows keys={sorted(data[0]) if data and isinstance(data[0], dict) else '?'}"
    return str(data)[:80]


print("=== A. can the vector field be read back? (exact-oracle prerequisite) ===")
reply, status = post(
    "/v2/vectordb/entities/query",
    {"collectionName": COLL, "filter": "id >= 0", "outputFields": ["embedding"], "limit": 3},
)
row = (reply.get("data") or [{}])[0]
vector = row.get("embedding") if isinstance(row, dict) else None
print(f"  query with outputFields=[embedding] -> code={reply.get('code')} {status} dims={len(vector) if isinstance(vector, list) else vector}")

reply, status = post(
    "/v2/vectordb/entities/search",
    {
        "collectionName": COLL, "data": [VEC], "annsField": "embedding", "limit": 2,
        "outputFields": ["embedding", "id"], "searchParams": {"metric_type": "COSINE", "params": {}},
    },
)
row = (reply.get("data") or [{}])[0]
vector = row.get("embedding") if isinstance(row, dict) else None
print(f"  search with outputFields=[embedding,id] -> code={reply.get('code')} dims={len(vector) if isinstance(vector, list) else vector}")

print("\n=== B. scalar query endpoint: control fields ===")
for label, extra in (
    ("plain", {}),
    ("offset=2", {"offset": 2}),
    ("limit=0", {"limit": 0}),
    ("limit=16384", {"limit": 16384}),
    ("limit=16385", {"limit": 16385}),
    ("filter with in", {"filter": 'category in ["alpha", "beta"]'}),
    ("filter with like", {"filter": 'category like "gr%"'}),
    ("filter is null", {"filter": "category is null"}),
    ("partitionNames=[_default]", {"partitionNames": ["_default"]}),
):
    body = {"collectionName": COLL, "filter": "id >= 0", "outputFields": ["id"], "limit": 5}
    body.update(extra)
    reply, status = post("/v2/vectordb/entities/query", body)
    message = (reply.get("message") or "")[:100].replace("\n", " ")
    print(f"  {label:26s} code={reply.get('code')!s:5s} {describe(reply):34s} {message}")

print("\n=== C. search control fields the generator does not use yet ===")
for label, extra in (
    ("baseline", {}),
    ("partitionNames=[_default]", {"partitionNames": ["_default"]}),
    ("consistencyLevel=Strong", {"consistencyLevel": "Strong"}),
    ("groupByField=category", {"groupByField": "category"}),
    ("group_by_field=category", {"group_by_field": "category"}),
    ("outputFields=[]", {"outputFields": []}),
):
    body = {
        "collectionName": COLL, "data": [VEC], "annsField": "embedding", "limit": 5,
        "outputFields": ["id", "category"], "searchParams": {"metric_type": "COSINE", "params": {}},
    }
    body.update(extra)
    reply, status = post("/v2/vectordb/entities/search", body)
    print(f"  {label:26s} code={reply.get('code')!s:5s} {describe(reply)}")

print("\n=== D. endpoints that exist at all (probe, do not trust 404 wording) ===")
for endpoint in (
    "/v2/vectordb/entities/query",
    "/v2/vectordb/entities/search",
    "/v2/vectordb/entities/advanced_search",
    "/v2/vectordb/entities/search/iterator",
    "/v2/vectordb/entities/query/iterator",
    "/v2/vectordb/entities/hybrid_search",
    "/v2/vectordb/indexes/describe",
):
    body = {"collectionName": COLL}
    if "search" in endpoint or "query" in endpoint and "iterator" in endpoint:
        body = {"collectionName": COLL, "data": [VEC], "annsField": "embedding", "limit": 1}
    reply, status = post(endpoint, body)
    message = (reply.get("message") or "")[:90].replace("\n", " ")
    print(f"  {endpoint:44s} http={status} code={reply.get('code')!s:6s} {message}")

print("\n=== E. collection topology (what structural paths a run can reach) ===")
reply, _ = post("/v2/vectordb/collections/describe", {"collectionName": COLL})
data = reply.get("data") or {}
print(f"  shards={data.get('shardsNum')} partitions={data.get('partitionsNum')} consistency={data.get('consistencyLevel')}")
print(f"  fields={[(f.get('name'), f.get('type')) for f in data.get('fields', [])]}")
reply, _ = post("/v2/vectordb/indexes/describe", {"collectionName": COLL, "indexName": "embedding_idx"})
print(f"  index={json.dumps(reply.get('data'))[:220]}")
sys.exit(0)
