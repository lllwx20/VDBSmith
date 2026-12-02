"""Is a multi-vector response one block per query, and do the oracle relations hold per block?

Read-only (search only). The oracle reported prefix/offset/batch violations for nq > 1 queries;
this decides whether the backend is wrong or the checker's "one flat list" assumption is.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

SEARCH = "http://127.0.0.1:19530/v2/vectordb/entities/search"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
COLL = "vdbfuzz_demo"


def vec(seed: int) -> list[float]:
    return [((i * (seed + 7)) % 100) / 100.0 - 0.5 for i in range(128)]


def search(vectors: list[list[float]], limit: int, offset: int | None = None, params: dict | None = None) -> list[dict]:
    body = {
        "collectionName": COLL,
        "data": vectors,
        "annsField": "embedding",
        "limit": limit,
        "outputFields": ["id"],
        "searchParams": {"metric_type": "COSINE", "params": params or {}},
    }
    if offset is not None:
        body["offset"] = offset
    request = urllib.request.Request(SEARCH, data=json.dumps(body).encode(), headers=H, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        payload = json.loads(error.read().decode("utf-8", "replace"))
    if payload.get("code") != 0:
        raise SystemExit(f"rejected: {payload.get('message')}")
    return payload.get("data") or []


def ids(rows: list[dict]) -> list:
    return [row.get("id") for row in rows]


def scores(rows: list[dict]) -> list[float]:
    return [row.get("distance") for row in rows]


print("=== A. batch response == concatenation of single-vector responses? ===")
vectors = [vec(1), vec(2), vec(3)]
batch = search(vectors, limit=4)
singles = [search([one], limit=4) for one in vectors]
concatenated = [row for group in singles for row in group]
same_as_concat = ids(batch) == ids(concatenated)
print(f"  nq=3 limit=4 -> {len(batch)} rows; per-query sizes {[len(group) for group in singles]}")
print(f"  batch == concat(single-vector responses): {same_as_concat}")
print(f"  batch ids: {ids(batch)}")
for index, group in enumerate(singles):
    print(f"    query {index}: {ids(group)}")

print("\n=== B. range search: do the per-query sizes still match? ===")
params = {"radius": 0.0, "range_filter": 0.1}
batch = search(vectors, limit=200, params=params)
singles = [search([one], limit=200, params=params) for one in vectors]
flat = [row for group in singles for row in group]
print(f"  nq=3 limit=200 range=[0.0, 0.1] -> {len(batch)} rows; per-query sizes {[len(group) for group in singles]}")
print(f"  batch == concat: {ids(batch) == ids(flat)}")
print(f"  divisible by nq: {len(batch) % 3 == 0}  (per-query sizes differ: {len(set(len(g) for g in singles)) > 1})")

print("\n=== B2. range search with a limit above the match count: unequal groups? ===")
# The range decides how many rows each query vector matches, so a limit larger than that count
# makes the per-query sizes differ -- which is exactly what the run's batch findings showed.
narrow = {"radius": 0.25, "range_filter": 0.35}
batch = search(vectors, limit=1000, params=narrow)
singles = [search([one], limit=1000, params=narrow) for one in vectors]
flat = [row for group in singles for row in group]
print(f"  nq=3 limit=1000 range=[0.25, 0.35] -> {len(batch)} rows; per-query sizes {[len(group) for group in singles]}")
print(f"  batch == concat: {ids(batch) == ids(flat)}")
print(f"  groups equal in size: {len(set(len(group) for group in singles)) == 1}")
print(f"  flat length divisible by nq: {len(batch) % 3 == 0}")

print("\n=== C. prefix relation per query group (no range) ===")
larger = search(vectors, limit=8)
smaller = search(vectors, limit=7)
size_large, size_small = len(larger) // 3, len(smaller) // 3
print(f"  group sizes: limit=8 -> {size_large}, limit=7 -> {size_small}")
for index in range(3):
    large_group = larger[index * size_large : (index + 1) * size_large]
    small_group = smaller[index * size_small : (index + 1) * size_small]
    ok = ids(small_group) == ids(large_group)[: len(small_group)]
    print(f"    group {index}: group-wise prefix holds: {ok} ({ids(small_group)} vs {ids(large_group)})")

print("\n=== D. offset window per query group (no range) ===")
paged = search(vectors, limit=5, offset=3)
unpaged = search(vectors, limit=8)
size_paged, size_unpaged = len(paged) // 3, len(unpaged) // 3
print(f"  group sizes: paged={size_paged} unpaged={size_unpaged}")
for index in range(3):
    page = paged[index * size_paged : (index + 1) * size_paged]
    full = unpaged[index * size_unpaged : (index + 1) * size_unpaged]
    expected = ids(full)[3 : 3 + len(page)]
    print(f"    group {index}: window holds: {ids(page) == expected} ({ids(page)} vs {expected})")

print("\n=== E. is each group internally ordered? ===")
for label, rows, count in (("plain limit=8", larger, 3), ("range limit=200", search(vectors, limit=200, params=params), 3)):
    size = len(rows) // count
    for index in range(count):
        group = rows[index * size : (index + 1) * size]
        values = scores(group)
        ordered = all(a >= b for a, b in zip(values, values[1:])) if values else True
        print(f"  {label} group {index}: ordered={ordered} scores[:4]={[round(v, 4) for v in values[:4]]}")
sys.exit(0)
