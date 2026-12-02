# [Bug]: Filtered range search returns rows below `radius` after flush + reload on AUTOINDEX

> **Upstream triage (local tracking note, 2026-11-02).**
> A maintainer reproduced this on the latest Harbor 3.0 image
> `harbor.milvus.io/milvusdb/milvus:3.0-20261101-9f875997` (standalone), using the
> original script **and an independent collection**. After `flush → release → load`,
> all 8 queries returned distances below `radius=0` with violation counts
> `[10, 5, 9, 9, 15, 2, 7, 22]`, all HTTP 200 / `code: 0`.
>
> Their controls match ours: no violation before flush, with `reload` but no `flush`,
> with `flush` but no `reload`, after adding `range_filter=3e38`, without the scalar
> filter, or with a FLAT index. Segment metadata shows AUTOINDEX loaded a sealed
> **HNSW_SQ** index (SQ4U, refine enabled with FP16). The maintainer localized the
> issue to the **filtered, radius-only search path on the loaded sealed HNSW_SQ
> index**, and explicitly did not conclude that flush corrupts data. They also said
> the missing final radius check after refinement is still an unverified hypothesis.
>
> The issue was assigned to another maintainer for root-cause work. No reporter
> reply was sent; this local file is kept for follow-up and verification once a fix
> or nightly build is available.

### Is there an existing issue for this?

- [x] I have searched the existing issues

### Environment

```markdown
- Milvus version: v3.0.3 (standalone)
- Deployment mode: standalone
- MQ type: rocksmq (default)
- SDK: REST v2 (`/v2/vectordb/entities/search`), no SDK
- OS: Ubuntu 22.04
- Others: fresh collection created by the script below; 1200 rows; no pre-existing data
```

### Current Behavior

A range search that supplies only `radius` (no `range_filter`) with a scalar filter
returns rows whose reported distance is **below** `radius`, with `code: 0`. It happens
after the collection is flushed and the sealed index is reloaded.

With the self-contained script below:

- before `flush`/`reload`: 0 rows below `radius=0`;
- after `flush` + `release` + `load`: **2–22 rows below `radius=0`** across 8 query
  vectors, e.g.:

```text
code=0, rows=45, bad=10, first=(487, -0.00029127172)
code=0, rows=50, bad=5,  first=(517, -0.0042601326)
code=0, rows=58, bad=15, first=(1167, -0.0098371)
```

The same request with the no-op upper bound `range_filter=3e38` returns **0 rows below
`radius`**, and an unfiltered range search also returns 0. A FLAT index built from the
same data does not reproduce; only the AUTOINDEX/sealed-index path does.

### Expected Behavior

For COSINE/IP, `radius` is a hard lower bound: every returned `distance` must satisfy
`distance >= radius` (and `distance <= range_filter` when supplied). The server must
either:

1. apply the final exact-distance check for the one-sided `radius` path, or
2. reject the request rather than silently returning out-of-range rows.

The request is valid and returns `code: 0`, so clients cannot detect the violation.

### Steps To Reproduce

Run against a fresh Milvus 3.0.3 instance. The script creates and drops nothing after
the test; you can drop `range_radius_repro` manually.

```python
import json
import random
import time
import urllib.request

BASE = "http://127.0.0.1:19530"
HEADERS = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
COLLECTION = "range_radius_repro"


def post(path, body):
    request = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(), headers=HEADERS, method="POST"
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode())


def search(vector, extra_params=None):
    params = {"radius": 0.0}
    if extra_params:
        params.update(extra_params)
    payload = post("/v2/vectordb/entities/search", {
        "collectionName": COLLECTION,
        "data": [vector],
        "annsField": "embedding",
        "limit": 1200,
        "filter": "doc_id in [7, 27]",
        "outputFields": ["id"],
        "searchParams": {"metric_type": "COSINE", "params": params},
    })
    rows = payload.get("data") or []
    below = [(row["id"], row["distance"]) for row in rows
             if isinstance(row.get("distance"), (int, float)) and row["distance"] < 0]
    return len(rows), below


# fresh collection
try:
    post("/v2/vectordb/collections/drop", {"collectionName": COLLECTION})
except Exception:
    pass
post("/v2/vectordb/collections/create", {
    "collectionName": COLLECTION,
    "schema": {
        "autoId": False,
        "enabledDynamicField": False,
        "fields": [
            {"fieldName": "id", "dataType": "Int64", "isPrimary": True},
            {"fieldName": "embedding", "dataType": "FloatVector",
             "elementTypeParams": {"dim": 128}},
            {"fieldName": "doc_id", "dataType": "Int64"},
            {"fieldName": "price", "dataType": "Int64"},
            {"fieldName": "category", "dataType": "VarChar",
             "elementTypeParams": {"max_length": 128}},
        ],
    },
    "indexParams": [{
        "fieldName": "embedding",
        "indexName": "embedding_idx",
        "metricType": "COSINE",
        "indexType": "AUTOINDEX",
    }],
})

rng = random.Random(42)
rows = [
    {
        "id": i,
        "embedding": [rng.gauss(0, 1) for _ in range(128)],
        "doc_id": i % 30,
        "price": i % 100,
        "category": f"c{i % 13}",
    }
    for i in range(1200)
]
for start in range(0, len(rows), 300):
    post("/v2/vectordb/entities/insert", {
        "collectionName": COLLECTION,
        "data": rows[start:start + 300],
    })

post("/v2/vectordb/collections/load", {"collectionName": COLLECTION})
time.sleep(3)
vectors = [[rng.gauss(0, 1) for _ in range(128)] for _ in range(8)]

print("before:", [search(vector) for vector in vectors[:3]])

# seal the growing segment and reload the sealed index
post("/v2/vectordb/collections/flush", {"collectionName": COLLECTION})
time.sleep(3)
post("/v2/vectordb/collections/release", {"collectionName": COLLECTION})
time.sleep(2)
post("/v2/vectordb/collections/load", {"collectionName": COLLECTION})
time.sleep(4)

for index, vector in enumerate(vectors):
    rows_count, below = search(vector)
    print(f"after[{index}]: rows={rows_count} below={len(below)} first={below[:3]}")

for index, vector in enumerate(vectors[:3]):
    rows_count, below = search(vector, {"range_filter": 3e38})
    print(f"two-sided[{index}]: rows={rows_count} below={len(below)}")
```

Observed on v3.0.3:

```text
before: [(36, []), (47, []), (45, [])]
after:  rows=45 below=10 first=[(487, -0.00029127172), ...]
        rows=50 below=5  first=[(517, -0.0042601326), ...]
        rows=54 below=9  first=[(607, -0.0043154433), ...]
        ...
```

The key check is `below`: it is empty before the flush/reload and non-empty after.

### Milvus Log

No server error is produced: the search returns HTTP 200 with `code: 0`, so there is no
exception or stack trace. The request succeeds and the Gin access log is a normal 200.

### Anything else?

#### Control matrix

| step/control | rows below `radius=0` |
| --- | ---: |
| create + insert + load | 0 |
| release + load (no flush) | 0 |
| flush only (still loaded) | 0 |
| **flush + release + load** | **2–22** |
| after the same, `range_filter=3e38` | 0 |
| after the same, no filter | 0 |
| FLAT index instead of AUTOINDEX (same data) | 0 |

#### Source-level analysis

The one-sided range path does not re-check the refined exact distance against `radius`:

- `internal/core/src/index/vector/RangeSearchParams.cpp`
  `CheckAndUpdateKnowhereRangeSearchParam()` always writes `RADIUS` and
  `RANGE_SEARCH_K = topk`, but writes `RANGE_FILTER` only when the caller supplied it.
- `internal/core/src/common/RangeSearchHelper.cpp`
  `ReGenRangeSearchResult(data_set, topk, nq, metric_type)` only sorts and truncates;
  its signature has no `radius`/`range_filter`, so it cannot discard an out-of-range
  distance. `CheckRangeSearchParam` only validates that `range_filter` and `radius` are
  ordered correctly.
- `internal/core/src/index/vector/VectorIndexReader.cpp` calls `RangeSearch` and then
  `ReGenRangeSearchResult`; `internal/core/src/query/SearchBruteForce.cpp` has the same
  pattern.
- knowhere `brute_force.cc` applies
  `FilterRangeSearchResultForOneNq(..., radius, range_filter)` only when an explicit
  `range_filter` is present:

  ```cpp
  if (cfg.range_filter.value() != defaultRangeFilter) {
      FilterRangeSearchResultForOneNq(result_dist_array[index], result_id_array[index],
                                      faiss_metric_type == faiss::METRIC_INNER_PRODUCT,
                                      radius, range_filter);
  }
  ```

  With only `radius`, this branch is skipped and the index result is trusted.

This explains the state transition: before flush the rows are still in the growing
segment and the exact path filters them; after `flush + release/load` the sealed index
returns candidates whose refined exact distance is below `radius`, and the one-sided
path never re-checks it. Supplying `range_filter=3e38` takes the two-sided path and
removes the rows.

#### Impact

A filtered range search can silently return rows outside the requested band. Clients
that use `radius` as a hard filter (for example, cut-off by similarity) get false
positives and may act on them; the response says `code: 0`, so there is no error to
detect. The workaround is to always send `range_filter` with `radius` (for IP/COSINE use
a large no-op upper bound such as `3e38`; for L2 use `-3e38`).

#### Related issues

- #48915 — range search with only `range_filter` (no `radius`) does not filter COSINE
  results (closed): the mirror one-sided case.
- #44941 — range search + SCANN returns distances inconsistent with true IP (closed):
  same "filtered range outside the band" symptom on another index.
- #46113 — range results sometimes missing for COSINE (closed): opposite symptom.
- #54421 — COSINE normalization can drop range matches (open): opposite symptom.
- #50327 / knowhere #1534 — range performance under high filter ratios, not this
  correctness issue.

No existing issue covers the **flush + release/load** trigger on a fresh collection.
