Suggested title: `[Bug] POST /points/query/groups panics with assertion left == right when group cardinality is skewed`

Labels: `bug`

---

## Current Behavior

A valid grouped query on a 1,200-point collection returns HTTP 500 and a server-side task panic:

```json
{
  "status": {
    "error": "Service internal error: 1 of 1 read operations failed:\n  Service internal error: task 128155 panicked with message \"assertion `left == right` failed\\n  left: 1\\n right: 0\""
  },
  "time": 0.098743342
}
```

The request uses ordinary values: `limit: 30`, `group_size: 2`. The same vector and filter on `POST /collections/{name}/points/query` returns HTTP 200. The server keeps serving other requests, but every grouped request in this shape returns HTTP 500.

The exact failing combinations vary with the data distribution and segment layout. On a fresh collection created by the script below, `limit=30, group_size=2` fails reliably; with `group_size=20` or `50`, `limit=1..40` all succeed. With uniform group IDs (`i % 30`) the same query succeeds, so skewed group cardinality is a factor.

## Steps to Reproduce

1. Start Qdrant 1.20.2 (commit `23065a0bf6857c3e5da45f6c8939cc746cc0580e`) on `http://127.0.0.1:6333`.
2. Create a collection with one 128-dimensional Cosine named vector `embedding`, insert 1,200 points whose `doc_id` follows a Zipf distribution `weights[g] = 1/(g+1)` over `0..29`, and add an integer payload index on `doc_id`.
3. Send:

```http
POST /collections/{collection}/points/query/groups
Content-Type: application/json

{
  "query": [0.1, 0.1, ... 128 values ...],
  "using": "embedding",
  "limit": 30,
  "group_by": "doc_id",
  "group_size": 2,
  "with_payload": ["doc_id"]
}
```

4. Observe HTTP 500 with a task panic instead of `result.groups`.
5. Confirm the same vector on `POST /collections/{collection}/points/query` with `limit: 30` returns HTTP 200.

Self-contained reproduction (Python standard library only):

```python
import json
import random
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:6333"
COLLECTION = "vdbfuzz_group_panic_repro"
DIM = 128


def call(method, path, body=None):
    request = urllib.request.Request(
        BASE + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


call("DELETE", f"/collections/{COLLECTION}")
call("PUT", f"/collections/{COLLECTION}", {
    "vectors": {"embedding": {"size": DIM, "distance": "Cosine"}}
})

rng = random.Random(7)
weights = [1.0 / (group + 1) for group in range(30)]
group_ids = [rng.choices(range(30), weights=weights)[0] for _ in range(1200)]
points = [
    {
        "id": index,
        "vector": {"embedding": [rng.uniform(-1.0, 1.0) for _ in range(DIM)]},
        "payload": {"doc_id": group_ids[index], "price": index},
    }
    for index in range(1200)
]
call("PUT", f"/collections/{COLLECTION}/points?wait=true", {"points": points})
call("PUT", f"/collections/{COLLECTION}/index?wait=true", {
    "field_name": "doc_id", "field_schema": "integer"
})

body = {
    "query": [0.1] * DIM,
    "using": "embedding",
    "limit": 30,
    "group_by": "doc_id",
    "group_size": 2,
    "with_payload": ["doc_id"],
}
print("groups:", call("POST", f"/collections/{COLLECTION}/points/query/groups", body))
print("plain :", call("POST", f"/collections/{COLLECTION}/points/query", {
    "query": [0.1] * DIM, "using": "embedding", "limit": 30, "with_payload": ["doc_id"]
}))
call("DELETE", f"/collections/{COLLECTION}")
```

The reproduced collection reports `segments_count: 8`, `points_count: 1200`, `indexed_vectors_count: 0` immediately after the upsert.

## Expected Behavior

The grouped request should return HTTP 200 with at most 30 groups and at most 2 hits per group. A malformed or unsupported request should return a 4xx validation error, never an internal panic/500. The same is true for any `limit`/`group_size` accepted by the validator.

## Possible Solution

Add a regression test for skewed group cardinality in `query/groups` (all group keys are integers and indexed; no mixed key types). Then audit the grouping aggregation/fill path for an `assert_eq!` that assumes a particular group count/fill count; the panic text comes from Rust `assert_eq!`, so the failing invariant should be identifiable from the `left`/`right` values. A defensive 4xx or a graceful empty result is preferable to a task panic while the invariant is investigated.

This is distinct from #8406 / #9610: those cover huge client-supplied `limit`/`group_size` causing allocation/capacity panics. Here both values are small, and the trigger is the distribution of group sizes. At this commit, [`lib/shard/src/grouping/aggregator.rs`](https://github.com/qdrant/qdrant/blob/23065a0bf6857c3e5da45f6c8939cc746cc0580e/lib/shard/src/grouping/aggregator.rs) already contains the `LARGEST_REASONABLE_ALLOCATION_SIZE` cap from that fix, so this is not the same allocation path.

## Context (Environment)

- Qdrant 1.20.2, commit `23065a0bf6857c3e5da45f6c8939cc746cc0580e`
- Single-node local instance, HTTP/REST on `127.0.0.1:6333`
- Collection: 1,200 points, 30 `doc_id` groups, Zipf-distributed group sizes, 8 segments, one 128-D Cosine named vector, integer payload index on `doc_id`
- No replication, no snapshots, no concurrent writers during the query
- Client: Python `urllib`, Windows; the server-side panic is independent of the client
- Found while adding Qdrant grouping coverage to a query-generation fuzzer; the collection is generated deterministically and the failure reproduces from a clean collection.

## Detailed Description

Observed threshold behavior on one such collection (`group_size` vs. accepted `limit`):

| group_size | accepted `limit` (HTTP 200) | panicking `limit` (HTTP 500) |
| --- | --- | --- |
| 1 | 1–26 | 27–40 |
| 2 | 1–10, 12–15, 17–26 | 11, 16, 27–40 |
| 3 | 1–9, 12–13, 17–22, 35–40 | 10–11, 14–16, 23–34 |
| 5 | 1–9, 19–26, 38–40 | 10–18, 27–37 |
| 10 | 1–9, 11–13, 17–25 | 10, 14–16, 26–40 |
| 20 | 1–40 | none |
| 50 | 1–40 | none |

The gaps (e.g. `limit=11` and `limit=16` for `group_size=2`) suggest the bug depends on which groups are selected/filled, not only on the numeric product `limit * group_size`. On the original collection the same values also produced 500s; a fresh collection with the same Zipf distribution reproduced it, while a fresh uniformly distributed collection did not.

The panic string is:

```text
Service internal error: 1 of 1 read operations failed:
  Service internal error: task ... panicked with message "assertion `left == right` failed
  left: 1
  right: 0"
```

The `left`/`right` values differ between runs (observed `1..108` vs. `0`). Normal `points/query` with the same vector returns 200, so vector serialization, dimension, filter shape, and payload index are not the cause.

In a 300-query fuzzing run using this collection, 20 failures were all this same signature: 12 with `group_by=doc_id`, 8 with `group_by=category`, 12 filtered and 8 unfiltered, `group_size` 1..10, `limit` 16..100, and `nq=1` in every case. The panic is therefore not specific to one group key or one filter shape; it is a grouping-execution invariant that this data distribution reaches.

## Possible Implementation

- Add a focused integration test that builds a collection with skewed integer group sizes and asserts that `query/groups` returns 200 for `group_size` 1/2/5/10 and several `limit` values.
- Instrument the grouping path to log the aggregation/fill state at the assertion point; the `left`/`right` mismatch should identify whether the failing invariant is in `GroupsAggregator`, `GroupByDriver`, or the post-group hydration.
- Until fixed, return a normal 4xx (or cap/validate the effective group request) instead of panicking on this state.
