"""Measure the search endpoint's ``searchAggregation`` surface (Milvus v3.0.3).

Read-only. Everything the faceted-search family asserts comes from here rather than from the
Milvus source alone: the response shape, what ``size``/``searchSize``/``topHits`` mean, whether the
top-level ``limit`` still matters, which metric ``op`` values exist, how ``order``/``topHits``/
``subAggregation`` behave, what an empty result looks like, which combinations are refused, and --
the one bound that is not obvious -- what exactly the "result entries is too large" budget counts.

Run against the M1 collection (``vdbfuzz_m1_full``: 1200 rows, ``doc_id`` int with 30 groups,
``price`` int, ``category`` string, ``embedding`` COSINE 128-d)::

    python scripts/probe_milvus_search_agg.py > output/m2_search_agg_probe.txt 2>&1

Only ``POST /v2/vectordb/entities/search`` and ``/entities/query`` reads are issued.
"""
from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request

BASE = os.environ.get("MILVUS_URI", "http://172.29.7.236:19530").rstrip("/")
TOKEN = os.environ.get("MILVUS_TOKEN", "root:Milvus")
COLL = os.environ.get("MILVUS_COLLECTION", "vdbfuzz_m1_full")
SEARCH = f"{BASE}/v2/vectordb/entities/search"
QUERY = f"{BASE}/v2/vectordb/entities/query"
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}

_rng = random.Random(7)
VECTOR = [round(_rng.uniform(-1.0, 1.0), 6) for _ in range(128)]
VECTOR2 = [round(_rng.uniform(-1.0, 1.0), 6) for _ in range(128)]


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=HEADERS, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        return json.loads(error.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return {"code": -1, "message": f"TRANSPORT {error}"}


def blocks_of(reply: dict) -> list[dict]:
    data = reply.get("data")
    return [block for block in data if isinstance(block, dict)] if isinstance(data, list) else []


def counts_of(reply: dict) -> list[int]:
    """Bucket counts of the first block, for the semantics sections."""
    blocks = blocks_of(reply)
    return [bucket.get("count") for bucket in (blocks[0].get("buckets") or [])] if blocks else []


def agg(label: str, agg_body: dict, **overrides) -> dict:
    payload = {
        "collectionName": COLL,
        "data": [VECTOR],
        "annsField": "embedding",
        "limit": 10,
        "outputFields": ["category", "price", "doc_id"],
        "searchParams": {"metric_type": "COSINE", "params": {}},
        "searchAggregation": agg_body,
    }
    payload.update(overrides)
    reply = post(SEARCH, payload)
    blocks = blocks_of(reply)
    sizes = [len(block.get("buckets") or []) for block in blocks]
    print(f"  {label:58s} code={reply.get('code')!s:5s} blocks={len(blocks)} buckets={sizes} "
          f"aggTopks={reply.get('aggTopks')} {str(reply.get('message') or '')[:58]}")
    return reply


def query(label: str, **body) -> dict:
    payload = {"collectionName": COLL, **body}
    reply = post(QUERY, payload)
    rows = reply.get("data") if isinstance(reply.get("data"), list) else []
    print(f"  {label:58s} code={reply.get('code')!s:5s} rows={len(rows):4d} "
          f"{str(reply.get('message') or '')[:50]}")
    if rows:
        print(f"      first={json.dumps(rows[0], ensure_ascii=False)[:170]}")
    return reply


print(f"target={BASE} collection={COLL}")

print("\n== A. baseline: what the plain search and the query endpoint say")
agg("plain search, limit 10", {"fields": ["category"], "size": 3})
query("count(*) over the whole collection", filter="id >= 0", outputFields=["count(*)"], limit=1)
query("group by category, count(*), limit 0", filter="id >= 0",
      groupByFields=["category"], outputFields=["category", "count(*)"], limit=0)
query("group by doc_id, count(*), limit 0", filter="id >= 0",
      groupByFields=["doc_id"], outputFields=["doc_id", "count(*)"], limit=0)

print("\n== B. shape and defaults")
for size in (3, 30, 100):
    agg(f"fields=[category], size={size}", {"fields": ["category"], "size": size})
agg("fields=[category], size=3, searchSize=1000",
    {"fields": ["category"], "size": 3, "searchSize": 1000})
for limit in (0, 1, 10, 16384):
    agg(f"size=3 with limit={limit}", {"fields": ["category"], "size": 3}, limit=limit)
agg("size=3 with no limit at all", {"fields": ["category"], "size": 3}, limit=None)
reply = agg("raw dump of one response", {"fields": ["category"], "size": 2,
                                         "metrics": {"a": {"op": "avg", "fieldName": "price"}}})
if blocks_of(reply):
    print(f"      raw={json.dumps(blocks_of(reply)[0], ensure_ascii=False)[:700]}")

print("\n== C. what count/metrics/topHits actually count (window semantics)")
agg("no topHits: one entity per bucket", {"fields": ["doc_id"], "size": 30})
for top in (1, 2, 10, 50, 200, 300):
    reply = agg(f"doc_id size=30 topHits={top}",
                {"fields": ["doc_id"], "size": 30, "topHits": {"size": top}})
    print(f"      sum(count)={sum(c for c in counts_of(reply) if isinstance(c, int))} "
          f"counts={counts_of(reply)[:6]}")
agg("filter matches one group, topHits=50", {"fields": ["category"], "size": 3,
                                             "topHits": {"size": 50}}, filter='category == "gamma"')
agg("metrics over a saturated bucket",
    {"fields": ["doc_id"], "size": 3, "topHits": {"size": 300},
     "metrics": {"n": {"op": "count", "fieldName": "price"},
                 "a": {"op": "avg", "fieldName": "price"},
                 "s": {"op": "sum", "fieldName": "price"},
                 "lo": {"op": "min", "fieldName": "price"},
                 "hi": {"op": "max", "fieldName": "price"}}})

print("\n== D. metrics: the operator domain")
for op in ("avg", "sum", "min", "max", "count", "median", "stddev", "AVG", ""):
    agg(f"op={op!r} over price", {"fields": ["category"], "size": 2,
                                  "metrics": {"m": {"op": op, "fieldName": "price"}}})
agg("sum over a varchar", {"fields": ["category"], "size": 2,
                           "metrics": {"m": {"op": "sum", "fieldName": "category"}}})
agg("max over a varchar", {"fields": ["category"], "size": 2,
                           "metrics": {"m": {"op": "max", "fieldName": "category"}}})

print("\n== E. order keys")
for order in ([{"key": "_key", "direction": "asc"}], [{"key": "_key", "direction": "desc"}],
              [{"key": "count", "direction": "desc"}], [{"key": "category", "direction": "asc"}],
              [{"key": "a", "direction": "desc"}]):
    reply = agg(f"order={json.dumps(order)}",
                {"fields": ["category"], "size": 5, "order": order,
                 "metrics": {"a": {"op": "avg", "fieldName": "price"}}})
    keys = [bucket["key"][0]["value"] for bucket in (blocks_of(reply)[0].get("buckets") or [])] \
        if blocks_of(reply) else []
    print(f"      keys={keys}")

print("\n== F. topHits and subAggregation")
agg("topHits size=2, no sort", {"fields": ["category"], "size": 2, "topHits": {"size": 2}})
agg("topHits sort price desc", {"fields": ["category"], "size": 2,
                                "topHits": {"size": 2, "sort": [{"fieldName": "price", "direction": "desc"}]}})
agg("topHits sort two keys", {"fields": ["category"], "size": 1,
                              "topHits": {"size": 4, "sort": [{"fieldName": "doc_id", "direction": "asc"},
                                                              {"fieldName": "price", "direction": "desc"}]}})
agg("topHits size=0", {"fields": ["category"], "size": 2, "topHits": {"size": 0}})
agg("category -> doc_id", {"fields": ["category"], "size": 2,
                           "subAggregation": {"fields": ["doc_id"], "size": 3,
                                              "topHits": {"size": 3}}})

print("\n== G. projection, filter and nq")
agg("projection [id, price]", {"fields": ["doc_id"], "size": 1, "topHits": {"size": 2}},
    outputFields=["id", "price"])
agg("projection []", {"fields": ["doc_id"], "size": 1, "topHits": {"size": 2}}, outputFields=[])
agg("filter price > 500", {"fields": ["category"], "size": 20, "topHits": {"size": 300}},
    filter="price > 500")
query("query count(*) for that filter", filter="price > 500", outputFields=["count(*)"], limit=1)
agg("two query vectors", {"fields": ["category"], "size": 3}, data=[VECTOR, VECTOR2])
agg("two identical query vectors", {"fields": ["category"], "size": 3}, data=[VECTOR, VECTOR])

print("\n== H. empty result")
reply = agg("filter matches nothing", {"fields": ["category"], "size": 3},
            filter="price < -1000")
print(f"      keys={sorted(reply)} data={json.dumps(reply.get('data'))[:120]}")

print("\n== I. rejections")
for label, overrides in (
    ("offset", {"offset": 2}),
    ("groupingField", {"groupingField": "category"}),
    ("orderByFields", {"orderByFields": ["price:asc"]}),
    ("ids", {"data": None, "ids": [1, 2, 3]}),
):
    agg(f"{label} + aggregation", {"fields": ["category"], "size": 3}, **overrides)
for label, body in (
    ("missing fields", {"size": 3}),
    ("missing size", {"fields": ["category"]}),
    ("negative size", {"fields": ["category"], "size": -1}),
    ("searchSize < size", {"fields": ["category"], "size": 5, "searchSize": 2}),
    ("unknown field", {"fields": ["nope"], "size": 3}),
    ("unknown order key", {"fields": ["category"], "size": 3,
                           "order": [{"key": "bogus", "direction": "asc"}]}),
    ("unknown metric field", {"fields": ["category"], "size": 3,
                              "metrics": {"m": {"op": "avg", "fieldName": "nope"}}}),
    ("empty fields", {"fields": [], "size": 3}),
):
    agg(label, body)

print("\n== J. the entry budget")
print("  -- flat: size * topHits")
for size, top in ((30, 333), (30, 334), (33, 303), (33, 304), (1, 10000), (1, 10001)):
    agg(f"size={size} topHits={top} product={size * top}",
        {"fields": ["doc_id"], "size": size, "topHits": {"size": top}})
print("  -- nq multiplies it")
for nq in (1, 2):
    agg(f"size=3 topHits=2000 product=6000 nq={nq}",
        {"fields": ["doc_id"], "size": 3, "topHits": {"size": 2000}},
        data=[VECTOR] * nq)
print("  -- a nested level's bucket count multiplies the parent's entries")
for size, top, sub_size, sub_top in ((33, 264, 1, 1), (33, 264, 2, 1), (33, 264, 2, 3),
                                     (33, 150, 2, 3), (33, 200, 2, 3), (2, 548, 5, 3)):
    agg(f"size={size} top={top} sub={sub_size}x{sub_top}",
        {"fields": ["doc_id"], "size": size, "topHits": {"size": top},
         "subAggregation": {"fields": ["price"], "size": sub_size,
                            "topHits": {"size": sub_top}}})
print("  -- the nested level has its own budget, scaled by the parent's bucket count")
for size, top, sub_size, sub_top in ((2, 100, 1, 4000), (2, 100, 1, 6000), (5, 100, 3, 600),
                                     (5, 100, 3, 700)):
    agg(f"size={size} top={top} sub={sub_size}x{sub_top}",
        {"fields": ["doc_id"], "size": size, "topHits": {"size": top},
         "subAggregation": {"fields": ["price"], "size": sub_size,
                            "topHits": {"size": sub_top}}})

print("\n== K. cross-endpoint equality (the oracle this family leans on)")
reply = agg("doc_id size=30 topHits=300 + all metrics",
            {"fields": ["doc_id"], "size": 30, "topHits": {"size": 300},
             "metrics": {"n": {"op": "count", "fieldName": "price"},
                         "a": {"op": "avg", "fieldName": "price"},
                         "s": {"op": "sum", "fieldName": "price"},
                         "lo": {"op": "min", "fieldName": "price"},
                         "hi": {"op": "max", "fieldName": "price"}}})
grouped = query("group by doc_id with the same aggregates", filter="id >= 0",
                groupByFields=["doc_id"],
                outputFields=["doc_id", "count(*)", "count(price)", "avg(price)",
                              "sum(price)", "min(price)", "max(price)"], limit=0)
rows = {row["doc_id"]: row for row in (grouped.get("data") or [])}
mismatches = 0
for bucket in (blocks_of(reply)[0].get("buckets") or []) if blocks_of(reply) else []:
    key = bucket["key"][0]["value"]
    row = rows.get(key, {})
    metrics = bucket["metrics"]
    expected = {
        "count": row.get("count(*)"),
        "n": row.get("count(price)"),
        "a": row.get("avg(price)"),
        "s": row.get("sum(price)"),
        "lo": row.get("min(price)"),
        "hi": row.get("max(price)"),
    }
    actual = {"count": bucket["count"], **metrics}
    for name, wanted in expected.items():
        got = actual.get(name)
        if isinstance(got, float) and isinstance(wanted, (int, float)):
            if abs(got - wanted) > max(1e-6, 1e-6 * abs(wanted)):
                mismatches += 1
        elif got != wanted:
            mismatches += 1
print(f"      buckets={len(blocks_of(reply)[0].get('buckets') or []) if blocks_of(reply) else 0} "
      f"mismatched values={mismatches}")
