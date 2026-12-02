"""Measure the query endpoint's aggregation / groupBy / orderBy surface (Milvus v3.0.3).

Read-only. Everything the P0-1 implementation asserts about ``/entities/query`` has to come from
here rather than from the Milvus source alone: which aggregation functions the server accepts, what
the response rows look like, whether ``limit``/``offset`` page *groups* or rows, how
``orderByFields`` interacts with grouping and with the (score-less) row order, and which malformed
shapes are refused and with what code.

Run against the M1 collection (``vdbfuzz_m1_full``: 1200 rows, ``doc_id`` int with 30 groups,
``price`` int, ``category`` string)::

    python scripts/probe_milvus_query_agg.py > output/m2_query_agg_probe.txt 2>&1

The script only issues ``POST /v2/vectordb/entities/query`` requests with reads; it never writes.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.environ.get("MILVUS_URI", "http://172.29.7.236:19530").rstrip("/")
TOKEN = os.environ.get("MILVUS_TOKEN", "root:Milvus")
COLL = os.environ.get("MILVUS_COLLECTION", "vdbfuzz_m1_full")
QUERY = f"{BASE}/v2/vectordb/entities/query"
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}


def call(label: str, **body) -> dict:
    """Issue one query request and print a one-line summary plus the first row."""
    payload = {"collectionName": COLL, **body}
    request = urllib.request.Request(QUERY, data=json.dumps(payload).encode(), headers=HEADERS, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            reply = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        reply = json.loads(error.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print(f"  {label:56s} TRANSPORT {error}")
        return {}
    rows = reply.get("data") if isinstance(reply.get("data"), list) else []
    message = str(reply.get("message") or "")[:110]
    print(f"  {label:56s} code={reply.get('code')!s:5s} rows={len(rows):4d} {message}")
    if rows:
        print(f"      first={json.dumps(rows[0], ensure_ascii=False)[:180]}")
    return reply


print(f"target={BASE} collection={COLL}")

print("\n== baseline: plain query and the legacy single count(*)")
call("filter price >= 0, limit 3", filter="price >= 0", limit=3, outputFields=["id", "price"])
call("count(*) only, limit 1", filter="price >= 0", limit=1, outputFields=["count(*)"])

print("\n== groupByFields + one aggregation")
call("group by category, count(*), limit 5",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"], limit=5)
call("group by doc_id, count(*), limit 5",
     filter="price >= 0", groupByFields=["doc_id"], outputFields=["doc_id", "count(*)"], limit=5)

print("\n== which aggregation functions exist")
for expression in ("count(*)", "sum(price)", "avg(price)", "min(price)", "max(price)",
                   "count(price)", "median(price)", "sum(category)"):
    call(f"aggregate {expression}",
         filter="price >= 0", outputFields=[expression], limit=1)
call("all numeric aggregates over one group",
     filter="price >= 0", groupByFields=["category"],
     outputFields=["category", "count(*)", "sum(price)", "avg(price)", "min(price)", "max(price)"],
     limit=5)

print("\n== limit/offset: rows or groups?")
for limit in (1, 2, 3, 10):
    call(f"group by doc_id, count(*), limit={limit}",
         filter="price >= 0", groupByFields=["doc_id"], outputFields=["doc_id", "count(*)"], limit=limit)
call("group by doc_id, count(*), limit=3 offset=2",
     filter="price >= 0", groupByFields=["doc_id"], outputFields=["doc_id", "count(*)"], limit=3, offset=2)

print("\n== multi-field grouping")
call("group by [category, doc_id], count(*), limit 3",
     filter="price >= 0", groupByFields=["category", "doc_id"],
     outputFields=["category", "doc_id", "count(*)"], limit=3)

print("\n== orderByFields")
call("plain rows ordered by price desc",
     filter="price >= 0", outputFields=["id", "price"], orderByFields=["price:desc"], limit=5)
call("plain rows ordered by price asc",
     filter="price >= 0", outputFields=["id", "price"], orderByFields=["price"], limit=5)
call("groups ordered by category desc",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"],
     orderByFields=["category:desc"], limit=5)
call("groups ordered by the aggregate alias count(*):desc",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"],
     orderByFields=["count(*):desc"], limit=5)
call("order by unknown field",
     filter="price >= 0", outputFields=["id"], orderByFields=["nope:desc"], limit=2)
call("order by bad direction",
     filter="price >= 0", outputFields=["id"], orderByFields=["price:sideways"], limit=2)

print("\n== aggregates combined with a filter")
call("group by category where price > 100",
     filter="price > 100", groupByFields=["category"], outputFields=["category", "count(*)", "sum(price)"],
     limit=5)

print("\n== empty result and degenerate shapes")
call("group by category, matches nothing",
     filter="price > 100000000", groupByFields=["category"], outputFields=["category", "count(*)"], limit=5)
call("aggregate matches nothing",
     filter="price > 100000000", outputFields=["count(*)", "sum(price)"], limit=1)
call("group by category without projecting the key",
     filter="price >= 0", groupByFields=["category"], outputFields=["count(*)"], limit=3)
call("group by + a non-grouped scalar field projected",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "price", "count(*)"], limit=3)
call("group by unknown field",
     filter="price >= 0", groupByFields=["nope"], outputFields=["count(*)"], limit=3)
call("empty groupByFields list",
     filter="price >= 0", groupByFields=[], outputFields=["category", "count(*)"], limit=3)
call("group by + limit 0",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"], limit=0)

print("\n== aggregation without grouping: which shapes keep the legacy count path")
call("count(*) + sum(price), limit 1",
     filter="price >= 0", outputFields=["count(*)", "sum(price)"], limit=1)
call("count(*) + sum(price), limit 0",
     filter="price >= 0", outputFields=["count(*)", "sum(price)"], limit=0)
call("sum(price) + avg(price), limit 1",
     filter="price >= 0", outputFields=["sum(price)", "avg(price)"], limit=1)
call("sum(price), offset 1",
     filter="price >= 0", outputFields=["sum(price)"], offset=1, limit=1)
call("count(*), offset 1",
     filter="price >= 0", outputFields=["count(*)"], offset=1, limit=1)
call("count(*), limit 0",
     filter="price >= 0", outputFields=["count(*)"], limit=0)
call("sum(price), limit 0",
     filter="price >= 0", outputFields=["sum(price)"], limit=0)

print("\n== filter omitted / empty with aggregation")
call("group by category, no filter key", groupByFields=["category"],
     outputFields=["category", "count(*)"], limit=3)
call("group by category, empty filter", filter="", groupByFields=["category"],
     outputFields=["category", "count(*)"], limit=3)
call("aggregate count(*), empty filter", filter="", outputFields=["count(*)"], limit=1)

print("\n== orderBy details")
call("two order keys on plain rows",
     filter="price >= 0", outputFields=["id", "category", "price"],
     orderByFields=["category:asc", "price:desc"], limit=4)
call("group by category, order by price (not grouped)",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"],
     orderByFields=["price:desc"], limit=3)
call("group by category, order by category asc + desc twice",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"],
     orderByFields=["category:asc", "count(*):desc"], limit=3)

print("\n== group paging boundaries")
call("limit=100 (more than the 13 categories)",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"], limit=100)
call("offset=20 (past the groups)",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"], limit=5, offset=20)
call("group by price (high cardinality), limit 4",
     filter="price >= 0", groupByFields=["price"], outputFields=["price", "count(*)"], limit=4)
call("group by category, count(price) per group",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(price)"], limit=4)

print("\n== round 3: count(*) as one of several aggregates, and window relations")
call("count(*) with a filter, single output",
     filter="price > 100", outputFields=["count(*)"], limit=1)
call("sum(price) with a filter",
     filter="price > 100", outputFields=["sum(price)"], limit=1)
call("count(price) + sum(price), limit 1",
     filter="price >= 0", outputFields=["count(price)", "sum(price)"], limit=1)
call("count(*) + avg(price), limit 1",
     filter="price >= 0", outputFields=["count(*)", "avg(price)"], limit=1)
call("count(*) + sum(price), limit 0 offset 1",
     filter="price >= 0", outputFields=["count(*)", "sum(price)"], limit=0, offset=1)
call("plain rows ordered by price desc, limit 2 offset 2",
     filter="price >= 0", outputFields=["id", "price"], orderByFields=["price:desc"], limit=2, offset=2)
call("plain rows ordered by price desc, limit 0",
     filter="price >= 0", outputFields=["id", "price"], orderByFields=["price:desc"], limit=0)
call("groups ordered by category asc, limit 3 offset 2",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"],
     orderByFields=["category:asc"], limit=3, offset=2)
call("groups ordered by category asc, limit 5",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"],
     orderByFields=["category:asc"], limit=5)
call("group by category, no order, limit 5 (baseline order)",
     filter="price >= 0", groupByFields=["category"], outputFields=["category", "count(*)"], limit=5)

print("\n== does exprParams reach this endpoint too?")
call("filter with a {placeholder}",
     filter="price > {min_price}", exprParams={"min_price": 100},
     outputFields=["id", "price"], limit=2)
call("placeholder missing from exprParams",
     filter="price > {absent}", exprParams={}, outputFields=["id"], limit=2)

sys.exit(0)
