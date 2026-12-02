"""Measure the scalar-query endpoint's limit semantics, so the check rests on evidence.

Read-only. Answers two questions the oracle depends on: what `limit = 0` returns (and whether the
predicate still applies), and whether `offset` still pages when `limit = 0`.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

QUERY = "http://127.0.0.1:19530/v2/vectordb/entities/query"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
COLL = "vdbfuzz_demo"


def query(label: str, **body) -> None:
    payload = {"collectionName": COLL, "outputFields": ["id", "year"], **body}
    request = urllib.request.Request(QUERY, data=json.dumps(payload).encode(), headers=H, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            reply = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        reply = json.loads(error.read().decode("utf-8", "replace"))
    rows = reply.get("data") or []
    message = (reply.get("message") or "")[:80]
    print(f"  {label:52s} code={reply.get('code')!s:5s} rows={len(rows):5d} {message}")


print("collection has 1000 rows")
print("\nlimit = 0:")
query("no filter at all", limit=0, filter="")
query("filter matching everything (id >= 0)", limit=0, filter="id >= 0")
query("filter matching a subset (year > 500)", limit=0, filter="year > 500")
query("filter matching little (year > 990)", limit=0, filter="year > 990")
query("filter matching nothing (year > 100000)", limit=0, filter="year > 100000")

print("\nlimit = 0 with offset:")
query("offset=3, filter matching everything", limit=0, offset=3, filter="id >= 0")
query("offset=999, filter matching everything", limit=0, offset=999, filter="id >= 0")

print("\npositive limits for comparison:")
for limit in (1, 5, 1000, 16384):
    query(f"limit={limit}", limit=limit, filter="id >= 0")
sys.exit(0)
