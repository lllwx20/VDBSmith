"""Probe the *legal* query surface: which extra axes can be randomised without a rejection.

Read-only (search only). Each probe prints the outcome so the answer to "what can we vary
without producing meaningless queries" is evidence rather than folklore.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

SEARCH = "http://127.0.0.1:19530/v2/vectordb/entities/search"
ADVANCED = "http://127.0.0.1:19530/v2/vectordb/entities/advanced_search"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
COLL = "vdbfuzz_demo"


def vec(seed: int) -> list[float]:
    return [((i * (seed + 7)) % 100) / 100.0 - 0.5 for i in range(128)]


def call(url: str, body: dict) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=H, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        try:
            return json.loads(error.read().decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001
            return {"code": error.code, "message": "unparsable body"}


def search(label: str, **overrides) -> dict:
    body = {
        "collectionName": COLL,
        "data": [vec(1)],
        "annsField": "embedding",
        "limit": 5,
        "outputFields": ["year", "category"],
        "searchParams": {"metric_type": "COSINE", "params": {}},
    }
    body.update(overrides)
    payload = call(SEARCH, body)
    data = payload.get("data")
    shape = describe(data)
    message = (payload.get("message") or "")[:150].replace("\n", " ")
    print(f"  {label:46s} code={payload.get('code')!s:5s} {shape}  {message}")
    return payload


def describe(data) -> str:
    if data is None:
        return "no data"
    if not isinstance(data, list):
        return f"type={type(data).__name__}"
    if not data:
        return "0 rows"
    if isinstance(data[0], list):
        return f"nq={len(data)} groups of {[len(group) for group in data][:4]}"
    return f"{len(data)} rows keys={sorted(data[0])[:6]}"


print("=== A. pagination: offset ===")
search("no offset, limit 5")
search("offset=0", offset=0)
search("offset=3", offset=3)
search("offset=3 limit=2", offset=3, limit=2)
search("offset=16000 limit=1000", offset=16000, limit=1000)
search("offset=16384 limit=1", offset=16384, limit=1)
search("offset=20000 limit=5", offset=20000, limit=5)
search("offset=-1", offset=-1)
search("offset with filter", filter='year > 0', offset=2)
search("offset inside searchParams", searchParams={"metric_type": "COSINE", "params": {"offset": 5}})

print("\n=== B. batch queries: nq > 1 ===")
payload = search("3 query vectors, limit 5", data=[vec(1), vec(2), vec(3)])
search("3 query vectors, limit 1", data=[vec(1), vec(2), vec(3)], limit=1)
search("nq=2 with filter", data=[vec(1), vec(4)], filter='active == true')
search("limit 16384 with nq=2", data=[vec(1), vec(2)], limit=16384)

print("\n=== C. filter grammar beyond single comparisons ===")
for label, expr in [
    ("A && B", 'year > 0 && category == "book"'),
    ("A || B", 'year < 0 || category == "alpha"'),
    ("not (A)", "not (year > 0)"),
    ("parentheses + mixed", '(year > 0 || active == true) && category != "book"'),
    ("in [..] strings", 'category in ["book", "alpha"]'),
    ("not in [..]", 'category not in ["book"]'),
    ("in [..] ints", "year in [1, 2, 3]"),
    ("like prefix", 'category like "gr%"'),
    ("like underscore", 'category like "grou_-%"'),
    ("is null", "category is null"),
    ("field vs field", "year > year"),
    ("arithmetic", "year + 1 > 2"),
    ("json/array op", 'category["a"] == 1'),
    ("text match", 'TEXTMATCH(category, "book")'),
    ("case sensitivity", 'CATEGORY == "book"'),
]:
    search(label, filter=expr)

print("\n=== D. search params the engine may act on ===")
for label, params in [
    ("none", {}),
    ("level=1", {"level": 1}),
    ("level=2", {"level": 2}),
    ("refine_k=1.0", {"refine_k": 1.0}),
    ("ignore_growing=false", {"ignore_growing": False}),
    ("ignore_growing=true", {"ignore_growing": True}),
    ("nprobe=1", {"nprobe": 1}),
    ("ef=16", {"ef": 16}),
    ("search_list=10", {"search_list": 10}),
    ("radius=0.9 range_filter=1.0", {"radius": 0.9, "range_filter": 1.0}),
    ("radius=0.0 only", {"radius": 0.0}),
]:
    search(label, searchParams={"metric_type": "COSINE", "params": params})

print("\n=== E. ignore_growing differential (same rows?) ===")


def ids(params: dict) -> list:
    payload = call(SEARCH, {
        "collectionName": COLL, "data": [vec(1)], "annsField": "embedding", "limit": 20,
        "outputFields": ["id"], "searchParams": {"metric_type": "COSINE", "params": params},
    })
    return [row.get("id") for row in (payload.get("data") or [])]


growing_on = ids({"ignore_growing": True})
growing_off = ids({"ignore_growing": False})
print(f"  ignore_growing=true  -> {len(growing_on)} ids")
print(f"  ignore_growing=false -> {len(growing_off)} ids")
print(f"  identical sets: {growing_on == growing_off}")

print("\n=== F. other endpoints / body fields ===")
search("groupByField=category", groupByField="category")
search("group_by_field=category", group_by_field="category")
search("partitionNames=[_default]", partitionNames=["_default"])
search("partitionNames=[missing]", partitionNames=["does_not_exist"])
search("consistencyLevel=Strong", consistencyLevel="Strong")
search("consistencyLevel=Bogus", consistencyLevel="NotALevel")
search("unknown body field", nonsenseBodyField=1)
search("limit and offset equal to the bound", limit=16383, offset=1)
reply = call(ADVANCED, {
    "collectionName": COLL,
    "data": [[vec(1)]],
    "annsField": "embedding",
    "limit": 3,
    "searchParams": {"metric_type": "COSINE", "params": {}},
})
print(f"  advanced_search single annsField -> code={reply.get('code')} {(reply.get('message') or '')[:110]}")
sys.exit(0)
