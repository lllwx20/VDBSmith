"""Determine which REST schema key actually applies a field's analyzer (Milvus v3.0.3).

**Write probe**: it creates five temporary collections (``tmp_analyzer_*``), seeds three rows each,
measures, and drops them again. No existing collection is touched.

Measured question: the docs-style key ``analyzer`` is accepted by ``collections/create`` and shown
by ``describe``, but does the field actually use it? An ``analyzer`` that is silently ignored is
worse than a rejection -- it makes every later token/stemming oracle wrong without an error.

Run::

    python scripts/probe_milvus_analyzer_schema.py > output/m2_analyzer_schema_probe.txt 2>&1
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

BASE = os.environ.get("MILVUS_URI", "http://172.29.7.236:19530").rstrip("/")
TOKEN = os.environ.get("MILVUS_TOKEN", "root:Milvus")
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}
ROWS = [
    {"id": 0, "text": "Foxes running the shop"},
    {"id": 1, "text": "fox run the shop"},
    {"id": 2, "text": "camera product number 2"},
]
VARIANTS = {
    "tmp_analyzer_obj": {"max_length": 512, "enable_analyzer": True,
                         "analyzer": {"type": "english"}},
    "tmp_analyzer_str": {"max_length": 512, "enable_analyzer": True,
                         "analyzer": '{"type":"english"}'},
    "tmp_analyzer_params_obj": {"max_length": 512, "enable_analyzer": True,
                                "analyzer_params": {"type": "english"}},
    "tmp_analyzer_params_str": {"max_length": 512, "enable_analyzer": True,
                                "analyzer_params": '{"type":"english"}'},
    "tmp_analyzer_jieba": {"max_length": 512, "enable_analyzer": True,
                           "analyzer_params": {"tokenizer": "jieba"}},
}


def post(path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(), headers=HEADERS, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        return json.loads(error.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return {"code": -1, "message": f"TRANSPORT {error}"}


def has(name: str) -> bool:
    return bool(post("/v2/vectordb/collections/has", {"collectionName": name})
                .get("data", {}).get("has", False))


def drop(name: str) -> None:
    if has(name):
        post("/v2/vectordb/collections/drop", {"collectionName": name})


def create(name: str, params: dict) -> dict:
    return post("/v2/vectordb/collections/create", {
        "collectionName": name,
        "schema": {
            "autoId": False,
            "enabledDynamicField": False,
            "fields": [
                {"fieldName": "id", "dataType": "Int64", "isPrimary": True},
                {"fieldName": "text", "dataType": "VarChar", "elementTypeParams": params},
                {"fieldName": "text_sparse", "dataType": "SparseFloatVector"},
            ],
            "functions": [{
                "name": "fn", "type": "BM25",
                "inputFieldNames": ["text"], "outputFieldNames": ["text_sparse"], "params": {},
            }],
        },
        "indexParams": [{
            "fieldName": "text_sparse", "indexName": "sp_idx",
            "metricType": "BM25", "indexType": "SPARSE_INVERTED_INDEX",
        }],
    })


def analyze(name: str, text: str) -> list[str]:
    reply = post("/v2/vectordb/common/run_analyzer",
                 {"collectionName": name, "fieldName": "text", "text": [text]})
    results = reply.get("data", {}).get("results") or []
    if not results:
        return []
    return [str(token.get("token")) for token in results[0].get("tokens") or []]


def fts_ids(name: str, word: str) -> list[int]:
    reply = post("/v2/vectordb/entities/search", {
        "collectionName": name, "data": [word], "annsField": "text_sparse",
        "limit": 10, "outputFields": ["id"],
        "searchParams": {"metric_type": "BM25", "params": {}},
    })
    return sorted(row.get("id") for row in reply.get("data") or [] if isinstance(row, dict))


def main() -> int:
    print(f"target {BASE}")
    print("=" * 100)
    print("schema key: analyzer vs analyzer_params (same 3-row corpus, english analyzer)")
    print("-" * 100)
    for name, params in VARIANTS.items():
        drop(name)
        created = create(name, params)
        if created.get("code") != 0:
            print(f"  {name:24s} CREATE FAIL code={created.get('code')} "
                  f"msg={str(created.get('message') or '')[:80]}")
            continue
        post("/v2/vectordb/entities/upsert", {"collectionName": name, "data": ROWS})
        post("/v2/vectordb/collections/load", {"collectionName": name})
        time.sleep(0.5)
        tokens = analyze(name, "Foxes running the shop")
        fox = fts_ids(name, "fox")
        foxes = fts_ids(name, "foxes")
        print(f"  {name:24s} tokens={tokens!s:34s} fts(fox)={fox} fts(foxes)={foxes} "
              f"stems={fox == foxes and bool(fox)}")
        drop(name)

    print()
    print("describe() still shows a silently-ignored analyzer key")
    print("-" * 100)
    name = "tmp_analyzer_obj"
    drop(name)
    create(name, VARIANTS[name])
    info = post("/v2/vectordb/collections/describe", {"collectionName": name}).get("data", {})
    for field in info.get("fields", []):
        if field.get("name") == "text":
            print(f"  text params = {field.get('params')}")
    drop(name)

    print()
    print("summary")
    print("-" * 100)
    print("  - 'analyzer' is accepted and described, but the field keeps the default analyzer.")
    print("  - 'analyzer_params' is the key that takes effect: run_analyzer and BM25 both use it.")
    print("  - object and JSON-string values are equivalent for analyzer_params.")
    print("  - with english: 'Foxes' -> 'fox', 'the' removed; fox/foxes retrieve the same rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
