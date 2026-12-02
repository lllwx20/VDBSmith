"""Create the two probe collections the M1 (grouping + hybrid) probes need.

This is the only M1 script that mutates the target: it creates two collections if
missing (idempotent), upserts deterministic rows and loads them. The probes themselves
stay read-only.

- ``vdbfuzz_m1_grouping``: one dense field + a *skewed* grouping scalar (``doc_id``,
  30 groups whose sizes differ by ~30x), ``price`` for orderBy probes, ``category``
  with its own skew.
- ``vdbfuzz_m1_hybrid``: two dense fields (``text_dense`` 64-dim, ``image_dense``
  32-dim) + a ``text`` VARCHAR with analyzer + a BM25 function producing
  ``text_sparse`` (SPARSE_FLOAT_VECTOR), the shape the hybrid docs use.

Wire format follows milvus-docs v3.0.x (grouping-search.md / multi-vector-search.md)
and the REST patterns already measured in ``src/vdbsmith/milvus_setup.py``.

Usage:
  python scripts\\prepare_m1_collections.py [--uri http://host:19530] [--token root:Milvus]
                                            [--reset] [--rows 1200]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "milvus_config.json"
GROUPING_COLLECTION = "vdbfuzz_m1_grouping"
HYBRID_COLLECTION = "vdbfuzz_m1_hybrid"

GROUPING_GROUPS = 30

# Shared word pools so BM25 queries can actually match several rows.
TEXT_ADJ = ["white", "black", "blue", "red", "green", "compact", "wireless", "stainless",
            "noise-cancelling", "lightweight", "waterproof", "ergonomic", "portable", "heavy-duty"]
TEXT_NOUN = ["headphones", "water bottle", "t-shirt", "keyboard", "mouse", "backpack",
             "lamp", "watch", "camera", "speaker", "chair", "desk", "mug", "notebook"]


def load_config_defaults() -> tuple[str, str, str]:
    raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    connection = raw.get("connection", {})
    return (
        str(connection.get("uri", "")).rstrip("/"),
        str(connection.get("token", "")),
        str(connection.get("database", "default")),
    )


class Rest:
    def __init__(self, uri: str, token: str, database: str):
        self.uri = uri
        self.token = token
        self.database = database

    def post(self, endpoint: str, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(
            f"{self.uri}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=60) as response:
                body = response.read().decode("utf-8", "replace")
        except HTTPError as error:
            raise RuntimeError(f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise RuntimeError(f"cannot reach {self.uri}: {error}") from error
        result = json.loads(body)
        if result.get("code", 0) != 0:
            raise RuntimeError(f"rejected: {result.get('message', result)}")
        return result

    def has(self, collection: str) -> bool:
        payload = self.post("/v2/vectordb/collections/has", {
            "dbName": self.database, "collectionName": collection,
        })
        return bool(payload.get("data", {}).get("has", False))

    def drop(self, collection: str) -> None:
        self.post("/v2/vectordb/collections/drop", {
            "dbName": self.database, "collectionName": collection,
        })
        print(f"  dropped {collection}")


def make_grouping_rows(rng: random.Random, row_count: int) -> list[dict]:
    # Zipf-ish skew: group g gets weight 1/(g+1), so group 0 is ~30x group 29.
    weights = [1.0 / (g + 1) for g in range(GROUPING_GROUPS)]
    doc_ids = rng.choices(range(GROUPING_GROUPS), weights=weights, k=row_count)
    rows = []
    for row_id in range(row_count):
        doc_id = doc_ids[row_id]
        rows.append({
            "id": row_id,
            "embedding": [rng.uniform(-1.0, 1.0) for _ in range(128)],
            "doc_id": doc_id,
            "price": 1 + rng.randrange(1000),
            # category skew is independent of doc_id so probes can use either field.
            "category": rng.choices(
                [f"cat-{c}" for c in range(10)], weights=[1.0 / (c + 1) for c in range(10)]
            )[0],
        })
    return rows


def make_hybrid_rows(rng: random.Random, row_count: int) -> list[dict]:
    rows = []
    for row_id in range(row_count):
        adj = rng.choice(TEXT_ADJ)
        noun = rng.choice(TEXT_NOUN)
        rows.append({
            "id": row_id,
            "text": f"{adj} {noun} with product number {row_id}",
            "text_dense": [rng.uniform(-1.0, 1.0) for _ in range(64)],
            "image_dense": [rng.uniform(-1.0, 1.0) for _ in range(32)],
        })
    return rows


def prepare_grouping(rest: Rest, row_count: int, seed: int) -> None:
    name = GROUPING_COLLECTION
    if rest.has(name):
        print(f"{name} exists, reusing")
    else:
        print(f"creating {name}")
        rest.post("/v2/vectordb/collections/create", {
            "dbName": rest.database,
            "collectionName": name,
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
                     "elementTypeParams": {"max_length": 64}},
                ],
            },
            "indexParams": [
                {"fieldName": "embedding", "indexName": "embedding_idx",
                 "metricType": "COSINE", "indexType": "AUTOINDEX"},
            ],
        })
    rng = random.Random(seed)
    rows = make_grouping_rows(rng, row_count)
    for start in range(0, len(rows), 100):
        rest.post("/v2/vectordb/entities/upsert", {
            "dbName": rest.database, "collectionName": name,
            "data": rows[start:start + 100],
        })
    rest.post("/v2/vectordb/collections/load", {
        "dbName": rest.database, "collectionName": name,
    })
    print(f"{name}: {len(rows)} rows, loaded")


def prepare_hybrid(rest: Rest, row_count: int, seed: int) -> None:
    name = HYBRID_COLLECTION
    if rest.has(name):
        print(f"{name} exists, reusing")
    else:
        print(f"creating {name}")
        rest.post("/v2/vectordb/collections/create", {
            "dbName": rest.database,
            "collectionName": name,
            "schema": {
                "autoId": False,
                "enabledDynamicField": False,
                "fields": [
                    {"fieldName": "id", "dataType": "Int64", "isPrimary": True},
                    {"fieldName": "text", "dataType": "VarChar",
                     "elementTypeParams": {"max_length": 512, "enable_analyzer": True}},
                    {"fieldName": "text_dense", "dataType": "FloatVector",
                     "elementTypeParams": {"dim": 64}},
                    {"fieldName": "text_sparse", "dataType": "SparseFloatVector"},
                    {"fieldName": "image_dense", "dataType": "FloatVector",
                     "elementTypeParams": {"dim": 32}},
                ],
                "functions": [
                    {"name": "text_bm25_emb", "type": "BM25",
                     "inputFieldNames": ["text"], "outputFieldNames": ["text_sparse"],
                     "params": {}},
                ],
            },
            "indexParams": [
                {"fieldName": "text_dense", "indexName": "text_dense_idx",
                 "metricType": "IP", "indexType": "AUTOINDEX"},
                {"fieldName": "text_sparse", "indexName": "text_sparse_idx",
                 "metricType": "BM25", "indexType": "SPARSE_INVERTED_INDEX"},
                {"fieldName": "image_dense", "indexName": "image_dense_idx",
                 "metricType": "IP", "indexType": "AUTOINDEX"},
            ],
        })
    rng = random.Random(seed)
    rows = make_hybrid_rows(rng, row_count)
    for start in range(0, len(rows), 100):
        rest.post("/v2/vectordb/entities/upsert", {
            "dbName": rest.database, "collectionName": name,
            "data": rows[start:start + 100],
        })
    rest.post("/v2/vectordb/collections/load", {
        "dbName": rest.database, "collectionName": name,
    })
    print(f"{name}: {len(rows)} rows, loaded")


def main() -> int:
    default_uri, default_token, default_db = load_config_defaults()
    parser = argparse.ArgumentParser(description="Prepare the M1 probe collections")
    parser.add_argument("--uri", default=default_uri)
    parser.add_argument("--token", default=default_token)
    parser.add_argument("--database", default=default_db)
    parser.add_argument("--rows", type=int, default=1200, help="rows for the grouping collection")
    parser.add_argument("--hybrid-rows", type=int, default=300, help="rows for the hybrid collection")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--reset", action="store_true", help="drop and recreate both collections")
    args = parser.parse_args()

    rest = Rest(args.uri.rstrip("/"), args.token, args.database)
    print(f"target {rest.uri} db={rest.database}")
    if args.reset:
        for name in (GROUPING_COLLECTION, HYBRID_COLLECTION):
            try:
                if rest.has(name):
                    rest.drop(name)
            except RuntimeError as error:
                print(f"  drop {name} failed: {error}", file=sys.stderr)
        time.sleep(2)
    prepare_grouping(rest, args.rows, args.seed)
    prepare_hybrid(rest, args.hybrid_rows, args.seed + 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
