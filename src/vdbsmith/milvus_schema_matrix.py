"""Milvus's schema/data-distribution matrix runner."""

from __future__ import annotations

import time

from .milvus_setup import MilvusRestClient, MilvusSetupConfig
from .schema_matrix import MatrixVariant, build_rows


class MilvusSchemaMatrix:
    """Create one collection per distribution and run the exact probe set."""

    def __init__(self, config: MilvusSetupConfig, *, dimension: int = 32):
        self.config = config
        self.client = MilvusRestClient(config)
        self.dimension = dimension

    def _collection(self, variant: MatrixVariant) -> str:
        return f"vdbfuzz_matrix_{variant.name}"

    def _drop(self, collection: str) -> None:
        self.client.post(
            "/v2/vectordb/collections/drop",
            {"dbName": self.config.database, "collectionName": collection},
        )

    def _create(self, collection: str) -> None:
        self.client.post(
            "/v2/vectordb/collections/create",
            {
                "dbName": self.config.database,
                "collectionName": collection,
                "schema": {
                    "autoId": False,
                    "enabledDynamicField": False,
                    "fields": [
                        {"fieldName": "id", "dataType": "Int64", "isPrimary": True},
                        {
                            "fieldName": "embedding",
                            "dataType": "FloatVector",
                            "elementTypeParams": {"dim": self.dimension},
                        },
                        {"fieldName": "doc_id", "dataType": "Int64"},
                        {"fieldName": "price", "dataType": "Int64"},
                        {
                            "fieldName": "category",
                            "dataType": "VarChar",
                            "elementTypeParams": {"max_length": 128},
                        },
                        {
                            "fieldName": "nullable_price",
                            "dataType": "Int64",
                            "nullable": True,
                        },
                    ],
                },
                "indexParams": [
                    {
                        "fieldName": "embedding",
                        "indexName": "embedding_idx",
                        "metricType": "COSINE",
                        "indexType": "AUTOINDEX",
                    }
                ],
            },
        )

    def _query(self, collection: str, body: dict) -> dict:
        payload = {"dbName": self.config.database, "collectionName": collection, **body}
        return self.client.post("/v2/vectordb/entities/query", payload)

    def _search(self, collection: str, body: dict) -> dict:
        payload = {"dbName": self.config.database, "collectionName": collection, **body}
        return self.client.post("/v2/vectordb/entities/search", payload)

    def _flush(self, collection: str) -> None:
        for attempt in range(4):
            try:
                self.client.post(
                    "/v2/vectordb/collections/flush",
                    {"dbName": self.config.database, "collectionName": collection},
                )
                return
            except Exception as error:
                if "rate limit" not in str(error).lower() or attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))

    def run_variant(self, variant: MatrixVariant, keep: bool = False) -> dict:
        collection = self._collection(variant)
        self._drop(collection)
        self._create(collection)
        rows = build_rows(variant, self.dimension)
        batch_size = max(1, len(rows) // variant.batches) if rows else 1
        try:
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                if not batch:
                    continue
                self.client.post(
                    "/v2/vectordb/entities/insert",
                    {"dbName": self.config.database, "collectionName": collection, "data": batch},
                )
                if variant.batches > 1:
                    self._flush(collection)
                    time.sleep(1)
            self.client.post(
                "/v2/vectordb/collections/load",
                {"dbName": self.config.database, "collectionName": collection},
            )
            time.sleep(2)

            expected = {row["id"] for row in rows}
            count = self._query(
                collection,
                {"filter": "id >= 0", "outputFields": ["count(*)"], "limit": 1},
            ).get("data", [{}])[0].get("count(*)")
            ids = {
                int(row["id"])
                for row in self._query(
                    collection,
                    {"filter": "id >= 0", "outputFields": ["id"], "limit": 16384},
                ).get("data", [])
                if isinstance(row.get("id"), int)
            }
            limit_one = len(
                self._query(
                    collection,
                    {"filter": "id >= 0", "outputFields": ["id"], "limit": 1},
                ).get("data", [])
            )
            offset = len(
                self._query(
                    collection,
                    {"filter": "id >= 0", "outputFields": ["id"], "limit": 1, "offset": len(expected)},
                ).get("data", [])
            )
            filtered_count = self._query(
                collection,
                {"filter": "price >= 0", "outputFields": ["count(*)"], "limit": 1},
            ).get("data", [{}])[0].get("count(*)")
            null_count = self._query(
                collection,
                {"filter": "nullable_price is null", "outputFields": ["count(*)"], "limit": 1},
            ).get("data", [{}])[0].get("count(*)")
            expected_null = sum(row["nullable_price"] is None for row in rows)
            searched = [
                int(row["id"])
                for row in self._search(
                    collection,
                    {
                        "data": [[0.1] * self.dimension],
                        "annsField": "embedding",
                        "filter": "id >= 0",
                        "limit": min(3, len(expected)) if expected else 1,
                        "outputFields": ["id"],
                        "searchParams": {"metric_type": "COSINE", "params": {}},
                    },
                ).get("data", [])
                if isinstance(row.get("id"), int)
            ]

            problems = []
            if count != len(expected):
                problems.append(f"count={count}, expected={len(expected)}")
            if ids != expected:
                problems.append(f"id set size={len(ids)}, expected={len(expected)}")
            if limit_one != min(1, len(expected)):
                problems.append(f"limit=1 returned {limit_one}")
            if offset != 0:
                problems.append(f"offset={len(expected)} returned {offset} rows")
            if filtered_count != len(expected):
                problems.append(f"filtered count={filtered_count}, expected={len(expected)}")
            if null_count != expected_null:
                problems.append(f"null count={null_count}, expected={expected_null}")
            if len(searched) > min(3, len(expected)):
                problems.append(f"search returned {len(searched)} rows")
            if not set(searched).issubset(expected):
                problems.append(f"search returned unknown ids {sorted(set(searched) - expected)[:3]}")
            return {
                "variant": variant.name,
                "collection": collection,
                "rows": len(rows),
                "count": count,
                "limit_one": limit_one,
                "offset_rows": offset,
                "filtered_count": filtered_count,
                "null_count": null_count,
                "search_rows": len(searched),
                "problems": problems,
            }
        finally:
            if not keep:
                try:
                    self._drop(collection)
                except Exception:
                    pass
