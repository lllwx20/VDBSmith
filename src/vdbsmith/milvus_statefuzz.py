"""Milvus's stateful write/read backend."""

from __future__ import annotations

import time
from typing import Any, Sequence

from .milvus_setup import MilvusDataPreparer, MilvusRestClient, MilvusSetupConfig, MilvusSetupError
from .statefuzz import StateRecord


class MilvusStateBackend:
    """The Milvus implementation of the statefuzz backend contract."""

    def __init__(self, config: MilvusSetupConfig):
        self.config = config
        self.client = MilvusRestClient(config)

    # -- collection / ledger ---------------------------------------------------------------

    def _has_collection(self) -> bool:
        reply = self.client.post(
            "/v2/vectordb/collections/has",
            {"dbName": self.config.database, "collectionName": self.config.collection},
        )
        return bool(reply.get("data", {}).get("has", False))

    def reset(self, settle_seconds: float) -> None:
        if self._has_collection():
            self.client.post(
                "/v2/vectordb/collections/drop",
                {"dbName": self.config.database, "collectionName": self.config.collection},
            )
            time.sleep(settle_seconds)
        MilvusDataPreparer(self.config).prepare()

    def ensure_loaded(self, settle_seconds: float) -> None:
        if not self._has_collection():
            MilvusDataPreparer(self.config).prepare()
        self.client.post(
            "/v2/vectordb/collections/load",
            {"dbName": self.config.database, "collectionName": self.config.collection},
        )
        time.sleep(settle_seconds)

    def _query(self, filter_string: str, output_fields: list[str], limit: int = 16384) -> list[dict]:
        reply = self.client.post(
            "/v2/vectordb/entities/query",
            {
                "dbName": self.config.database,
                "collectionName": self.config.collection,
                "filter": filter_string,
                "outputFields": output_fields,
                "limit": limit,
                "consistencyLevel": "Strong",
            },
        )
        data = reply.get("data")
        return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []

    def all_rows(self, fields: Sequence[str], limit: int = 16384) -> list[dict]:
        return self._query("id >= 0", list(fields), limit)

    def rows_by_ids(self, ids: Sequence[int], fields: Sequence[str]) -> list[dict]:
        if not ids:
            return []
        return self._query(f"id in [{', '.join(str(row_id) for row_id in ids)}]", list(fields))

    def all_ids(self, limit: int = 16384) -> set[int]:
        return {
            int(row["id"])
            for row in self._query("id >= 0", ["id"], limit)
            if isinstance(row.get("id"), int)
        }

    def count(self) -> int:
        rows = self._query("id >= 0", ["count(*)"], limit=1)
        value = rows[0].get("count(*)") if rows else None
        if not isinstance(value, int):
            raise AssertionError(f"count(*) returned {value!r}")
        return value

    def stats_count(self) -> int:
        reply = self.client.post(
            "/v2/vectordb/collections/get_stats",
            {"dbName": self.config.database, "collectionName": self.config.collection},
        )
        data = reply.get("data") or {}
        return int(data.get("rowCount", 0))

    def search(self, vector: Sequence[float], ids: Sequence[int], limit: int) -> list[int]:
        if not ids:
            return []
        reply = self.client.post(
            "/v2/vectordb/entities/search",
            {
                "dbName": self.config.database,
                "collectionName": self.config.collection,
                "data": [list(vector)],
                "annsField": "embedding",
                "filter": f"id in [{', '.join(str(row_id) for row_id in ids)}]",
                "limit": max(1, limit),
                "outputFields": ["id"],
                "searchParams": {
                    "metric_type": self.config.vector_fields[0].metric,
                    "params": {},
                },
                "consistencyLevel": "Strong",
            },
        )
        data = reply.get("data")
        if not isinstance(data, list):
            return []
        return [int(row["id"]) for row in data if isinstance(row, dict) and isinstance(row.get("id"), int)]

    # -- writes ----------------------------------------------------------------------------

    def insert(self, records: list[StateRecord]) -> None:
        self.client.post(
            "/v2/vectordb/entities/insert",
            {
                "dbName": self.config.database,
                "collectionName": self.config.collection,
                "data": [record.payload() for record in records],
            },
        )

    def delete(self, ids: list[int]) -> None:
        if not ids:
            return
        self.client.post(
            "/v2/vectordb/entities/delete",
            {
                "dbName": self.config.database,
                "collectionName": self.config.collection,
                "filter": f"id in [{', '.join(str(row_id) for row_id in ids)}]",
            },
        )

    def upsert(self, record: StateRecord) -> None:
        self.client.post(
            "/v2/vectordb/entities/upsert",
            {
                "dbName": self.config.database,
                "collectionName": self.config.collection,
                "data": [record.payload()],
            },
        )

    def stored_vector(self, vector: Sequence[float]) -> tuple[float, ...]:
        return tuple(float(value) for value in vector)

    # -- maintenance ------------------------------------------------------------------------

    def compact(self, settle_seconds: float) -> dict:
        reply = self.client.post(
            "/v2/vectordb/collections/compact",
            {"dbName": self.config.database, "collectionName": self.config.collection},
        )
        time.sleep(settle_seconds)
        return {"op": "compact", "compaction_id": (reply.get("data") or {}).get("compactionID")}

    def reload(self, settle_seconds: float) -> dict:
        def post(path: str, payload: dict[str, Any]) -> None:
            last: Exception | None = None
            for attempt in range(4):
                try:
                    self.client.post(path, payload)
                    return
                except MilvusSetupError as error:
                    last = error
                    if "rate limit" not in str(error).lower():
                        raise
                    time.sleep(10 * (attempt + 1))
            raise last  # type: ignore[misc]

        post(
            "/v2/vectordb/collections/flush",
            {"dbName": self.config.database, "collectionName": self.config.collection},
        )
        time.sleep(settle_seconds)
        post(
            "/v2/vectordb/collections/release",
            {"dbName": self.config.database, "collectionName": self.config.collection},
        )
        time.sleep(settle_seconds)
        post(
            "/v2/vectordb/collections/load",
            {"dbName": self.config.database, "collectionName": self.config.collection},
        )
        time.sleep(settle_seconds)
        return {"op": "flush+reload"}
