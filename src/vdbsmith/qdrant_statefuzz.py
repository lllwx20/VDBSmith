"""Qdrant's stateful write/read backend."""

from __future__ import annotations

from typing import Any, Sequence
from urllib.parse import quote

from .qdrant_setup import QdrantDataPreparer, QdrantRestClient, QdrantSetupConfig, QdrantSetupError
from .statefuzz import StateRecord


class QdrantStateBackend:
    """The Qdrant implementation of the statefuzz backend contract."""

    def __init__(self, config: QdrantSetupConfig):
        self.config = config
        self.client = QdrantRestClient(config)

    @staticmethod
    def _path(collection: str) -> str:
        return f"/collections/{quote(collection, safe='')}"

    def _has_collection(self) -> bool:
        try:
            answer = self.client.get(f"{self._path(self.config.collection)}/exists")
        except QdrantSetupError:
            return False
        result = answer.get("result")
        return bool(result.get("exists")) if isinstance(result, dict) else bool(result)

    # -- collection / ledger ---------------------------------------------------------------

    def reset(self, settle_seconds: float) -> None:
        if self._has_collection():
            try:
                self.client.delete(self._path(self.config.collection))
            except QdrantSetupError:
                pass
        QdrantDataPreparer(self.config).prepare()

    def ensure_loaded(self, settle_seconds: float) -> None:
        if not self._has_collection():
            QdrantDataPreparer(self.config).prepare()
        # Qdrant collections are queryable as soon as the upsert returns; no load step.

    def _vector_name(self) -> str:
        return self.config.vector_fields[0].name

    def _point_vector(self, record: StateRecord) -> Any:
        if self.config.named_vectors:
            return {self._vector_name(): list(record.vector)}
        return list(record.vector)

    def _point_payload(self, record: StateRecord) -> dict[str, Any]:
        return {
            "doc_id": record.doc_id,
            "price": record.price,
            "category": record.category,
        }

    def _row(self, point: dict[str, Any], fields: Sequence[str]) -> dict[str, Any]:
        payload = point.get("payload")
        row = dict(payload) if isinstance(payload, dict) else {}
        row["id"] = point.get("id")
        if "embedding" in fields:
            vector = point.get("vector")
            if self.config.named_vectors and isinstance(vector, dict):
                vector = vector.get(self._vector_name())
            if isinstance(vector, list):
                row["embedding"] = vector
        return row

    def _scroll(
        self,
        fields: Sequence[str],
        *,
        ids: Sequence[int] | None = None,
        limit: int = 16384,
    ) -> list[dict]:
        payload_fields = [name for name in fields if name not in {"id", "embedding"}]
        with_vector = "embedding" in fields
        body_base: dict[str, Any] = {
            "with_payload": payload_fields if payload_fields else False,
            "with_vector": with_vector,
        }
        if ids is not None:
            if not ids:
                return []
            body_base["filter"] = {"must": [{"has_id": [int(row_id) for row_id in ids]}]}
        rows: list[dict] = []
        offset: Any = None
        page = 1000
        remaining = max(0, limit)
        while remaining > 0:
            body = dict(body_base)
            body["limit"] = min(page, remaining)
            if offset is not None:
                body["offset"] = offset
            answer = self.client.post(
                f"{self._path(self.config.collection)}/points/scroll", body
            )
            result = answer.get("result")
            if not isinstance(result, dict):
                break
            points = result.get("points") or []
            if not isinstance(points, list):
                break
            for point in points:
                if isinstance(point, dict):
                    rows.append(self._row(point, fields))
            remaining -= len(points)
            offset = result.get("next_page_offset")
            if offset is None or not points:
                break
        return rows

    def all_rows(self, fields: Sequence[str], limit: int = 16384) -> list[dict]:
        return self._scroll(fields, limit=limit)

    def rows_by_ids(self, ids: Sequence[int], fields: Sequence[str]) -> list[dict]:
        return self._scroll(fields, ids=ids, limit=max(1, len(ids)))

    def all_ids(self, limit: int = 16384) -> set[int]:
        return {
            int(row["id"])
            for row in self._scroll(["id"], limit=limit)
            if isinstance(row.get("id"), int)
        }

    def count(self) -> int:
        answer = self.client.post(
            f"{self._path(self.config.collection)}/points/count",
            {"exact": True},
        )
        result = answer.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("count"), int):
            raise AssertionError(f"Qdrant count returned {answer!r}")
        return int(result["count"])

    def stats_count(self) -> int:
        # Qdrant has no stale row-count statistic; the exact count is the only value.
        return self.count()

    def search(self, vector: Sequence[float], ids: Sequence[int], limit: int) -> list[int]:
        if not ids:
            return []
        body: dict[str, Any] = {
            "query": list(vector),
            "filter": {"must": [{"has_id": [int(row_id) for row_id in ids]}]},
            "limit": max(1, limit),
            "with_payload": False,
            "with_vector": False,
        }
        if self.config.named_vectors:
            body["using"] = self._vector_name()
        answer = self.client.post(
            f"{self._path(self.config.collection)}/points/query", body
        )
        result = answer.get("result")
        points = result.get("points") if isinstance(result, dict) else None
        if not isinstance(points, list):
            return []
        return [
            int(point["id"])
            for point in points
            if isinstance(point, dict) and isinstance(point.get("id"), int)
        ]

    # -- writes ----------------------------------------------------------------------------

    def _point(self, record: StateRecord) -> dict[str, Any]:
        return {
            "id": record.id,
            "vector": self._point_vector(record),
            "payload": self._point_payload(record),
        }

    def insert(self, records: list[StateRecord]) -> None:
        self.client.put(
            f"{self._path(self.config.collection)}/points",
            {"points": [self._point(record) for record in records]},
            query={"wait": "true"},
        )

    def delete(self, ids: list[int]) -> None:
        if not ids:
            return
        self.client.post(
            f"{self._path(self.config.collection)}/points/delete",
            {"points": [int(row_id) for row_id in ids]},
            query={"wait": "true"},
        )

    def upsert(self, record: StateRecord) -> None:
        self.client.put(
            f"{self._path(self.config.collection)}/points",
            {"points": [self._point(record)]},
            query={"wait": "true"},
        )

    def stored_vector(self, vector: Sequence[float]) -> tuple[float, ...]:
        """Qdrant normalises Cosine vectors on write; the ledger must use the stored form."""
        values = tuple(float(value) for value in vector)
        if self.config.vector_fields[0].metric.upper() != "COSINE":
            return values
        norm = sum(value * value for value in values) ** 0.5
        if norm == 0:
            return values
        return tuple(value / norm for value in values)

    # -- maintenance ------------------------------------------------------------------------

    def compact(self, settle_seconds: float) -> dict:
        return {"op": "compact", "skipped": "Qdrant has no compaction endpoint"}

    def reload(self, settle_seconds: float) -> dict:
        return {"op": "flush+reload", "skipped": "Qdrant has no flush/load cycle"}
