"""Qdrant's schema/data-distribution matrix runner."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from .qdrant_setup import QdrantRestClient, QdrantSetupConfig, QdrantSetupError
from .schema_matrix import MatrixVariant, build_rows

#: Payload indexes this matrix creates before inserting rows.
_FIELDS: dict[str, str] = {
    "doc_id": "integer",
    "price": "integer",
    "category": "keyword",
    "nullable_price": "integer",
}


def _collection_path(collection: str) -> str:
    return f"/collections/{quote(collection, safe='')}"


class QdrantSchemaMatrix:
    """Create one Qdrant collection per distribution and run the same exact probe set."""

    def __init__(self, config: QdrantSetupConfig, *, dimension: int = 32):
        self.config = config
        self.client = QdrantRestClient(config)
        self.dimension = dimension

    def _collection(self, variant: MatrixVariant) -> str:
        return f"vdbfuzz_matrix_{variant.name}"

    def _drop(self, collection: str) -> None:
        try:
            self.client.delete(_collection_path(collection))
        except QdrantSetupError:
            # A missing collection is the normal starting state.
            pass

    def _create(self, collection: str) -> None:
        base = _collection_path(collection)
        self._drop(collection)
        self.client.put(
            base,
            {"vectors": {"size": self.dimension, "distance": "Cosine"}},
        )
        for field, schema in _FIELDS.items():
            self.client.put(
                f"{base}/index",
                {"field_name": field, "field_schema": schema},
                query={"wait": "true"},
            )

    def _count(self, collection: str, filter_value: dict[str, Any] | None = None) -> int:
        body: dict[str, Any] = {"exact": True}
        if filter_value is not None:
            body["filter"] = filter_value
        answer = self.client.post(f"{_collection_path(collection)}/points/count", body)
        result = answer.get("result")
        if not isinstance(result, dict) or "count" not in result:
            raise QdrantSetupError(f"Qdrant count response has no result.count: {answer!r}")
        return int(result["count"])

    def _ids(self, collection: str, limit: int = 16384) -> set[int]:
        base = _collection_path(collection)
        ids: set[int] = set()
        offset: Any = None
        page = 1000
        while len(ids) < limit:
            body: dict[str, Any] = {
                "limit": min(page, limit - len(ids)),
                "with_payload": False,
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset
            answer = self.client.post(f"{base}/points/scroll", body)
            result = answer.get("result")
            if not isinstance(result, dict):
                break
            points = result.get("points") or []
            if not isinstance(points, list):
                break
            for point in points:
                if isinstance(point, dict) and isinstance(point.get("id"), int):
                    ids.add(point["id"])
            offset = result.get("next_page_offset")
            if offset is None or not points:
                break
        return ids

    def _query_ids(self, collection: str, limit: int, offset: int = 0) -> list[int]:
        body: dict[str, Any] = {
            "query": [0.1] * self.dimension,
            "limit": limit,
            "with_payload": False,
            "with_vector": False,
        }
        if offset:
            body["offset"] = offset
        answer = self.client.post(f"{_collection_path(collection)}/points/query", body)
        result = answer.get("result")
        points = result.get("points") if isinstance(result, dict) else None
        if not isinstance(points, list):
            return []
        return [point["id"] for point in points if isinstance(point, dict) and isinstance(point.get("id"), int)]

    def run_variant(self, variant: MatrixVariant, keep: bool = False) -> dict:
        collection = self._collection(variant)
        self._create(collection)
        rows = build_rows(variant, self.dimension)
        batch_size = max(1, len(rows) // variant.batches) if rows else 1
        try:
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                if not batch:
                    continue
                points = [
                    {
                        "id": row["id"],
                        "vector": row["embedding"],
                        "payload": {
                            "doc_id": row["doc_id"],
                            "price": row["price"],
                            "category": row["category"],
                            "nullable_price": row["nullable_price"],
                        },
                    }
                    for row in batch
                ]
                self.client.put(
                    f"{_collection_path(collection)}/points",
                    {"points": points},
                    query={"wait": "true"},
                )

            expected = {row["id"] for row in rows}
            count = self._count(collection)
            ids = self._ids(collection)
            limit_one = len(self._query_ids(collection, 1))
            offset = len(self._query_ids(collection, 1, len(expected)))
            filtered_count = self._count(
                collection, {"must": [{"key": "price", "range": {"gte": 0}}]}
            )
            null_count = self._count(
                collection, {"must": [{"is_null": {"key": "nullable_price"}}]}
            )
            expected_null = sum(row["nullable_price"] is None for row in rows)
            searched = self._query_ids(collection, min(3, len(expected)) if expected else 1)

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
                self._drop(collection)
