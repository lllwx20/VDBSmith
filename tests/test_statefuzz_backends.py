"""Backend-neutral statefuzz: a fake in-memory backend and Qdrant's vector normalization."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from vdbsmith.qdrant_setup import QdrantSetupConfig
from vdbsmith.qdrant_statefuzz import QdrantStateBackend
from vdbsmith.statefuzz import StateFuzzer, StateRecord


class FakeBackend:
    """A minimal backend implementing the statefuzz contract in memory."""

    def __init__(self):
        self.config = SimpleNamespace(
            collection="demo",
            vector_fields=[SimpleNamespace(dimension=2, metric="COSINE")],
        )
        self.rows: dict[int, dict] = {}

    def reset(self, settle_seconds: float) -> None:
        self.rows.clear()

    def ensure_loaded(self, settle_seconds: float) -> None:
        pass

    def _row(self, record: StateRecord) -> dict:
        return {
            "id": record.id,
            "embedding": list(record.vector),
            "doc_id": record.doc_id,
            "price": record.price,
            "category": record.category,
        }

    def all_rows(self, fields, limit: int = 16384) -> list[dict]:
        return [dict(row) for row in self.rows.values()][:limit]

    def rows_by_ids(self, ids, fields) -> list[dict]:
        return [dict(self.rows[row_id]) for row_id in ids if row_id in self.rows]

    def all_ids(self, limit: int = 16384) -> set[int]:
        return set(self.rows)

    def count(self) -> int:
        return len(self.rows)

    def stats_count(self) -> int:
        return len(self.rows)

    def search(self, vector, ids, limit: int) -> list[int]:
        return [row_id for row_id in ids if row_id in self.rows][:limit]

    def insert(self, records: list[StateRecord]) -> None:
        for record in records:
            self.rows[record.id] = self._row(record)

    def delete(self, ids: list[int]) -> None:
        for row_id in ids:
            self.rows.pop(row_id, None)

    def upsert(self, record: StateRecord) -> None:
        self.rows[record.id] = self._row(record)

    def stored_vector(self, vector) -> tuple[float, ...]:
        return tuple(float(value) for value in vector)

    def compact(self, settle_seconds: float) -> dict:
        return {"op": "compact"}

    def reload(self, settle_seconds: float) -> dict:
        return {"op": "reload"}


class FakeBackendTests(unittest.TestCase):
    def test_the_generic_loop_runs_against_an_in_memory_backend(self):
        backend = FakeBackend()
        fuzzer = StateFuzzer(backend, seed=3, operations=8, settle_seconds=0.0)
        result = fuzzer.run()
        self.assertEqual(result["operations"], 8)
        self.assertGreater(result["checks"], 0)
        self.assertEqual(result["alive"], len(backend.rows))


class QdrantStateBackendTests(unittest.TestCase):
    def test_cosine_vectors_are_normalized_for_the_ledger(self):
        config = QdrantSetupConfig.from_dict(
            {
                "connection": {"uri": "http://127.0.0.1:6333", "token": ""},
                "dataset": {
                    "collection": "state_probe",
                    "primary_field": "id",
                    "named_vectors": True,
                    "vector_fields": [{"name": "embedding", "dimension": 2, "metric": "COSINE"}],
                    "row_count": 1,
                    "batch_size": 1,
                    "seed": 1,
                    "scalar_fields": {"doc_id": "int", "price": "int", "category": "string"},
                    "group_field": {"name": "doc_id", "groups": 1},
                },
            }
        )
        vector = QdrantStateBackend(config).stored_vector((3.0, 4.0))
        self.assertAlmostEqual(vector[0], 0.6)
        self.assertAlmostEqual(vector[1], 0.8)


if __name__ == "__main__":
    unittest.main()
