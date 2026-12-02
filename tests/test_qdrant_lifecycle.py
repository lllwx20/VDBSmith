"""Qdrant's management-plane subset: the lifecycle drawer's capability contract and wire body."""

from __future__ import annotations

import random
import unittest

from vdbsmith.adapters.qdrant import QDRANT_VOCABULARY, QdrantAdapter
from vdbsmith.executor import ExecutionResult
from vdbsmith.models import OpKind, Phase, QueryKind, QuerySpec
from vdbsmith.oracles import Observation, check_lifecycle_response
from vdbsmith.randomgen import LifecycleDrawer
from vdbsmith.state import StateProfile


def state() -> StateProfile:
    return StateProfile(
        collection="demo",
        vector_fields={"embedding": 4, "image_dense": 2},
        metric="COSINE",
        scalar_fields={"doc_id": "int", "price": "int", "category": "string"},
        row_count=10,
    )


def lifecycle(operation: str, args: tuple[tuple[str, object], ...] = ()) -> QuerySpec:
    return QuerySpec(
        query_id="q-life",
        kind=QueryKind.LIFECYCLE,
        phase=Phase.RANDOM,
        collection="probe",
        vector_field="",
        vector=[],
        limit=0,
        metric="",
        op=operation,
        op_args=args,
    )


class QdrantLifecycleTests(unittest.TestCase):
    def test_the_vocabulary_declares_only_the_qdrant_management_subset(self) -> None:
        spec = QDRANT_VOCABULARY.lifecycle
        self.assertIsNotNone(spec)
        self.assertIn(OpKind.CREATE_COLLECTION.value, spec.ops)
        self.assertIn(OpKind.INSERT.value, spec.ops)
        self.assertIn(OpKind.HAS_COLLECTION.value, spec.ops)
        self.assertNotIn(OpKind.FLUSH.value, spec.ops)
        self.assertNotIn(OpKind.LOAD.value, spec.ops)
        self.assertFalse(spec.supports_flush)
        self.assertFalse(spec.supports_load)
        self.assertEqual(spec.response_key, "result")
        self.assertEqual(spec.has_key, "exists")

    def test_create_renders_named_vectors(self) -> None:
        query = lifecycle(
            OpKind.CREATE_COLLECTION.value,
            (("schema", {
                "fields": [
                    {"fieldName": "embedding", "dataType": "FloatVector",
                     "elementTypeParams": {"dim": "4"}},
                    {"fieldName": "image_dense", "dataType": "FloatVector",
                     "elementTypeParams": {"dim": "2"}},
                ]
            }),),
        )
        request = QdrantAdapter().serialize(query)
        self.assertEqual(request.method, "PUT")
        self.assertEqual(request.path, "/collections/probe")
        self.assertEqual(
            request.body,
            {"vectors": {
                "embedding": {"size": 4, "distance": "Cosine"},
                "image_dense": {"size": 2, "distance": "Cosine"},
            }},
        )

    def test_insert_renders_points_with_named_vectors(self) -> None:
        row = {
            "id": 3,
            "embedding": [0.1, 0.2, 0.3, 0.4],
            "image_dense": [0.5, 0.6],
            "doc_id": 7,
            "price": 11,
            "category": "state-2",
        }
        request = QdrantAdapter().serialize(
            lifecycle(OpKind.INSERT.value, (("data", [row]),))
        )
        self.assertEqual(request.method, "PUT")
        self.assertEqual(request.path, "/collections/probe/points?wait=true")
        point = request.body["points"][0]
        self.assertEqual(point["id"], 3)
        self.assertEqual(point["vector"]["embedding"], row["embedding"])
        self.assertEqual(point["payload"], {"doc_id": 7, "price": 11, "category": "state-2"})

    def test_delete_parses_the_id_filter(self) -> None:
        request = QdrantAdapter().serialize(
            lifecycle(OpKind.DELETE.value, (("filter", "id in [3, 8]"),))
        )
        self.assertEqual(request.path, "/collections/probe/points/delete?wait=true")
        self.assertEqual(request.body, {"points": [3, 8]})

    def test_has_response_uses_the_declared_exists_key(self) -> None:
        adapter = QdrantAdapter()
        query = lifecycle(OpKind.HAS_COLLECTION.value)
        good = ExecutionResult(
            status=200,
            elapsed_ms=1.0,
            response_bytes=1,
            body='{"result":{"exists":true},"status":"ok"}',
            vdb_code=0,
        )
        observation = Observation(
            query=query,
            vocabulary=QDRANT_VOCABULARY,
            payload=adapter.lifecycle_payload(good),
        )
        self.assertEqual(check_lifecycle_response(observation), [])
        bad = ExecutionResult(
            status=200,
            elapsed_ms=1.0,
            response_bytes=1,
            body='{"result":{"exists":"yes"},"status":"ok"}',
            vdb_code=0,
        )
        observation = Observation(
            query=query,
            vocabulary=QDRANT_VOCABULARY,
            payload=adapter.lifecycle_payload(bad),
        )
        self.assertTrue(check_lifecycle_response(observation))

    def test_drawer_serializes_every_drawn_step(self) -> None:
        spec = QDRANT_VOCABULARY.lifecycle
        drawer = LifecycleDrawer(state(), QDRANT_VOCABULARY, random.Random(4))
        seen: set[str] = set()
        for _ in range(30):
            query = drawer.draw()
            if query is None:
                break
            seen.add(query.op)
            QdrantAdapter().serialize(query)
            drawer.confirm(True)
        self.assertIn(OpKind.CREATE_COLLECTION.value, seen)
        self.assertIn(OpKind.INSERT.value, seen)
        self.assertIn(OpKind.DROP_COLLECTION.value, seen)
        self.assertTrue(seen <= spec.ops)


if __name__ == "__main__":
    unittest.main()
