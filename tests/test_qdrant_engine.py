"""End-to-end engine smoke test against a fake Qdrant wire.

The fake answers only what the per-response checks need: a page of descending scores whose length
is the requested page (capped by the collection size), one block per batch search, and a hybrid
page. Filter fields are deliberately not projected, which makes the filter check stay silent --
the point of this test is that the Qdrant vocabulary, adapter, executor-facing result shape and
engine all compose without false positives, not that the fake implements Qdrant.
"""

from __future__ import annotations

import json
import unittest

from vdbsmith.adapters.qdrant import QDRANT_VOCABULARY, QdrantAdapter
from vdbsmith.engine import FuzzEngine
from vdbsmith.executor import ExecutionResult
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import Phase
from vdbsmith.state import StateProfile


class FakeQdrantExecutor:
    def __init__(self, row_count: int):
        self.row_count = row_count
        self.requests = 0

    @staticmethod
    def _points(count: int) -> list[dict]:
        # Descending scores keep the ordering check happy; no payload keeps the filter check
        # silent (it needs the projection to evaluate the predicate).
        return [
            {"id": index, "version": 1, "score": 1.0 - index * 0.01}
            for index in range(count)
        ]

    def execute(self, request) -> ExecutionResult:
        self.requests += 1
        body = request.body or {}
        if "searches" in body:
            blocks = []
            for search in body["searches"]:
                limit = int(search.get("limit", 10))
                blocks.append(self._points(min(max(0, limit), self.row_count)))
            payload = {"result": blocks, "status": "ok"}
        elif "key" in body and "limit" in body:
            # Direct facet: descending counts over a small value domain.
            limit = int(body.get("limit", 10))
            hits = [
                {"value": value, "count": self.row_count - value}
                for value in range(min(max(0, limit), self.row_count))
            ]
            payload = {"result": {"hits": hits}, "status": "ok"}
        elif "prefetch" in body:
            limit = body.get("limit")
            if not isinstance(limit, int) or limit <= 0:
                limit = 10
            payload = {"result": {"points": self._points(min(limit, self.row_count))}, "status": "ok"}
        elif "query" in body:
            limit = int(body.get("limit", 10))
            payload = {
                "result": {"points": self._points(min(max(0, limit), self.row_count))},
                "status": "ok",
            }
        else:
            limit = int(body.get("limit", 10))
            count = min(max(0, limit), self.row_count)
            points = [{"id": index, "version": 1} for index in range(count)]
            payload = {"result": {"points": points}, "status": "ok"}
        text = json.dumps(payload)
        return ExecutionResult(
            status=200,
            elapsed_ms=1.0,
            response_bytes=len(text),
            body=text,
            vdb_code=0,
        )


class QdrantEngineTests(unittest.TestCase):
    def setUp(self):
        self.state = StateProfile(
            collection="demo",
            vector_fields={"embedding": 8, "image_dense": 4},
            metric="COSINE",
            vector_metrics={"embedding": "COSINE", "image_dense": "DOT"},
            scalar_fields={"year": "int", "category": "string", "active": "bool"},
            output_fields=("year", "category", "active"),
            row_count=50,
        )
        self.generator = QueryGenerator(
            self.state,
            seed=11,
            vocabulary=QDRANT_VOCABULARY,
            scalar_query_rate=0.3,
            hybrid_rate=0.25,
            search_chaos_rate=0.2,
            literal_chaos_rate=0.2,
            selectivity_rate=0.2,
        )

    def test_a_random_mixed_run_has_no_serialization_or_oracle_failures(self):
        executor = FakeQdrantExecutor(row_count=self.state.row_count)
        engine = FuzzEngine(
            self.generator,
            QdrantAdapter(),
            executor,
            oracle_rate=0.0,
            scheduling_enabled=False,
        )
        outcomes = engine.run(120, Phase.RANDOM)
        self.assertEqual(len(outcomes), 120)
        self.assertEqual(executor.requests, 120)
        for outcome in outcomes:
            with self.subTest(query=outcome["query"]["query_id"]):
                self.assertIsNone(outcome["adapter_error"])
                self.assertFalse(outcome.get("bug_class"))
                self.assertEqual(outcome["result"]["status"], 200)
                self.assertTrue(outcome["result"]["body"])
                if outcome.get("oracle"):
                    self.assertEqual(outcome["oracle"]["violations"], [])
        kinds = {outcome["query"]["kind"] for outcome in outcomes}
        self.assertEqual(kinds, {"vector", "filtered_vector", "query", "hybrid"})
        # Coverage reporting: every successful non-empty page reached check_response, and nothing
        # was silently skipped (no negative probes in this run).
        self.assertEqual(engine.response_checks, 120)
        self.assertEqual(dict(engine.check_skips), {})

    def test_a_facet_only_run_reaches_the_facet_oracle(self):
        generator = QueryGenerator(
            self.state,
            seed=11,
            vocabulary=QDRANT_VOCABULARY,
            facet_rate=1.0,
            scalar_query_rate=0.0,
        )
        executor = FakeQdrantExecutor(row_count=self.state.row_count)
        engine = FuzzEngine(
            generator,
            QdrantAdapter(),
            executor,
            oracle_rate=1.0,
            scheduling_enabled=False,
        )
        outcomes = engine.run(20, Phase.RANDOM)
        self.assertEqual(len(outcomes), 20)
        self.assertTrue(all(outcome["query"]["kind"] == "facet" for outcome in outcomes))
        self.assertTrue(all(outcome.get("adapter_error") is None for outcome in outcomes))
        self.assertEqual(engine.response_checks, 20)
        self.assertEqual(dict(engine.check_skips), {})
        self.assertTrue(
            all("facet_repeatability" in (outcome.get("oracle") or {}).get("checked", []) for outcome in outcomes)
        )


if __name__ == "__main__":
    unittest.main()
