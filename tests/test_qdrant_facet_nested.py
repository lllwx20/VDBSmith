"""Nested JSON and UUID facet keys on Qdrant."""

from __future__ import annotations

import unittest

from vdbsmith.adapters.qdrant import QDRANT_VOCABULARY, QdrantAdapter
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import FacetRequest, Filter, Phase, QueryKind, QuerySpec
from vdbsmith.oracles import (
    Observation,
    check_facet_bucket_counts,
    check_facet_response,
)
from vdbsmith.state import ColumnProfile, StateProfile


def state() -> StateProfile:
    return StateProfile(
        collection="demo",
        vector_fields={"embedding": 4},
        metric="COSINE",
        scalar_fields={"doc_id": "int"},
        json_fields=("meta",),
        json_paths={"meta.color": "string", "meta.n": "int"},
        uuid_fields=("owner_uuid",),
        row_count=10,
        columns={
            "meta.color": ColumnProfile(
                field="meta.color", values=("red", "blue"), distinct=2, sampled=10,
                counts={"red": 6, "blue": 4},
            ),
            "owner_uuid": ColumnProfile(
                field="owner_uuid", values=("u1", "u2"), distinct=2, sampled=10,
                counts={"u1": 6, "u2": 4},
            ),
        },
    )


class NestedFacetGeneratorTests(unittest.TestCase):
    def test_generator_draws_nested_and_uuid_keys(self):
        generator = QueryGenerator(
            state(),
            seed=9,
            vocabulary=QDRANT_VOCABULARY,
            facet_rate=1.0,
            facet_filter_rate=0.0,
            scalar_query_rate=0.0,
            json_array_rate=1.0,
        )
        queries = list(generator.generate(60, Phase.RANDOM))
        fields = {query.facet.field for query in queries if query.facet}
        self.assertTrue(fields & {"meta.color", "meta.n", "owner_uuid"})
        for query in queries:
            self.assertIsNone(query.filter)
            QdrantAdapter().serialize(query)

    def test_qdrant_declares_json_array_filters(self):
        self.assertTrue(QDRANT_VOCABULARY.supports_json_array_filter)


class NestedFacetOracleTests(unittest.TestCase):
    def _observation(self, field: str, hits: list[dict]) -> Observation:
        profile = state().columns[field]
        query = QuerySpec(
            query_id="q-nested",
            kind=QueryKind.FACET,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="",
            vector=[],
            limit=10,
            metric="",
            facet=FacetRequest(field),
        )
        return Observation(
            query=query,
            vocabulary=QDRANT_VOCABULARY,
            collection_rows=10,
            columns={field: profile},
            payload={"result": {"hits": hits}},
        )

    def test_nested_path_counts_are_exact(self):
        obs = self._observation("meta.color", [
            {"value": "red", "count": 6},
            {"value": "blue", "count": 4},
        ])
        self.assertEqual(check_facet_response(obs), [])

    def test_uuid_bucket_counts_are_exact(self):
        obs = self._observation("owner_uuid", [
            {"value": "u1", "count": 6},
            {"value": "u2", "count": 4},
        ])
        self.assertEqual(check_facet_response(obs), [])

    def test_per_bucket_points_count_is_checked(self):
        obs = self._observation("meta.color", [
            {"value": "red", "count": 6},
            {"value": "blue", "count": 4},
        ])
        self.assertEqual(
            check_facet_bucket_counts(obs, {"red": 6, "blue": 4}), []
        )
        self.assertTrue(
            check_facet_bucket_counts(obs, {"red": 6, "blue": 5})
        )


class BucketCountRequestTests(unittest.TestCase):
    def test_the_bucket_count_adds_the_original_filter_and_value_match(self):
        query = QuerySpec(
            query_id="q-bucket",
            kind=QueryKind.FACET,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="",
            vector=[],
            limit=10,
            metric="",
            filter=Filter("doc_id", "gt", 5),
            facet=FacetRequest("meta.color"),
        )
        request = QdrantAdapter().facet_bucket_count_request(query, "red")
        self.assertIsNotNone(request)
        self.assertEqual(request.path, "/collections/demo/points/count")
        must = request.body["filter"]["must"]
        self.assertEqual(must[-1], {"key": "meta.color", "match": {"value": "red"}})
        self.assertIn({"key": "doc_id", "range": {"gt": 5}}, must)


if __name__ == "__main__":
    unittest.main()
