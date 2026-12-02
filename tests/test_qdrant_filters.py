"""Qdrant rendering of the generator's JSON/array RawFilter subset."""

from __future__ import annotations

import unittest

from vdbsmith.adapters.qdrant import QdrantAdapter, QDRANT_VOCABULARY
from vdbsmith.models import Phase, QueryKind, QuerySpec, RawFilter


def query(expression: str) -> QuerySpec:
    return QuerySpec(
        query_id="q-raw",
        kind=QueryKind.FILTERED_VECTOR,
        phase=Phase.RANDOM,
        collection="demo",
        vector_field="embedding",
        vector=[0.1, 0.2],
        limit=5,
        metric="COSINE",
        filter=RawFilter(expression),
        output_fields=("id",),
    )


class QdrantRawFilterTests(unittest.TestCase):
    def body(self, expression: str) -> dict:
        return QdrantAdapter().serialize(query(expression)).body

    def test_json_and_array_predicates_are_structured(self) -> None:
        body = self.body(
            'meta["color"] == "red" && array_contains(tags, "a") && '
            "array_length(tags) >= 1 && tags[0] == \"a\""
        )
        must = body["filter"]["must"]
        self.assertEqual(must[0], {"key": "meta.color", "match": {"value": "red"}})
        self.assertEqual(must[1], {"key": "tags", "match": {"value": "a"}})
        self.assertEqual(must[2], {"key": "tags", "values_count": {"gte": 1}})
        self.assertEqual(must[3], {"key": "tags[0]", "match": {"value": "a"}})

    def test_null_and_negation_are_lifted_to_must_not(self) -> None:
        body = self.body('meta is not null && meta["n"] != 3')
        self.assertEqual(body["filter"].get("must", []), [])
        self.assertEqual(
            body["filter"]["must_not"],
            [{"is_null": {"key": "meta"}}, {"key": "meta.n", "match": {"value": 3}}],
        )

    def test_json_range_and_array_length_exact(self) -> None:
        body = self.body('meta["n"] >= 0 && array_length(tags) == 2')
        must = body["filter"]["must"]
        self.assertEqual(must[0], {"key": "meta.n", "range": {"gte": 0}})
        self.assertEqual(
            must[1], {"key": "tags", "values_count": {"gte": 2, "lte": 2}}
        )

    def test_object_array_conditions_are_grouped_into_nested(self) -> None:
        body = self.body('items[].kind == "a" && items[].n >= 3')
        nested = body["filter"]["must"][0]["nested"]
        self.assertEqual(nested["key"], "items")
        self.assertEqual(
            nested["filter"]["must"],
            [
                {"key": "kind", "match": {"value": "a"}},
                {"key": "n", "range": {"gte": 3}},
            ],
        )

    def test_the_capability_is_declared(self) -> None:
        self.assertTrue(QDRANT_VOCABULARY.supports_json_array_filter)


if __name__ == "__main__":
    unittest.main()
