"""Array/null facet profiles: exact element counts and null-aware completeness."""

from __future__ import annotations

import unittest

from vdbsmith.adapters.qdrant import QDRANT_VOCABULARY, QdrantAdapter
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import Phase
from vdbsmith.qdrant_setup import QdrantSetupConfig
from vdbsmith.state import ColumnProfile, StateProfile, summarize_columns

def state(**overrides) -> StateProfile:
    values = {
        "collection": "demo",
        "vector_fields": {"embedding": 4},
        "metric": "COSINE",
        "scalar_fields": {"doc_id": "int", "note": "string"},
        "array_fields": {"tags": "string", "nums": "int"},
        "row_count": 10,
    }
    values.update(overrides)
    return StateProfile(**values)


class ArrayProfileTests(unittest.TestCase):
    def test_array_counts_are_element_multisets_and_nulls_are_separate(self):
        profiles = summarize_columns(
            ["tags"],
            [
                {"tags": ["a", "b"]},
                {"tags": ["b"]},
                {"tags": None},
                {"tags": []},
            ],
            array_fields={"tags": "string"},
        )
        profile = profiles["tags"]
        self.assertTrue(profile.array)
        self.assertEqual(profile.counts, {"a": 1, "b": 2})
        self.assertEqual(profile.nulls, 1)
        self.assertEqual(profile.sampled, 4)

class ArrayFacetGeneratorTests(unittest.TestCase):
    def test_generator_draws_array_facet_fields_without_scalar_filters(self):
        columns = {
            "tags": ColumnProfile(
                field="tags",
                values=("a", "b"),
                distinct=2,
                sampled=10,
                counts={"a": 10, "b": 10},
                array=True,
            )
        }
        generator = QueryGenerator(
            state(columns=columns),
            seed=5,
            vocabulary=QDRANT_VOCABULARY,
            facet_rate=1.0,
            facet_filter_rate=0.0,
            scalar_query_rate=0.0,
        )
        queries = list(generator.generate(30, Phase.RANDOM))
        self.assertTrue(any(query.facet and query.facet.field in {"tags", "nums"} for query in queries))
        for query in queries:
            if query.facet and query.facet.field in {"tags", "nums"}:
                self.assertIsNone(query.filter)
                QdrantAdapter().serialize(query)


class QdrantArrayConfigTests(unittest.TestCase):
    def test_array_fields_are_accepted_and_kept(self):
        config = QdrantSetupConfig.from_dict(
            {
                "connection": {"uri": "http://127.0.0.1:6333"},
                "dataset": {
                    "collection": "array_probe",
                    "primary_field": "id",
                    "vector_fields": [{"name": "embedding", "dimension": 4}],
                    "scalar_fields": {"doc_id": "int"},
                    "array_fields": {"tags": "string", "nums": "int"},
                    "row_count": 10,
                    "batch_size": 5,
                    "seed": 1,
                },
            }
        )
        self.assertEqual(config.array_fields, {"tags": "string", "nums": "int"})


if __name__ == "__main__":
    unittest.main()
