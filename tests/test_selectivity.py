"""Unit tests for the selectivity-band probes."""

from __future__ import annotations

import unittest

from support import make_state

from vdbsmith.adapters.milvus import MILVUS_VOCABULARY
from vdbsmith.models import Filter, InSet, IsNull, Phase, QueryKind, QuerySpec
from vdbsmith.selectivity import (
    SELECTIVITY_BANDS,
    _selectivity_case,
    apply_random_selectivity,
)
from vdbsmith.state import ColumnProfile


def state():
    return make_state(
        columns={
            "year": ColumnProfile(
                field="year",
                values=(1, 2, 3, 4),
                minimum=1,
                maximum=4,
                distinct=4,
                sampled=50,
                counts={1: 1, 2: 2, 3: 3, 4: 44},
            ),
            "category": ColumnProfile(
                field="category",
                values=("a", "b", "c"),
                distinct=3,
                sampled=50,
                counts={"a": 10, "b": 20, "c": 20},
            ),
        }
    )


def query(**overrides) -> QuerySpec:
    values = {
        "query_id": "q-sel",
        "kind": QueryKind.VECTOR,
        "phase": Phase.RANDOM,
        "collection": "demo",
        "vector_field": "embedding",
        "vector": [0.1, 0.2],
        "limit": 5,
        "metric": "COSINE",
        "search_params": {},
    }
    values.update(overrides)
    return QuerySpec(**values)


class SelectivityCaseTests(unittest.TestCase):
    def test_zero_is_an_empty_in_list(self):
        predicate = _selectivity_case("zero", state().columns["year"], "int")
        self.assertEqual(predicate, InSet("year", ()))

    def test_one_prefers_a_value_with_observed_count_one(self):
        predicate = _selectivity_case("one", state().columns["year"], "int")
        self.assertEqual(predicate, Filter("year", "==", 1))

    def test_all_uses_the_whole_value_set_when_it_is_small(self):
        predicate = _selectivity_case("all", state().columns["category"], "string")
        self.assertEqual(predicate, InSet("category", ("a", "b", "c")))

    def test_half_uses_an_ordered_threshold_for_high_cardinality(self):
        profile = ColumnProfile(
            field="doc_id",
            values=tuple(range(100)),
            minimum=0,
            maximum=99,
            distinct=100,
            sampled=100,
            counts={index: 1 for index in range(100)},
        )
        predicate = _selectivity_case("half", profile, "int")
        self.assertEqual(predicate, Filter("doc_id", "<=", 49))

    def test_half_returns_none_for_a_high_cardinality_string(self):
        profile = ColumnProfile(
            field="name",
            values=tuple(str(index) for index in range(100)),
            distinct=100,
            sampled=100,
            counts={str(index): 1 for index in range(100)},
        )
        self.assertIsNone(_selectivity_case("half", profile, "string"))

    def test_all_on_a_high_cardinality_field_is_not_null(self):
        profile = ColumnProfile(
            field="doc_id",
            values=tuple(range(100)),
            distinct=100,
            sampled=100,
            counts={index: 1 for index in range(100)},
        )
        self.assertEqual(_selectivity_case("all", profile, "int"), IsNull("doc_id", negated=True))


class CountingRng:
    def __init__(self):
        self.random_calls = 0
        self.shuffle_calls = 0

    def random(self):
        self.random_calls += 1
        return 0.0

    def shuffle(self, values):
        self.shuffle_calls += 1
        values.reverse()


class ApplySelectivityTests(unittest.TestCase):
    def test_rate_zero_consumes_no_rng(self):
        rng = CountingRng()
        self.assertIsNone(apply_random_selectivity(query(), state(), MILVUS_VOCABULARY, rng, 0.0))
        self.assertEqual((rng.random_calls, rng.shuffle_calls), (0, 0))

    def test_rate_one_attaches_a_band_and_a_filter(self):
        mutated = apply_random_selectivity(query(), state(), MILVUS_VOCABULARY, CountingRng(), 1.0)
        self.assertIsNotNone(mutated)
        self.assertIn(mutated.selectivity, SELECTIVITY_BANDS)
        self.assertIsNotNone(mutated.filter)
        self.assertIsNone(mutated.filter_template)

    def test_a_plain_vector_becomes_filtered(self):
        mutated = apply_random_selectivity(query(), state(), MILVUS_VOCABULARY, CountingRng(), 1.0)
        self.assertEqual(mutated.kind, QueryKind.FILTERED_VECTOR)

    def test_analyzer_and_hybrid_are_not_eligible(self):
        for kind in (QueryKind.ANALYZER, QueryKind.HYBRID):
            with self.subTest(kind=kind):
                self.assertIsNone(
                    apply_random_selectivity(
                        query(kind=kind), state(), MILVUS_VOCABULARY, CountingRng(), 1.0
                    )
                )

    def test_no_profiled_column_leaves_the_query_unchanged(self):
        self.assertIsNone(
            apply_random_selectivity(
                query(), make_state(), MILVUS_VOCABULARY, CountingRng(), 1.0
            )
        )


if __name__ == "__main__":
    unittest.main()
