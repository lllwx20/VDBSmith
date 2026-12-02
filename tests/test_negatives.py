"""Unit tests for the structure-aware negative probes."""

from __future__ import annotations

import unittest
from dataclasses import replace

from support import make_state

from vdbsmith.adapters.milvus import MILVUS_VOCABULARY
from vdbsmith.models import Filter, Phase, QueryKind, QuerySpec
from vdbsmith.negatives import NEGATIVE_CASES, apply_random_negative


def case(name: str):
    for item in NEGATIVE_CASES:
        if item.name == name:
            return item
    raise AssertionError(f"unknown case {name}")


def search_query(**overrides) -> QuerySpec:
    values = {
        "query_id": "q-neg",
        "kind": QueryKind.FILTERED_VECTOR,
        "phase": Phase.RANDOM,
        "collection": "demo",
        "vector_field": "embedding",
        "vector": [0.1, 0.2],
        "limit": 5,
        "metric": "COSINE",
        "filter": Filter("year", ">", 1),
        "search_params": {},
        "output_fields": ("year",),
    }
    values.update(overrides)
    return QuerySpec(**values)


class NegativeCaseTests(unittest.TestCase):
    def setUp(self):
        self.state = make_state()

    def test_topk_cases_move_the_bound_to_a_rejected_value(self):
        self.assertEqual(case("topk_zero").apply(search_query(), self.state, MILVUS_VOCABULARY).limit, 0)
        self.assertEqual(case("topk_over").apply(search_query(), self.state, MILVUS_VOCABULARY).limit, 16385)
        self.assertEqual(case("topk_negative").apply(search_query(), self.state, MILVUS_VOCABULARY).limit, -1)

    def test_group_size_cases_use_the_measured_bound(self):
        zero = case("group_size_zero").apply(search_query(), self.state, MILVUS_VOCABULARY)
        self.assertEqual((zero.group_by, zero.group_size), ("year", 0))
        over = case("group_size_over").apply(search_query(), self.state, MILVUS_VOCABULARY)
        self.assertEqual(over.group_size, MILVUS_VOCABULARY.group_by.group_size_max + 1)

    def test_group_with_range_keeps_a_valid_range_pair(self):
        mutated = case("group_with_range").apply(search_query(), self.state, MILVUS_VOCABULARY)
        self.assertEqual(mutated.group_by, "year")
        self.assertEqual(mutated.search_params["radius"], 1.0)
        self.assertEqual(mutated.search_params["range_filter"], 2.0)

    def test_range_reversed_is_only_built_on_an_unfiltered_search(self):
        unfiltered = search_query(filter=None)
        self.assertIsNotNone(case("range_reversed").apply(unfiltered, self.state, MILVUS_VOCABULARY))
        self.assertIsNone(case("range_reversed").apply(search_query(), self.state, MILVUS_VOCABULARY))

    def test_filter_mutations_drop_a_stale_template(self):
        template = object()
        for name in ("filter_type_mismatch", "unknown_filter_field"):
            with self.subTest(name=name):
                mutated = case(name).apply(
                    search_query(filter_template=template), self.state, MILVUS_VOCABULARY
                )
                self.assertIsNone(mutated.filter_template)

    def test_an_ordered_scalar_query_skips_the_negative_limit_case(self):
        query = search_query(
            kind=QueryKind.QUERY,
            vector=[],
            limit=5,
            order_by=(),
        )
        self.assertIsNotNone(case("topk_negative").apply(query, self.state, MILVUS_VOCABULARY))
        ordered = replace(query, order_by=(object(),))
        self.assertIsNone(case("topk_negative").apply(ordered, self.state, MILVUS_VOCABULARY))

    def test_analyzer_cases_target_the_analyzer_kind(self):
        analyzer = QuerySpec(
            query_id="q-a",
            kind=QueryKind.ANALYZER,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            analyzer_texts=("wireless",),
            analyzer_field="text",
        )
        bad_json = case("analyzer_bad_json").apply(analyzer, self.state, MILVUS_VOCABULARY)
        self.assertEqual(bad_json.analyzer_params, '{"type":')
        self.assertIsNone(bad_json.analyzer_field)
        unknown = case("analyzer_unknown_field").apply(analyzer, self.state, MILVUS_VOCABULARY)
        self.assertEqual(unknown.analyzer_field, "__no_such_field__")

    def test_a_search_gets_a_measured_expected_code_set(self):
        mutated = case("unknown_filter_field").apply(search_query(), self.state, MILVUS_VOCABULARY)
        self.assertEqual(mutated.filter.field, "__no_such_field__")

    def test_topk_case_does_not_apply_to_an_analyzer_request(self):
        analyzer = QuerySpec(
            query_id="q-a",
            kind=QueryKind.ANALYZER,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            analyzer_texts=("wireless",),
        )
        self.assertIsNone(case("topk_zero").apply(analyzer, self.state, MILVUS_VOCABULARY))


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


class ApplyNegativeTests(unittest.TestCase):
    def test_rate_zero_consumes_no_rng(self):
        rng = CountingRng()
        query = search_query()
        self.assertIsNone(
            apply_random_negative(query, make_state(), MILVUS_VOCABULARY, rng, 0.0)
        )
        self.assertEqual((rng.random_calls, rng.shuffle_calls), (0, 0))

    def test_rate_one_attaches_the_case_name_and_codes(self):
        rng = CountingRng()
        mutated = apply_random_negative(
            search_query(), make_state(), MILVUS_VOCABULARY, rng, 1.0
        )
        self.assertIsNotNone(mutated)
        self.assertIn(mutated.negative, {item.name for item in NEGATIVE_CASES})
        self.assertTrue(mutated.expected_codes)
        self.assertEqual(rng.random_calls, 1)

    def test_a_query_that_cannot_be_mutated_stays_valid(self):
        hybrid = search_query(kind=QueryKind.HYBRID, sub_requests=(), rerank=None)
        rng = CountingRng()
        self.assertIsNone(
            apply_random_negative(hybrid, make_state(), MILVUS_VOCABULARY, rng, 1.0)
        )

    def test_an_already_negative_query_is_not_mutated_again(self):
        query = replace(
            search_query(), negative="topk_zero", expected_codes=(1100,)
        )
        rng = CountingRng()
        self.assertIsNone(
            apply_random_negative(query, make_state(), MILVUS_VOCABULARY, rng, 1.0)
        )


if __name__ == "__main__":
    unittest.main()
