"""Oracle-path tests for Qdrant observations.

These exercise the generic checks against the facts the Qdrant vocabulary declares: zero-based
RRF ranks, approximate offset pagination, batch blocks of different lengths, and the bounded
"all matching rows" scalar query. They are the guard against reusing Milvus assumptions on Qdrant.
"""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from vdbsmith.adapters.qdrant import QDRANT_VOCABULARY, QdrantAdapter
from vdbsmith.engine import expected_rejection
from vdbsmith.executor import ExecutionResult
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import (
    FacetRequest,
    Filter,
    HybridSubRequest,
    InSet,
    Phase,
    QueryKind,
    QuerySpec,
    RerankSpec,
)
from vdbsmith.negatives import apply_random_negative
from vdbsmith.selectivity import apply_random_selectivity
from vdbsmith.state import ColumnProfile, StateProfile
from vdbsmith.oracles import (
    CHECK_FACET_COUNT,
    CHECK_FACET_LIMIT,
    CHECK_FACET_ORDER,
    CHECK_FACET_REPEAT,
    CHECK_FACET_TOTAL,
    CHECK_HYBRID_SCORE,
    CHECK_OFFSET,
    CHECK_ORDERING,
    CHECK_PREFIX,
    Observation,
    check_batch,
    check_filter,
    check_filter_equivalence,
    check_facet_response,
    check_facet_repeatability,
    check_facet_total_count,
    check_grouping_response,
    check_hybrid,
    check_offset_window,
    check_ordering,
    check_prefix,
    check_response,
    check_row_count,
    check_search_query_subset,
    companion_for,
    filter_equivalence_companion_for,
    grouped_companion_for,
    query_filter_companion_for,
)


def spec(**overrides) -> QuerySpec:
    values = {
        "query_id": "q-test",
        "kind": QueryKind.VECTOR,
        "phase": Phase.RANDOM,
        "collection": "demo",
        "vector_field": "embedding",
        "vector": [0.1, 0.2],
        "limit": 3,
        "metric": "COSINE",
        "output_fields": ("year", "category"),
    }
    values.update(overrides)
    return QuerySpec(**values)


def observation(query: QuerySpec, rows: list[dict], **overrides) -> Observation:
    values = {
        "query": query,
        "rows": rows,
        "collection_rows": 10,
        "vocabulary": QDRANT_VOCABULARY,
    }
    values.update(overrides)
    return Observation(**values)


class QdrantOracleTests(unittest.TestCase):
    def test_descending_similarity_order_is_accepted(self):
        rows = [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}]
        self.assertEqual(check_ordering(observation(spec(), rows)), [])
        wrong = [{"id": 1, "score": 0.8}, {"id": 2, "score": 0.9}]
        self.assertEqual(
            [v.kind for v in check_ordering(observation(spec(), wrong))],
            [CHECK_ORDERING],
        )

    def test_filter_is_evaluated_against_the_flattened_payload(self):
        rows = [
            {"id": 1, "year": 2024, "category": "a", "score": 0.9},
            {"id": 2, "year": 2023, "category": "b", "score": 0.8},
        ]
        query = spec(filter=Filter("year", "ge", 2020))
        self.assertEqual(check_filter(observation(query, rows)), [])

    def test_a_page_is_bounded_by_limit(self):
        rows = [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}]
        self.assertEqual(
            check_row_count(observation(spec(limit=3), rows, collection_rows=2)), []
        )
        self.assertEqual(
            [v.kind for v in check_row_count(observation(spec(limit=1), rows, collection_rows=2))],
            ["row_count"],
        )

    def test_offset_window_is_silent_on_an_approximate_backend(self):
        paged = observation(
            spec(limit=2, offset=2),
            [{"id": 99, "score": 0.5}],
        )
        unpaged = observation(
            spec(limit=4),
            [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}, {"id": 3, "score": 0.7}],
        )
        # The ids do not match the window at all, but Qdrant's HNSW does not promise the
        # relation, so the check must stay silent rather than report a false positive.
        self.assertEqual(check_offset_window(paged, unpaged), [])

    def test_batch_blocks_of_different_lengths_are_accepted(self):
        query = spec(limit=3, extra_vectors=([0.3, 0.4],))
        rows = [
            {"id": 1, "score": 0.9},
            {"id": 2, "score": 0.8},
            {"id": 3, "score": 0.7},
            {"id": 4, "score": 0.6},
        ]
        blocks = [[rows[0]], rows[2:]]
        self.assertEqual(check_batch(observation(query, rows, blocks=blocks)), [])

    def test_hybrid_rrf_scores_are_recomputed_with_zero_based_ranks(self):
        subs = (
            HybridSubRequest("embedding", [0.1, 0.2], 3),
            HybridSubRequest("image", [0.3, 0.4], 3),
        )
        query = spec(
            kind=QueryKind.HYBRID,
            vector=[],
            vector_field="",
            limit=2,
            sub_requests=subs,
            rerank=RerankSpec("rrf", {"k": 2}),
        )
        sub_a = observation(
            spec(kind=QueryKind.VECTOR, limit=3),
            [{"id": 5, "score": 0.9}, {"id": 6, "score": 0.8}, {"id": 7, "score": 0.7}],
        )
        sub_b = observation(
            spec(kind=QueryKind.VECTOR, limit=3),
            [{"id": 6, "score": 0.95}, {"id": 5, "score": 0.85}, {"id": 8, "score": 0.75}],
        )
        # id 5: rank 0 in A, rank 1 in B -> 1/2 + 1/3; id 6: rank 1 in A, rank 0 in B -> same.
        rows = [
            {"id": 5, "score": 1 / 2 + 1 / 3},
            {"id": 6, "score": 1 / 3 + 1 / 2},
        ]
        self.assertEqual(check_hybrid(observation(query, rows), [sub_a, sub_b]), [])
        wrong = [{"id": 5, "score": 0.9}, {"id": 6, "score": 1 / 3 + 1 / 2}]
        self.assertEqual(
            [v.kind for v in check_hybrid(observation(query, wrong), [sub_a, sub_b])],
            [CHECK_HYBRID_SCORE],
        )

    def test_a_truncated_all_rows_companion_silences_the_subset_check(self):
        search = observation(
            spec(kind=QueryKind.FILTERED_VECTOR, filter=Filter("year", "ge", 2020)),
            [{"id": 999, "score": 0.9, "year": 2024}],
            collection_rows=20_000,
        )
        query = observation(
            spec(kind=QueryKind.QUERY, limit=0, filter=Filter("year", "ge", 2020)),
            [{"id": 1, "year": 2024}],
            collection_rows=20_000,
        )
        # The companion asked for 10,000 rows out of 20,000, so the search's 999 is not evidence
        # of a mismatch: the reference set is a prefix, not the whole set.
        self.assertEqual(check_search_query_subset(search, query), [])

    def test_all_rows_companions_are_built_with_the_cap(self):
        query = spec(kind=QueryKind.VECTOR, filter=Filter("year", "ge", 2020))
        companion = query_filter_companion_for(query, QDRANT_VOCABULARY)
        self.assertIsNotNone(companion)
        self.assertEqual(companion.limit, 0)
        equivalent = filter_equivalence_companion_for(query, query.filter, QDRANT_VOCABULARY)
        self.assertIsNotNone(equivalent)
        self.assertEqual(equivalent.limit, 0)

    def test_a_truncated_filter_equivalence_comparison_is_silent(self):
        query = spec(kind=QueryKind.QUERY, limit=0, filter=Filter("year", "ge", 2020))
        original = observation(query, [{"id": 1, "year": 2024}], collection_rows=20_000)
        variant = observation(query, [{"id": 2, "year": 2024}], collection_rows=20_000)
        self.assertEqual(check_filter_equivalence(original, variant), [])

    def test_selectivity_skips_the_empty_in_band_without_a_measured_form(self):
        state = StateProfile(
            collection="demo",
            vector_fields={"embedding": 2},
            metric="COSINE",
            scalar_fields={"year": "int"},
            row_count=10,
            columns={
                "year": ColumnProfile(
                    field="year",
                    values=(1, 2),
                    minimum=1,
                    maximum=2,
                    distinct=2,
                    sampled=10,
                    counts={1: 5, 2: 5},
                )
            },
        )
        query = spec(kind=QueryKind.FILTERED_VECTOR, phase=Phase.RANDOM)
        for seed in range(50):
            selected = apply_random_selectivity(
                replace(query, query_id=f"q-{seed}"),
                state,
                QDRANT_VOCABULARY,
                random.Random(seed),
                rate=1.0,
            )
            if selected is None:
                continue
            with self.subTest(seed=seed, band=selected.selectivity):
                self.assertNotEqual(selected.selectivity, "zero")
                self.assertFalse(
                    isinstance(selected.filter, InSet) and not selected.filter.values,
                    "an empty in-list would have no Qdrant filter form",
                )

    def test_check_response_passes_a_matching_qdrant_page(self):
        query = spec(filter=Filter("year", "ge", 2020), limit=3)
        rows = [
            {"id": 1, "score": 0.9, "year": 2024, "category": "a"},
            {"id": 2, "score": 0.8, "year": 2023, "category": "b"},
        ]
        self.assertEqual(check_response(observation(query, rows)), [])


class QdrantFacetTests(unittest.TestCase):
    def test_generator_draws_only_supported_facet_queries(self):
        state = StateProfile(
            collection="demo",
            vector_fields={"embedding": 4},
            metric="COSINE",
            scalar_fields={"doc_id": "int", "category": "string", "active": "bool"},
            row_count=100,
            output_fields=("doc_id", "category"),
        )
        generator = QueryGenerator(
            state,
            seed=13,
            vocabulary=QDRANT_VOCABULARY,
            facet_rate=1.0,
            scalar_query_rate=0.0,
        )
        queries = list(generator.generate(30, Phase.RANDOM))
        self.assertEqual({query.kind for query in queries}, {QueryKind.FACET})
        for query in queries:
            with self.subTest(query=query.query_id):
                self.assertIsNotNone(query.facet)
                self.assertIn(query.facet.field, {"doc_id", "category", "active"})
                self.assertTrue(query.facet.exact)
                self.assertGreaterEqual(query.limit, 1)
                self.assertLessEqual(query.limit, 100)
                request = QdrantAdapter().serialize(query)
                self.assertEqual(request.path, "/collections/demo/facet")
                self.assertEqual(request.body["exact"], True)
        with self.assertRaises(ValueError):
            QueryGenerator(
                state,
                vocabulary=QDRANT_VOCABULARY,
                facet_rate=1.5,
            )

    def facet_query(self, limit: int = 3, exact: bool = True) -> QuerySpec:
        return spec(
            kind=QueryKind.FACET,
            vector_field="",
            vector=[],
            metric="",
            limit=limit,
            facet=FacetRequest("doc_id", exact=exact),
        )

    def facet_observation(self, query: QuerySpec, hits: list[dict]) -> Observation:
        profile = ColumnProfile(
            field="doc_id",
            sampled=10,
            counts={1: 5, 2: 3, 3: 2},
        )
        return observation(
            query,
            [],
            collection_rows=10,
            columns={"doc_id": profile},
            payload={"result": {"hits": hits}},
        )

    def test_exact_facet_counts_match_the_profile(self):
        hits = [
            {"value": 1, "count": 5},
            {"value": 2, "count": 3},
            {"value": 3, "count": 2},
        ]
        self.assertEqual(check_facet_response(self.facet_observation(self.facet_query(), hits)), [])

    def test_approximate_facet_keeps_only_structural_checks(self):
        hits = [
            {"value": 1, "count": 4},
            {"value": 2, "count": 4},
        ]
        self.assertEqual(
            check_facet_response(self.facet_observation(self.facet_query(exact=False), hits)),
            [],
        )

    def test_facet_total_count_bounds_the_buckets(self):
        hits = [
            {"value": 1, "count": 5},
            {"value": 2, "count": 3},
            {"value": 3, "count": 2},
        ]
        query = spec(
            kind=QueryKind.FACET,
            vector_field="",
            vector=[],
            metric="",
            limit=10,
            facet=FacetRequest("doc_id"),
            filter=Filter("doc_id", "ge", 1),
        )
        observation_value = self.facet_observation(query, hits)
        self.assertEqual(check_facet_total_count(observation_value, 10), [])
        self.assertEqual(
            [violation.kind for violation in check_facet_total_count(observation_value, 9)],
            [CHECK_FACET_TOTAL],
        )

    def test_facet_repeatability_is_checked(self):
        hits = [
            {"value": 1, "count": 5},
            {"value": 2, "count": 3},
            {"value": 3, "count": 2},
        ]
        left = self.facet_observation(self.facet_query(), hits)
        self.assertEqual(check_facet_repeatability(left, left), [])
        changed = self.facet_observation(self.facet_query(), [{"value": 1, "count": 4}])
        self.assertEqual(
            [violation.kind for violation in check_facet_repeatability(left, changed)],
            [CHECK_FACET_REPEAT],
        )

    def test_facet_count_mismatch_is_reported(self):
        hits = [
            {"value": 1, "count": 4},
            {"value": 2, "count": 3},
            {"value": 3, "count": 2},
        ]
        kinds = [
            violation.kind
            for violation in check_facet_response(self.facet_observation(self.facet_query(), hits))
        ]
        self.assertIn(CHECK_FACET_COUNT, kinds)

    def test_facet_order_and_limit_are_checked(self):
        unordered = [
            {"value": 1, "count": 3},
            {"value": 2, "count": 5},
        ]
        kinds = [
            violation.kind
            for violation in check_facet_response(
                self.facet_observation(self.facet_query(), unordered)
            )
        ]
        self.assertIn(CHECK_FACET_ORDER, kinds)
        too_many = [
            {"value": 1, "count": 5},
            {"value": 2, "count": 3},
            {"value": 3, "count": 2},
        ]
        kinds = [
            violation.kind
            for violation in check_facet_response(
                self.facet_observation(self.facet_query(limit=2), too_many)
            )
        ]
        self.assertIn(CHECK_FACET_LIMIT, kinds)


class QdrantGroupingTests(unittest.TestCase):
    def test_group_shape_is_checked_on_the_flattened_rows(self):
        query = spec(
            kind=QueryKind.VECTOR,
            group_by="doc_id",
            group_size=2,
            strict_group_size=False,
            limit=2,
        )
        rows = [
            {"id": 1, "doc_id": 7, "score": 0.9},
            {"id": 2, "doc_id": 7, "score": 0.8},
            {"id": 3, "doc_id": 9, "score": 0.7},
        ]
        self.assertEqual(check_grouping_response(observation(query, rows)), [])
        too_large = [rows[0], rows[1], {"id": 4, "doc_id": 7, "score": 0.6}, rows[2]]
        kinds = [v.kind for v in check_grouping_response(observation(query, too_large))]
        self.assertIn("group_size_bound", kinds)
        too_many = rows + [{"id": 5, "doc_id": 11, "score": 0.5}]
        kinds = [v.kind for v in check_grouping_response(observation(query, too_many))]
        self.assertIn("group_count", kinds)

    def test_qdrant_does_not_claim_the_ungrouped_cross_check(self):
        query = spec(kind=QueryKind.VECTOR, group_by="doc_id", group_size=2, limit=2)
        self.assertIsNone(grouped_companion_for(query, QDRANT_VOCABULARY))

    def test_generator_draws_qdrant_group_axes_inside_the_adapter_capabilities(self):
        state = StateProfile(
            collection="demo",
            vector_fields={"embedding": 4},
            metric="COSINE",
            scalar_fields={"doc_id": "int", "category": "string", "active": "bool"},
            row_count=100,
            output_fields=("doc_id", "category"),
        )
        generator = QueryGenerator(
            state,
            seed=5,
            vocabulary=QDRANT_VOCABULARY,
            scalar_query_rate=0.0,
            group_rate=1.0,
        )
        queries = list(generator.generate(30, Phase.RANDOM))
        grouped = [query for query in queries if query.group_by is not None]
        self.assertTrue(grouped)
        for query in grouped:
            with self.subTest(query=query.query_id):
                self.assertNotEqual(query.group_by, "active")
                self.assertIsNotNone(query.group_size)
                self.assertGreaterEqual(query.group_size, 1)
                self.assertLessEqual(query.group_size, 10)
                self.assertFalse(query.strict_group_size)
                self.assertEqual(query.order_by, ())
                self.assertIsNone(query.offset)
                self.assertEqual(query.nq(), 1)
                # The adapter must accept every drawn grouped query.
                from vdbsmith.adapters.qdrant import QdrantAdapter

                QdrantAdapter().serialize(query)


class QdrantExactModeTests(unittest.TestCase):
    def test_exact_search_enables_prefix_and_offset_checks(self):
        exact = {"exact": True}
        larger = observation(
            spec(limit=3, search_params=exact),
            [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}, {"id": 3, "score": 0.7}],
        )
        smaller = observation(
            spec(limit=2, search_params=exact),
            [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}],
        )
        self.assertEqual(check_prefix(larger, smaller), [])
        wrong = observation(
            spec(limit=2, search_params=exact),
            [{"id": 1, "score": 0.9}, {"id": 9, "score": 0.8}],
        )
        self.assertEqual([v.kind for v in check_prefix(larger, wrong)], [CHECK_PREFIX])

        paged = observation(
            spec(limit=2, offset=1, search_params=exact),
            [{"id": 2, "score": 0.8}, {"id": 3, "score": 0.7}],
        )
        unpaged = observation(
            spec(limit=3, search_params=exact),
            [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}, {"id": 3, "score": 0.7}],
        )
        self.assertEqual(check_offset_window(paged, unpaged), [])
        bad_page = observation(
            spec(limit=2, offset=1, search_params=exact),
            [{"id": 9, "score": 0.9}],
        )
        self.assertEqual([v.kind for v in check_offset_window(bad_page, unpaged)], [CHECK_OFFSET])

    def test_exact_paged_query_gets_a_companion_window(self):
        query = spec(limit=2, offset=3, search_params={"exact": True})
        companion = companion_for(query, QDRANT_VOCABULARY)
        self.assertIsNotNone(companion)
        self.assertEqual(companion.limit, 5)
        self.assertIsNone(companion.offset)

    def test_approximate_queries_remain_silent(self):
        larger = observation(spec(limit=3), [{"id": 1, "score": 0.9}])
        smaller = observation(spec(limit=2), [{"id": 9, "score": 0.8}])
        self.assertEqual(check_prefix(larger, smaller), [])
        self.assertIsNone(companion_for(spec(limit=2, offset=3), QDRANT_VOCABULARY))


class QdrantNegativeTests(unittest.TestCase):
    def test_qdrant_cases_carry_http_expectations(self):
        query = spec(kind=QueryKind.VECTOR, limit=5)
        names = set()
        for seed in range(200):
            mutated = apply_random_negative(
                replace(query, query_id=f"q-{seed}"),
                make_state_for_negatives(),
                QDRANT_VOCABULARY,
                random.Random(seed),
                rate=1.0,
            )
            if mutated is None:
                continue
            names.add(mutated.negative)
            self.assertTrue(mutated.expected_status, mutated.negative)
        self.assertIn("limit_zero", names)
        self.assertIn("limit_negative", names)
        self.assertIn("unknown_collection", names)

    def test_qdrant_expected_status_and_message_are_honoured(self):
        query = spec(
            kind=QueryKind.VECTOR,
            negative="limit_zero",
            expected_status=(422,),
            expected_message="limit",
        )
        good = ExecutionResult(
            status=422,
            elapsed_ms=1.0,
            response_bytes=10,
            body='{"status":{"error":"Validation error: limit: value 0 invalid"}}',
            vdb_code="error",
            vdb_message="Validation error: limit: value 0 invalid",
        )
        self.assertIsNotNone(expected_rejection(query, good))
        wrong_status = replace(good, status=400)
        self.assertIsNone(expected_rejection(query, wrong_status))
        wrong_message = replace(good, vdb_message="other validation error")
        self.assertIsNone(expected_rejection(query, wrong_message))
        server_error = replace(good, status=500)
        self.assertIsNone(expected_rejection(query, server_error))


def make_state_for_negatives() -> StateProfile:
    return StateProfile(
        collection="demo",
        vector_fields={"embedding": 2},
        metric="COSINE",
        scalar_fields={"year": "int"},
        row_count=10,
        output_fields=("year",),
    )


if __name__ == "__main__":
    unittest.main()
