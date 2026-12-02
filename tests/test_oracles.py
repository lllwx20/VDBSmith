"""Baseline invariants for the self-consistency checks.

The observations here are hand-built so each check can be exercised on its own: a violated
invariant, a satisfied one, and the case where the check must stay silent.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from support import make_state  # noqa: F401

from vdbsmith.adapters.milvus import MILVUS_VOCABULARY
from vdbsmith.models import (
    AggregationMetric,
    AggregationOrder,
    AggregationSort,
    AggregationTopHits,
    Filter,
    FilterTemplate,
    HybridSubRequest,
    OrderByField,
    Phase,
    QueryKind,
    QuerySpec,
    RerankSpec,
    SearchAggregation,
    TemplateSlot,
    TextPredicate,
)
from vdbsmith.oracles import (
    CHECK_AGG_BUCKET_BOUND,
    CHECK_AGG_COUNT_BOUND,
    CHECK_AGG_HITS,
    CHECK_AGG_KEY_UNIQUE,
    CHECK_AGG_MATCHES_QUERY,
    CHECK_AGG_METRIC,
    CHECK_AGG_ORDER,
    CHECK_AGG_SHAPE,
    CHECK_ANALYZER_DETAIL,
    CHECK_ANALYZER_HASH,
    CHECK_ANALYZER_OFFSETS,
    CHECK_ANALYZER_REPEAT,
    CHECK_ANALYZER_SHAPE,
    CHECK_BATCH,
    CHECK_FILTER,
    CHECK_FILTER_EQUIVALENCE,
    CHECK_SEARCH_QUERY,
    CHECK_FILTER_RECALL,
    CHECK_FTS_CONTAINMENT,
    CHECK_FTS_COUNT,
    CHECK_FTS_SET,
    CHECK_FTS_TEXT_MATCH,
    CHECK_TEXT_MATCH,
    CHECK_TEXT_MATCH_COUNT,
    CHECK_PHRASE_MATCH,
    CHECK_GROUP_COUNT,
    CHECK_GROUP_ORDER,
    CHECK_GROUP_SIZE,
    CHECK_HYBRID_COUNT,
    CHECK_HYBRID_ORDER,
    CHECK_HYBRID_SCORE,
    CHECK_HYBRID_SUBSET,
    CHECK_OFFSET,
    CHECK_ORDER_BY_GROUPS,
    CHECK_ORDERING,
    CHECK_PREFIX,
    CHECK_QUERY_AGGREGATE,
    CHECK_QUERY_GROUP_UNIQUE,
    CHECK_QUERY_ORDER,
    CHECK_QUERY_WINDOW,
    CHECK_TEMPLATE,
    CHECK_RANGE,
    CHECK_ROW_COUNT,
    Observation,
    Violation,
    analyzer_companions_for,
    check_aggregation_matches_query,
    check_analyzer_equivalence,
    check_analyzer_response,
    check_fts_response,
    check_fts_text_match,
    check_text_predicate,
    check_batch,
    check_filter,
    check_filter_equivalence,
    check_hybrid,
    check_offset_window,
    check_ordering,
    check_prefix,
    check_query_aggregation,
    check_query_window,
    check_range,
    check_response,
    check_row_count,
    check_search_aggregation,
    check_search_query_subset,
    check_filter_recall,
    check_template_equivalence,
    companion_for,
    fts_text_companion_for,
    grouped_companion_for,
    hybrid_companions_for,
    query_filter_companion_for,
    query_group_companion_for,
    window_bound,
)
from vdbsmith.state import ColumnProfile, TextProfile


#: Milvus's default AUTOINDEX is approximate, so its vocabulary declares the prefix relation
#: unstable (the check is silent). These tests exercise the check's logic on an exact backend.
PREFIX_STABLE_VOCABULARY = replace(MILVUS_VOCABULARY, topk_prefix_stable=True)


def spec(**overrides) -> QuerySpec:
    values = {
        "query_id": "q-1",
        "kind": QueryKind.VECTOR,
        "phase": Phase.RANDOM,
        "collection": "demo",
        "vector_field": "embedding",
        "vector": [0.5, -0.5],
        "limit": 5,
        "metric": "COSINE",
        "output_fields": ("year", "category", "active"),
    }
    values.update(overrides)
    return QuerySpec(**values)


def row(row_id: int, score: float, **fields) -> dict:
    payload = {"id": row_id, "distance": score, "year": 1, "category": "alpha", "active": True}
    payload.update(fields)
    return payload


def kinds(violations: list[Violation]) -> list[str]:
    return [violation.kind for violation in violations]


def obs_of(query, rows=None, collection_rows=None, vocabulary=MILVUS_VOCABULARY) -> Observation:
    """An observation of a Milvus-shaped response: field names and metric families included."""
    return Observation(
        query=query,
        rows=list(rows or []),
        collection_rows=collection_rows,
        vocabulary=vocabulary,
    )


def companion_of(query):
    """The companion request for a Milvus-shaped query."""
    return companion_for(query, MILVUS_VOCABULARY)


class OrderingTests(unittest.TestCase):
    def test_similarity_results_must_descend(self):
        descending = obs_of(spec(), [row(1, 0.9), row(2, 0.8), row(3, 0.7)])
        self.assertEqual(check_ordering(descending), [])
        ascending = obs_of(spec(), [row(1, 0.7), row(2, 0.8)])
        self.assertEqual(kinds(check_ordering(ascending)), [CHECK_ORDERING])

    def test_distance_results_must_ascend(self):
        ascending = obs_of(spec(metric="L2"), [row(1, 0.1), row(2, 0.2)])
        self.assertEqual(check_ordering(ascending), [])
        descending = obs_of(spec(metric="L2"), [row(1, 0.2), row(2, 0.1)])
        self.assertEqual(kinds(check_ordering(descending)), [CHECK_ORDERING])

    def test_ties_are_fine_and_one_row_is_not_checked(self):
        self.assertEqual(check_ordering(obs_of(spec(), [row(1, 0.5), row(2, 0.5)])), [])
        self.assertEqual(check_ordering(obs_of(spec(), [row(1, 0.5)])), [])

    def test_a_batch_response_is_checked_per_query_block(self):
        # The flat response restarts at every query-vector boundary, so a global check would report
        # an artefact of the wire format; each block must be ordered on its own.
        batched = spec(limit=2, extra_vectors=([[0.1, 0.2]],))
        two_blocks = obs_of(batched, [row(1, 0.9), row(2, 0.8), row(3, 0.9), row(4, 0.8)])
        self.assertEqual(check_ordering(two_blocks), [])
        self.assertEqual(check_batch(two_blocks), [])
        broken_block = obs_of(batched, [row(1, 0.9), row(2, 0.8), row(3, 0.7), row(4, 0.9)])
        self.assertEqual(kinds(check_ordering(broken_block)), [CHECK_ORDERING])


class RowCountTests(unittest.TestCase):
    def test_more_rows_than_asked_for_is_a_violation(self):
        observation = obs_of(spec(limit=2), [row(1, 0.9), row(2, 0.8), row(3, 0.7)])
        self.assertEqual(kinds(check_row_count(observation)), [CHECK_ROW_COUNT])

    def test_a_known_collection_makes_the_page_length_predictable(self):
        short = obs_of(spec(limit=5), [row(1, 0.9)], collection_rows=100)
        self.assertEqual(kinds(check_row_count(short)), [CHECK_ROW_COUNT])
        full = obs_of(spec(limit=5), [row(index, 0.9) for index in range(5)], collection_rows=100)
        self.assertEqual(check_row_count(full), [])

    def test_the_prediction_is_skipped_when_the_query_changes_the_population(self):
        for query in (
            spec(limit=5, filter=Filter("active", "eq", True)),
            spec(limit=5, offset=1),
            spec(limit=5, search_params={"ignore_growing": True}),
        ):
            with self.subTest(query=query.to_dict()):
                observation = obs_of(query, [row(1, 0.9)], collection_rows=100)
                self.assertEqual(check_row_count(observation), [])


class FilterTests(unittest.TestCase):
    def test_a_row_that_does_not_satisfy_the_filter_is_a_violation(self):
        query = spec(filter=Filter("year", "gt", 10))
        observation = obs_of(query, [row(1, 0.9, year=11), row(2, 0.8, year=3)])
        self.assertEqual(kinds(check_filter(observation)), [CHECK_FILTER])

    def test_the_check_stays_silent_when_the_projection_hides_the_field(self):
        query = spec(filter=Filter("year", "gt", 10), output_fields=("category",))
        observation = obs_of(query, [{"id": 1, "distance": 0.9, "category": "alpha"}])
        self.assertEqual(check_filter(observation), [])

    def test_compound_filters_are_evaluated_as_a_whole(self):
        query = spec(filter=Filter("active", "eq", True))
        observation = obs_of(query, [row(1, 0.9, active=False)])
        self.assertEqual(kinds(check_filter(observation)), [CHECK_FILTER])
        self.assertEqual(check_filter(obs_of(query, [row(1, 0.9, active=True)])), [])


class RangeTests(unittest.TestCase):
    def test_scores_must_stay_inside_the_requested_range(self):
        query = spec(search_params={"radius": 0.2, "range_filter": 0.6})
        inside = obs_of(query, [row(1, 0.3), row(2, 0.6)])
        self.assertEqual(check_range(inside), [])
        outside = obs_of(query, [row(1, 0.1)])
        self.assertEqual(kinds(check_range(outside)), [CHECK_RANGE])

    def test_distance_metrics_are_not_checked_until_their_bounds_are_measured(self):
        query = spec(metric="L2", search_params={"radius": 0.2, "range_filter": 0.6})
        self.assertEqual(check_range(obs_of(query, [row(1, 0.1)])), [])


class BatchTests(unittest.TestCase):
    def test_groups_must_divide_the_response_and_be_ordered(self):
        query = spec(limit=2, extra_vectors=([[0.1, 0.2]],))
        good = obs_of(query, [row(1, 0.9), row(2, 0.8), row(3, 0.7), row(4, 0.6)])
        self.assertEqual(check_batch(good), [])
        ragged = obs_of(query, [row(1, 0.9), row(2, 0.8), row(3, 0.7)])
        self.assertEqual(kinds(check_batch(ragged)), [CHECK_BATCH])
        unsorted = obs_of(query, [row(1, 0.8), row(2, 0.9), row(3, 0.7), row(4, 0.6)])
        self.assertEqual(kinds(check_batch(unsorted)), [CHECK_BATCH])

    def test_single_vector_requests_are_not_batch_checked(self):
        self.assertEqual(check_batch(obs_of(spec(limit=2), [row(1, 0.9)])), [])

    def test_a_range_search_is_not_split_into_equal_groups(self):
        # Measured on Milvus 3.0.1: three query vectors over the same range matched 2, 3 and 4 rows,
        # so the flat length need not divide by nq and the block boundaries are not in the
        # response. Reporting a grouping violation there would be inventing one.
        query = spec(limit=10, extra_vectors=([[0.1, 0.2], [0.3, 0.4]]), search_params={"radius": 0.25, "range_filter": 0.35})
        ragged = obs_of(query, [row(1, 0.3), row(2, 0.31), row(3, 0.32), row(4, 0.33), row(5, 0.34)])
        self.assertEqual(check_batch(ragged), [])
        self.assertEqual(check_ordering(ragged), [])

    def test_a_range_search_page_is_not_window_checked(self):
        query = spec(limit=5, offset=2, extra_vectors=([[0.1, 0.2]],), search_params={"radius": 0.25})
        paged = obs_of(query, [row(1, 0.3), row(2, 0.31)])
        unpaged_query = spec(limit=7, extra_vectors=([[0.1, 0.2]],), search_params={"radius": 0.25})
        unpaged = obs_of(unpaged_query, [row(9, 0.3), row(8, 0.31), row(7, 0.32), row(6, 0.33)])
        self.assertEqual(check_offset_window(paged, unpaged), [])


class CrossResponseTests(unittest.TestCase):
    def test_a_tie_at_the_page_boundary_is_not_a_prefix_violation(self):
        # Qdrant exact search with a zero COSINE query returns every score as 0. Different limits
        # may pick a different member of the tied set at the cut; the score order is still valid.
        larger = obs_of(
            spec(limit=4),
            [row(1, 0.0), row(2, 0.0), row(3, 0.0), row(4, 0.0)],
            vocabulary=PREFIX_STABLE_VOCABULARY,
        )
        smaller = obs_of(
            spec(limit=3),
            [row(1, 0.0), row(2, 0.0), row(4, 0.0)],
            vocabulary=PREFIX_STABLE_VOCABULARY,
        )
        self.assertEqual(check_prefix(larger, smaller), [])

    def test_a_smaller_limit_must_be_a_prefix(self):
        larger = obs_of(spec(limit=4), [row(1, 0.9), row(2, 0.8), row(3, 0.7), row(4, 0.6)],
                        vocabulary=PREFIX_STABLE_VOCABULARY)
        smaller = obs_of(spec(limit=2), [row(1, 0.9), row(2, 0.8)],
                         vocabulary=PREFIX_STABLE_VOCABULARY)
        self.assertEqual(check_prefix(larger, smaller), [])
        wrong = obs_of(spec(limit=2), [row(9, 0.9), row(2, 0.8)],
                       vocabulary=PREFIX_STABLE_VOCABULARY)
        self.assertEqual(kinds(check_prefix(larger, wrong)), [CHECK_PREFIX])

    def test_a_larger_limit_may_return_fewer_rows_than_the_smaller_one(self):
        larger = obs_of(spec(limit=4), [row(1, 0.9)], vocabulary=PREFIX_STABLE_VOCABULARY)
        smaller = obs_of(spec(limit=2), [row(1, 0.9), row(2, 0.8)],
                         vocabulary=PREFIX_STABLE_VOCABULARY)
        self.assertEqual(kinds(check_prefix(larger, smaller)), [CHECK_PREFIX])

    def test_a_smaller_limit_on_an_approximate_backend_is_not_checked(self):
        # Milvus's default AUTOINDEX is approximate, so a different k may explore differently and
        # the relation is not a contract; the check must stay silent instead of reporting a recall
        # difference as a violation.
        larger = obs_of(spec(limit=4), [row(1, 0.9), row(2, 0.8), row(3, 0.7), row(4, 0.6)])
        smaller = obs_of(spec(limit=2), [row(9, 0.9), row(2, 0.8)])
        self.assertEqual(check_prefix(larger, smaller), [])

    def test_equal_limits_are_not_a_prefix_check(self):
        same = obs_of(spec(limit=3), [row(1, 0.9)], vocabulary=PREFIX_STABLE_VOCABULARY)
        self.assertEqual(check_prefix(same, same), [])

    def test_a_filtered_search_gets_a_query_companion_without_search_axes(self):
        query = spec(
            kind=QueryKind.FILTERED_VECTOR,
            filter=Filter("year", ">", 0),
            limit=2,
            group_by="year",
            group_size=2,
            order_by=(),
            vector_field="embedding",
            vector=[0.5, -0.5],
        )
        companion = query_filter_companion_for(query)
        self.assertEqual(companion.kind, QueryKind.QUERY)
        self.assertEqual(companion.limit, 0)
        self.assertEqual(companion.vector, [])
        self.assertEqual(companion.filter, query.filter)
        self.assertIsNone(companion.group_by)
        self.assertEqual(companion.output_fields, ("id",))

    def test_a_filtered_search_may_only_return_ids_the_query_selects(self):
        query = spec(kind=QueryKind.FILTERED_VECTOR, filter=Filter("year", ">", 0), limit=2)
        search = obs_of(query, [row(1, 0.9), row(2, 0.8)])
        reference = obs_of(
            spec(kind=QueryKind.QUERY, vector=[], vector_field="", limit=0,
                 filter=Filter("year", ">", 0)),
            [{"id": 1}, {"id": 2}, {"id": 3}],
        )
        self.assertEqual(check_search_query_subset(search, reference), [])
        wrong = obs_of(query, [row(1, 0.9), row(9, 0.8)])
        self.assertEqual(kinds(check_search_query_subset(wrong, reference)), [CHECK_SEARCH_QUERY])

    def test_an_empty_search_block_is_compatible_with_any_query_result(self):
        query = spec(kind=QueryKind.FILTERED_VECTOR, filter=Filter("year", ">", 0), limit=2)
        empty = obs_of(query, [])
        reference = obs_of(
            spec(kind=QueryKind.QUERY, vector=[], vector_field="", limit=0,
                 filter=Filter("year", ">", 0)),
            [{"id": 1}],
        )
        self.assertEqual(check_search_query_subset(empty, reference), [])

    def test_exact_filtered_search_must_return_the_whole_matching_set(self):
        query = spec(
            kind=QueryKind.FILTERED_VECTOR,
            filter=Filter("year", ">", 0),
            limit=4,
            search_params={"exact": True},
        )
        reference = obs_of(
            spec(kind=QueryKind.QUERY, vector=[], vector_field="", limit=0,
                 filter=Filter("year", ">", 0)),
            [{"id": 1}, {"id": 2}, {"id": 3}],
        )
        full = obs_of(query, [row(1, 0.9), row(2, 0.8), row(3, 0.7)])
        self.assertEqual(check_filter_recall(full, reference), [])
        missing = obs_of(query, [row(1, 0.9), row(2, 0.8)])
        self.assertEqual(kinds(check_filter_recall(missing, reference)), [CHECK_FILTER_RECALL])

    def test_approximate_or_narrow_search_pages_are_not_recall_checked(self):
        reference = obs_of(
            spec(kind=QueryKind.QUERY, vector=[], vector_field="", limit=0,
                 filter=Filter("year", ">", 0)),
            [{"id": 1}, {"id": 2}],
        )
        approximate = spec(
            kind=QueryKind.FILTERED_VECTOR, filter=Filter("year", ">", 0), limit=4
        )
        self.assertEqual(check_filter_recall(obs_of(approximate, [row(1, 0.9)]), reference), [])
        narrow = spec(
            kind=QueryKind.FILTERED_VECTOR,
            filter=Filter("year", ">", 0),
            limit=1,
            search_params={"exact": True},
        )
        self.assertEqual(check_filter_recall(obs_of(narrow, [row(1, 0.9)]), reference), [])

    def test_a_page_must_equal_the_window_of_the_unpaginated_order(self):
        unpaged = obs_of(spec(limit=6), [row(index, 0.9 - index / 100) for index in range(6)])
        paged = obs_of(spec(limit=2, offset=3), [row(3, 0.87), row(4, 0.86)])
        self.assertEqual(check_offset_window(paged, unpaged), [])
        wrong_page = obs_of(spec(limit=2, offset=3), [row(1, 0.99), row(2, 0.98)])
        self.assertEqual(kinds(check_offset_window(wrong_page, unpaged)), [CHECK_OFFSET])

    def test_the_paged_check_needs_an_unpaginated_companion(self):
        paged = obs_of(spec(limit=2, offset=3), [row(3, 0.9)])
        also_paged = obs_of(spec(limit=5, offset=1), [row(3, 0.9)])
        self.assertEqual(check_offset_window(paged, also_paged), [])


    def test_a_batch_pair_is_compared_block_by_block(self):
        # Measured: a batch response equals the concatenation of the same vectors sent one at a
        # time, so the flat lists of two limits are *not* prefix-compatible even when every block
        # is -- comparing them flat was a checker bug that this test pins down.
        batched = spec(limit=4, extra_vectors=([[0.1, 0.2]],))
        larger = obs_of(
            batched,
            [row(1, 0.9), row(2, 0.8), row(3, 0.7), row(4, 0.6), row(5, 0.9), row(6, 0.8), row(7, 0.7), row(8, 0.6)],
            vocabulary=PREFIX_STABLE_VOCABULARY,
        )
        smaller_query = spec(limit=3, extra_vectors=([[0.1, 0.2]],))
        smaller = obs_of(
            smaller_query,
            [row(1, 0.9), row(2, 0.8), row(3, 0.7), row(5, 0.9), row(6, 0.8), row(7, 0.7)],
            vocabulary=PREFIX_STABLE_VOCABULARY,
        )
        self.assertEqual(check_prefix(larger, smaller), [])
        # The flat comparison would have said otherwise: the second block restarts at a lower id.
        self.assertNotEqual(
            [row.get("id") for row in smaller.rows],
            [row.get("id") for row in larger.rows][: len(smaller.rows)],
        )

    def test_a_batch_page_window_is_compared_per_block(self):
        batched = spec(limit=2, offset=1, extra_vectors=([[0.1, 0.2]],))
        paged = obs_of(batched, [row(2, 0.8), row(3, 0.7), row(6, 0.8), row(7, 0.7)])
        unpaged_query = spec(limit=3, extra_vectors=([[0.1, 0.2]],))
        unpaged = obs_of(
            unpaged_query,
            [row(1, 0.9), row(2, 0.8), row(3, 0.7), row(5, 0.9), row(6, 0.8), row(7, 0.7)],
        )
        self.assertEqual(check_offset_window(paged, unpaged), [])
        # ...while the flat comparison would have flagged it, which is why the check is grouped.
        self.assertNotEqual(
            [row.get("id") for row in paged.rows],
            [row.get("id") for row in unpaged.rows][1:3],
        )
        wrong = obs_of(batched, [row(1, 0.9), row(3, 0.7), row(6, 0.8), row(7, 0.7)])
        self.assertEqual(kinds(check_offset_window(wrong, unpaged)), [CHECK_OFFSET])


class CompanionTests(unittest.TestCase):
    def test_an_unpaged_query_gets_one_row_less(self):
        companion = companion_of(spec(limit=5))
        self.assertEqual(companion.limit, 4)
        self.assertIsNone(companion.offset)
        self.assertEqual(companion.query_id, "q-1")

    def test_a_paged_query_gets_the_window_included(self):
        companion = companion_of(spec(limit=5, offset=3))
        self.assertEqual(companion.limit, 8)
        self.assertIsNone(companion.offset)

    def test_no_companion_exists_for_limit_one_or_an_oversized_window(self):
        self.assertIsNone(companion_of(spec(limit=1)))
        self.assertIsNone(companion_of(spec(limit=100, offset=16300)))

    def test_companion_differs_in_exactly_one_axis(self):
        query = spec(limit=5, offset=2, filter=Filter("year", "gt", 1))
        companion = companion_of(query)
        differences = {
            key for key in ("limit", "offset") if getattr(query, key) != getattr(companion, key)
        }
        self.assertEqual(differences, {"limit", "offset"})
        self.assertEqual(companion.filter, query.filter)
        self.assertEqual(companion.vector, query.vector)


class AggregateTests(unittest.TestCase):
    def test_the_aggregate_runs_every_per_response_check(self):
        query = spec(limit=2, filter=Filter("active", "eq", True))
        # Three rows for a limit of 2, unsorted, one of them not matching the filter: each check
        # has something to say, and the aggregate must report all three.
        observation = obs_of(query, [row(1, 0.7, active=False), row(2, 0.9), row(3, 0.8)])
        self.assertEqual(
            sorted(kinds(check_response(observation))),
            sorted([CHECK_FILTER, CHECK_ORDERING, CHECK_ROW_COUNT]),
        )

    def test_a_clean_response_produces_nothing(self):
        observation = obs_of(spec(limit=2), [row(1, 0.9), row(2, 0.8)], collection_rows=100)
        self.assertEqual(check_response(observation), [])

    def test_violations_serialise_for_the_archive(self):
        self.assertEqual(Violation("ordering", "detail").to_dict(), {"kind": "ordering", "detail": "detail"})

    def test_a_violation_compares_by_kind_and_detail(self):
        first = Violation(CHECK_PREFIX, "a")
        self.assertEqual(first, replace(first))
        self.assertNotEqual(first, Violation(CHECK_PREFIX, "b"))


class ScalarQueryTests(unittest.TestCase):
    """A scalar query's length is predictable when `limit = 0` asks for every row."""

    def test_a_limit_zero_query_has_no_predictable_length(self):
        # Measured on Milvus 3.0.1: the same request pattern returned 1000, 81, 3 and 0 rows for four
        # predicates, and an *empty* predicate is rejected (`1100 empty expression should be used
        # with limit`) rather than treated as "every row". So the checker predicts nothing here; what
        # it can still check is that each returned row satisfies the predicate.
        query = spec(kind=QueryKind.QUERY, limit=0, filter=Filter("year", "gt", 10), search_params={})
        self.assertEqual(check_row_count(obs_of(query, [row(1, 0.0)], collection_rows=1000)), [])
        self.assertEqual(check_row_count(obs_of(query, [], collection_rows=1000)), [])
        self.assertEqual(kinds(check_filter(obs_of(query, [row(1, 0.0, year=5)]))), [CHECK_FILTER])

    def test_a_filtered_limit_zero_query_is_not_predicted(self):
        # `limit = 0` removes the page limit, not the predicate: a filtered request returns every
        # *matching* row, which the checker cannot know. Measured on Milvus 3.0.1, three different
        # predicates returned 964, 510 and 35 rows -- so predicting the collection size here would
        # invent a violation for every filtered limit-zero query.
        query = spec(kind=QueryKind.QUERY, limit=0, filter=Filter("year", "gt", 10), search_params={})
        self.assertEqual(check_row_count(obs_of(query, [row(1, 0.0)], collection_rows=1000)), [])

    def test_a_filtered_limit_zero_query_gets_no_companion(self):
        # Neither the prefix nor the window relation applies when the page is "everything matching".
        query = spec(kind=QueryKind.QUERY, limit=0, offset=3, filter=Filter("year", "gt", 10), search_params={})
        self.assertIsNone(companion_for(query, MILVUS_VOCABULARY))

    def test_a_short_page_with_a_positive_limit_is_still_allowed(self):
        # Only `limit = 0` promises every row; a predicate that matches little is legitimate.
        query = spec(kind=QueryKind.QUERY, limit=50, filter=Filter("year", "gt", 10), search_params={})
        self.assertEqual(check_row_count(obs_of(query, [row(1, 0.0)], collection_rows=100)), [])

    def test_a_scalar_query_has_no_score_so_ordering_says_nothing(self):
        query = spec(kind=QueryKind.QUERY, limit=5, filter=Filter("year", "gt", 10), search_params={})
        rows = [{"id": index, "year": 20} for index in range(3)]
        self.assertEqual(check_ordering(obs_of(query, rows)), [])

    def test_the_window_bound_comes_from_the_query_family(self):
        query = spec(kind=QueryKind.QUERY, limit=5, offset=3, filter=Filter("year", "gt", 10), search_params={})
        self.assertEqual(window_bound(MILVUS_VOCABULARY, query), 16384)
        companion = companion_for(query, MILVUS_VOCABULARY)
        self.assertEqual((companion.limit, companion.offset), (8, None))

    def test_a_search_still_uses_the_search_bound(self):
        query = spec(limit=5, offset=3)
        self.assertEqual(window_bound(MILVUS_VOCABULARY, query), MILVUS_VOCABULARY.offset_limit)

    def test_a_backend_without_the_family_has_no_query_window(self):
        from vdbsmith.adapters.base import Vocabulary

        plain = Vocabulary(name="plain", offset_limit=None)
        query = spec(kind=QueryKind.QUERY, limit=5, offset=1, filter=Filter("year", "gt", 1), search_params={})
        self.assertIsNone(window_bound(plain, query))


class GroupingCheckTests(unittest.TestCase):
    """The grouped-response invariants, all measured on Milvus 3.0.3."""

    def grouped(self, **overrides) -> QuerySpec:
        return spec(group_by="doc_id", group_size=2, strict_group_size=True, limit=3, **overrides)

    def test_group_count_is_bounded_by_limit(self):
        # Four consecutive groups for limit=3: limit counts groups (measured).
        rows = [
            row(1, 0.9, doc_id="a"), row(2, 0.8, doc_id="b"), row(3, 0.7, doc_id="c"), row(4, 0.6, doc_id="d"),
        ]
        violations = check_response(obs_of(self.grouped(), rows))
        self.assertIn(CHECK_GROUP_COUNT, kinds(violations))

    def test_a_group_never_exceeds_group_size(self):
        rows = [row(1, 0.9, doc_id="a"), row(2, 0.8, doc_id="a"), row(3, 0.7, doc_id="a")]
        violations = check_response(obs_of(self.grouped(), rows))
        self.assertIn(CHECK_GROUP_SIZE, kinds(violations))

    def test_strict_mode_is_exact_when_the_profile_knows_the_group(self):
        from vdbsmith.state import ColumnProfile

        profile = ColumnProfile(field="doc_id", values=("a", "b"), distinct=2, counts={"a": 3, "b": 1})
        rows = [row(1, 0.9, doc_id="a"), row(2, 0.8, doc_id="b")]
        observation = Observation(
            query=self.grouped(), rows=rows, vocabulary=MILVUS_VOCABULARY, columns={"doc_id": profile}
        )
        # Group a has 3 members and group_size=2, so 1 row is a violation.
        self.assertIn(CHECK_GROUP_SIZE, kinds(check_response(observation)))

    def test_strict_exactness_is_silent_for_a_filtered_query(self):
        # The profile counts are collection-wide; a filter shrinks each group's matching rows,
        # so "strict returns min(group_size, members)" is only assertable unfiltered.
        from vdbsmith.state import ColumnProfile

        profile = ColumnProfile(field="doc_id", values=("a",), distinct=1, counts={"a": 264})
        query = self.grouped(filter=Filter("year", "gt", 0))
        rows = [row(1, 0.9, doc_id="a"), row(2, 0.8, doc_id="a")]
        observation = Observation(
            query=query, rows=rows, vocabulary=MILVUS_VOCABULARY, columns={"doc_id": profile}
        )
        self.assertEqual(check_response(observation), [])

    def test_within_group_scores_stay_in_metric_order(self):
        rows = [row(1, 0.5, doc_id="a"), row(2, 0.9, doc_id="a")]
        self.assertIn(CHECK_GROUP_ORDER, kinds(check_response(obs_of(self.grouped(), rows))))

    def test_order_by_groups_follows_the_declared_direction(self):
        from vdbsmith.models import OrderByField

        query = self.grouped(order_by=(OrderByField("price", "asc"),))
        rows = [row(1, 0.9, doc_id="a", price=20), row(2, 0.8, doc_id="b", price=5)]
        self.assertIn(CHECK_ORDER_BY_GROUPS, kinds(check_response(obs_of(query, rows))))

    def test_null_group_order_values_are_not_compared(self):
        from vdbsmith.models import OrderByField

        query = self.grouped(order_by=(OrderByField("price", "asc"),))
        rows = [row(1, 0.9, doc_id="a", price=None), row(2, 0.8, doc_id="b", price=5)]
        self.assertNotIn(CHECK_ORDER_BY_GROUPS, kinds(check_response(obs_of(query, rows))))

    def test_silence_when_the_group_field_is_not_projected(self):
        rows = [{"id": 1, "distance": 0.9}, {"id": 2, "distance": 0.8}]
        self.assertEqual(check_response(obs_of(self.grouped(), rows)), [])

    def test_a_plain_query_is_not_checked_as_grouped(self):
        self.assertEqual(check_response(obs_of(spec(), [row(1, 0.9)])), [])


class HybridCheckTests(unittest.TestCase):
    """The hybrid invariants, all measured on Milvus 3.0.3."""

    def hybrid(self, **overrides) -> QuerySpec:
        values = {
            "kind": QueryKind.HYBRID,
            "vector": [],
            "metric": "",
            "limit": 3,
            "sub_requests": (
                HybridSubRequest("text_dense", [0.1, 0.2], 3),
                HybridSubRequest("image_dense", [0.3, 0.4], 3),
            ),
            "rerank": RerankSpec("rrf", {"k": 60}),
        }
        values.update(overrides)
        return spec(**values)

    def test_the_page_never_exceeds_the_rerank_limit(self):
        rows = [row(i, 0.9 - i * 0.1) for i in range(5)]
        self.assertIn(CHECK_HYBRID_COUNT, kinds(check_response(obs_of(self.hybrid(), rows))))

    def test_hybrid_distances_are_descending(self):
        rows = [row(1, 0.5), row(2, 0.9)]
        self.assertIn(CHECK_HYBRID_ORDER, kinds(check_response(obs_of(self.hybrid(), rows))))

    def test_every_hybrid_id_must_be_in_some_sub_result(self):
        sub1 = obs_of(spec(limit=3), [row(1, 0.9), row(2, 0.8), row(3, 0.7)])
        sub2 = obs_of(spec(limit=3), [row(4, 0.9), row(5, 0.8), row(6, 0.7)])
        hybrid_rows = [row(1, 0.5), row(99, 0.4)]
        self.assertIn(CHECK_HYBRID_SUBSET, kinds(check_hybrid(obs_of(self.hybrid(), hybrid_rows), [sub1, sub2])))

    def test_rrf_scores_are_recomputed_exactly(self):
        sub1 = obs_of(spec(limit=3), [row(1, 0.9), row(2, 0.8), row(3, 0.7)])
        sub2 = obs_of(spec(limit=3), [row(2, 0.9), row(4, 0.8), row(5, 0.7)])
        # id 2 is rank 2 in sub1 and rank 1 in sub2: 1/62 + 1/61 = 0.03252453...
        expected = 1.0 / 62 + 1.0 / 61
        hybrid_rows = [row(2, expected), row(1, 1.0 / 61)]
        self.assertEqual(check_hybrid(obs_of(self.hybrid(), hybrid_rows), [sub1, sub2]), [])
        wrong = obs_of(self.hybrid(), [row(2, expected + 0.01)])
        self.assertIn(CHECK_HYBRID_SCORE, kinds(check_hybrid(wrong, [sub1, sub2])))

    def test_weighted_scores_are_recomputed_exactly(self):
        sub1 = obs_of(spec(limit=3), [row(1, 1.5), row(2, 1.0)])
        sub2 = obs_of(spec(limit=3), [row(2, 0.5), row(3, 2.0)])
        query = self.hybrid(rerank=RerankSpec("weighted", {"weights": [0.6, 0.4]}))
        # id 2: 0.6*1.0 + 0.4*0.5 = 0.8; id 1: 0.6*1.5 = 0.9 (missing side is 0, measured).
        rows = [row(1, 0.9), row(2, 0.8)]
        self.assertEqual(check_hybrid(obs_of(query, rows), [sub1, sub2]), [])
        self.assertIn(
            CHECK_HYBRID_SCORE,
            kinds(check_hybrid(obs_of(query, [row(1, 0.5)]), [sub1, sub2])),
        )

    def test_large_weighted_scores_use_relative_tolerance(self):
        # IP sub-scores can be ~1e6; a 0.06 difference is float32 rounding (~4e-8 relative), not a
        # wrong result. The absolute 1e-3 tolerance used to report this as hybrid_score_exact.
        sub1 = obs_of(spec(limit=3), [row(1, 1000000.0)])
        sub2 = obs_of(spec(limit=3), [row(2, 1.0)])
        query = self.hybrid(rerank=RerankSpec("weighted", {"weights": [0.6, 0.4]}))
        rows = [row(1, 600000.06)]
        self.assertEqual(check_hybrid(obs_of(query, rows), [sub1, sub2]), [])


class FamilyCompanionTests(unittest.TestCase):
    """The companion builders for the grouped and hybrid families."""

    def test_a_paged_grouped_query_gets_a_grouped_unpaged_companion(self):
        query = spec(group_by="doc_id", group_size=2, limit=3, offset=2)
        companion = grouped_companion_for(query, MILVUS_VOCABULARY)
        self.assertEqual((companion.offset, companion.limit, companion.group_by), (None, 5, "doc_id"))

    def test_an_unpaged_grouped_query_gets_an_ungrouped_companion(self):
        query = spec(group_by="doc_id", group_size=2, limit=3)
        companion = grouped_companion_for(query, MILVUS_VOCABULARY)
        self.assertIsNone(companion.group_by)
        self.assertIsNone(companion.group_size)
        self.assertEqual(companion.limit, 6)

    def test_a_widened_companion_beyond_the_topk_bound_is_refused(self):
        query = spec(group_by="doc_id", group_size=2, limit=10000)
        self.assertIsNone(grouped_companion_for(query, MILVUS_VOCABULARY))

    def test_hybrid_companions_replay_each_dense_sub_with_its_metric(self):
        query = self.hybrid_query()
        companions = hybrid_companions_for(query, {"text_dense": "IP", "image_dense": "COSINE"})
        self.assertEqual(len(companions), 2)
        self.assertEqual(companions[0].vector_field, "text_dense")
        self.assertEqual(companions[0].metric, "IP")
        self.assertEqual(companions[0].limit, 3)
        self.assertEqual(companions[1].metric, "COSINE")

    def test_a_text_sub_cannot_be_replayed(self):
        query = self.hybrid_query()
        query = replace(
            query,
            sub_requests=(HybridSubRequest("text_sparse", "wireless headphones", 3),),
        )
        self.assertEqual(hybrid_companions_for(query, {}), ())

    def hybrid_query(self) -> QuerySpec:
        return spec(
            kind=QueryKind.HYBRID,
            vector=[],
            metric="",
            limit=3,
            sub_requests=(
                HybridSubRequest("text_dense", [0.1, 0.2], 3),
                HybridSubRequest("image_dense", [0.3, 0.4], 3),
            ),
            rerank=RerankSpec("rrf", {"k": 60}),
        )


class QueryAggregationTests(unittest.TestCase):
    """The scalar-query aggregation family: exact counts, sound bounds, ordering and windows."""

    def query(self, **overrides) -> QuerySpec:
        values = {"kind": QueryKind.QUERY, "filter": None, "limit": 5, "output_fields": ()}
        values.update(overrides)
        return spec(**values)

    def observation(self, query, rows, collection_rows=10, columns=None) -> Observation:
        return Observation(
            query=query,
            rows=list(rows),
            collection_rows=collection_rows,
            vocabulary=MILVUS_VOCABULARY,
            columns=columns or {},
        )

    def profile(self, field, counts, minimum=None, maximum=None) -> ColumnProfile:
        return ColumnProfile(
            field=field,
            values=tuple(counts),
            minimum=minimum,
            maximum=maximum,
            distinct=len(counts),
            sampled=sum(counts.values()),
            counts=dict(counts),
        )

    def test_group_counts_are_checked_against_the_profile(self):
        query = self.query(group_by_fields=("category",), aggregations=("count(*)",))
        columns = {"category": self.profile("category", {"alpha": 6, "beta": 4})}
        good = self.observation(
            query,
            [{"category": "alpha", "count(*)": 6}, {"category": "beta", "count(*)": 4}],
            columns=columns,
        )
        self.assertEqual(kinds(check_query_aggregation(good)), [])
        bad = self.observation(
            query,
            [{"category": "alpha", "count(*)": 5}, {"category": "beta", "count(*)": 5}],
            columns=columns,
        )
        self.assertEqual(kinds(check_query_aggregation(bad)), [CHECK_QUERY_AGGREGATE])

    def test_duplicate_group_keys_are_refused(self):
        query = self.query(group_by_fields=("category",), aggregations=("count(*)",))
        columns = {"category": self.profile("category", {"alpha": 10})}
        observation = self.observation(
            query,
            [{"category": "alpha", "count(*)": 6}, {"category": "alpha", "count(*)": 4}],
            columns=columns,
        )
        self.assertEqual(kinds(check_query_aggregation(observation)), [CHECK_QUERY_GROUP_UNIQUE])

    def test_an_ungrouped_aggregate_is_recomputed_exactly(self):
        query = self.query(aggregations=("sum(price)",), limit=1)
        columns = {"price": self.profile("price", {1: 10, 2: 10}, minimum=1, maximum=2)}
        good = self.observation(query, [{"sum(price)": 30}], collection_rows=20, columns=columns)
        self.assertEqual(kinds(check_query_aggregation(good)), [])
        bad = self.observation(query, [{"sum(price)": 31}], collection_rows=20, columns=columns)
        self.assertEqual(kinds(check_query_aggregation(bad)), [CHECK_QUERY_AGGREGATE])

    def test_an_aggregate_only_query_must_return_exactly_one_row(self):
        query = self.query(aggregations=("sum(price)",), limit=1)
        columns = {"price": self.profile("price", {1: 10}, minimum=1, maximum=1)}
        observation = self.observation(
            query, [{"sum(price)": 10}, {"sum(price)": 10}], collection_rows=10, columns=columns
        )
        self.assertIn(CHECK_QUERY_AGGREGATE, kinds(check_query_aggregation(observation)))

    def test_a_grouped_average_outside_the_column_range_is_a_violation(self):
        # The overflow class of bug (a negative mean over a non-negative column) is exactly what
        # this bound catches, without needing a cross-tabulated profile.
        query = self.query(group_by_fields=("category",), aggregations=("avg(price)",))
        columns = {"price": self.profile("price", {0: 10, 100: 10}, minimum=0, maximum=100)}
        observation = self.observation(
            query, [{"category": "alpha", "avg(price)": -5.0}], collection_rows=20, columns=columns
        )
        self.assertEqual(kinds(check_query_aggregation(observation)), [CHECK_QUERY_AGGREGATE])
        good = self.observation(
            query, [{"category": "alpha", "avg(price)": 50.0}], collection_rows=20, columns=columns
        )
        self.assertEqual(kinds(check_query_aggregation(good)), [])

    def test_rows_must_be_ordered_by_the_requested_field(self):
        query = self.query(order_by=(OrderByField("category", "asc"),))
        observation = self.observation(
            query, [{"category": "beta"}, {"category": "alpha"}], collection_rows=None
        )
        self.assertEqual(kinds(check_query_aggregation(observation)), [CHECK_QUERY_ORDER])
        ordered = self.observation(
            query, [{"category": "alpha"}, {"category": "beta"}], collection_rows=None
        )
        self.assertEqual(kinds(check_query_aggregation(ordered)), [])

    def test_paged_group_window_is_checked_against_the_wider_request(self):
        paged = self.query(
            group_by_fields=("category",),
            aggregations=("count(*)",),
            order_by=(OrderByField("category", "asc"),),
            offset=1,
            limit=2,
        )
        unpaged = replace(paged, offset=None, limit=3)
        paged_rows = [
            {"category": "beta", "count(*)": 1},
            {"category": "gamma", "count(*)": 1},
        ]
        unpaged_rows = [
            {"category": "alpha", "count(*)": 1},
            {"category": "beta", "count(*)": 1},
            {"category": "gamma", "count(*)": 1},
        ]
        self.assertEqual(
            kinds(
                check_query_window(
                    self.observation(paged, paged_rows, collection_rows=None),
                    self.observation(unpaged, unpaged_rows, collection_rows=None),
                )
            ),
            [],
        )
        drifted = [
            {"category": "alpha", "count(*)": 1},
            {"category": "beta", "count(*)": 1},
        ]
        self.assertEqual(
            kinds(
                check_query_window(
                    self.observation(paged, drifted, collection_rows=None),
                    self.observation(unpaged, unpaged_rows, collection_rows=None),
                )
            ),
            [CHECK_QUERY_WINDOW],
        )

    def test_a_paged_grouped_query_gets_a_companion_only_when_ordered(self):
        paged = self.query(
            group_by_fields=("category",),
            aggregations=("count(*)",),
            order_by=(OrderByField("category", "asc"),),
            offset=2,
            limit=3,
        )
        companion = query_group_companion_for(paged, MILVUS_VOCABULARY)
        self.assertIsNotNone(companion)
        self.assertEqual((companion.offset, companion.limit), (None, 5))
        unordered = replace(paged, order_by=())
        self.assertIsNone(query_group_companion_for(unordered, MILVUS_VOCABULARY))

    def test_a_group_key_predicate_is_evaluable_per_group(self):
        # A predicate that reads only the grouping key is constant inside a group, so the profile
        # still answers the count -- and a group the predicate rejects must not be returned.
        query = self.query(
            filter=Filter("category", "==", "alpha"),
            group_by_fields=("category",),
            aggregations=("count(*)",),
        )
        columns = {"category": self.profile("category", {"alpha": 6, "beta": 4})}
        good = self.observation(query, [{"category": "alpha", "count(*)": 6}], columns=columns)
        self.assertEqual(kinds(check_query_aggregation(good)), [])
        wrong = self.observation(query, [{"category": "alpha", "count(*)": 5}], columns=columns)
        self.assertEqual(kinds(check_query_aggregation(wrong)), [CHECK_QUERY_AGGREGATE])
        leaked = self.observation(query, [{"category": "beta", "count(*)": 4}], columns=columns)
        self.assertEqual(kinds(check_query_aggregation(leaked)), [CHECK_QUERY_AGGREGATE])

    def test_a_filtered_query_keeps_the_exact_checks_silent(self):
        # The profile describes the whole collection; a predicate changes the population, so the
        # exact relations are not knowable client-side.
        query = self.query(
            filter=Filter("year", "gt", 1),
            group_by_fields=("category",),
            aggregations=("count(*)",),
        )
        columns = {"category": self.profile("category", {"alpha": 6, "beta": 4})}
        observation = self.observation(
            query, [{"category": "alpha", "count(*)": 99}], columns=columns
        )
        self.assertEqual(kinds(check_query_aggregation(observation)), [])


class TemplateEquivalenceTests(unittest.TestCase):
    """A templated filter must answer exactly like its inline spelling."""

    def templated(self, **overrides) -> QuerySpec:
        values = {
            "kind": QueryKind.VECTOR,
            "filter": Filter("year", "gt", 1),
            "filter_template": FilterTemplate((TemplateSlot(0, "p0"),)),
            "output_fields": ("year",),
        }
        values.update(overrides)
        return spec(**values)

    def literal(self, query: QuerySpec) -> QuerySpec:
        return replace(query, filter_template=None)

    def test_identical_search_ids_pass(self):
        query = self.templated()
        rows = [row(1, 0.9), row(2, 0.8)]
        self.assertEqual(
            kinds(
                check_template_equivalence(
                    obs_of(query, rows), obs_of(self.literal(query), rows)
                )
            ),
            [],
        )

    def test_a_different_search_answer_is_reported(self):
        query = self.templated()
        left = obs_of(query, [row(1, 0.9), row(2, 0.8)])
        right = obs_of(self.literal(query), [row(1, 0.9), row(3, 0.7)])
        self.assertEqual(kinds(check_template_equivalence(left, right)), [CHECK_TEMPLATE])

    def test_query_rows_are_compared_as_a_multiset(self):
        # A query/aggregation answer's order is not promised without an explicit ordering, so the
        # same rows in a different order are the same answer.
        query = self.templated(kind=QueryKind.QUERY, limit=5)
        left = obs_of(query, [{"category": "a"}, {"category": "b"}], collection_rows=10)
        right = obs_of(
            self.literal(query), [{"category": "b"}, {"category": "a"}], collection_rows=10
        )
        self.assertEqual(kinds(check_template_equivalence(left, right)), [])

    def test_a_missing_row_is_reported(self):
        query = self.templated(kind=QueryKind.QUERY, limit=5)
        left = obs_of(query, [{"category": "a"}, {"category": "b"}], collection_rows=10)
        right = obs_of(self.literal(query), [{"category": "a"}], collection_rows=10)
        self.assertEqual(kinds(check_template_equivalence(left, right)), [CHECK_TEMPLATE])


class SearchAggregationTests(unittest.TestCase):
    """The faceted-search checks: the response's own arithmetic, then the cross-endpoint replay."""

    def plan(self, **overrides):
        values = {
            "fields": ("category",),
            "size": 8,
            "metrics": (AggregationMetric("m0", "avg", "year"),),
            "top_hits": AggregationTopHits(size=20),
        }
        values.update(overrides)
        return SearchAggregation(**values)

    def query(self, **overrides) -> QuerySpec:
        values = {
            "kind": QueryKind.SEARCH_AGG,
            "search_aggregation": self.plan(),
            "output_fields": ("category",),
        }
        values.update(overrides)
        return spec(**values)

    def bucket(self, value="alpha", count=3, hits=None, metrics=None, subs=(), query=None):
        query = query or self.query()
        plan = query.search_aggregation
        if hits is None:
            # A well-formed bucket returns ``min(count, window)`` hits, so the default models the
            # response the server is expected to send; a test that wants a mismatch passes ``hits``.
            hits = [self.hit(index + 1, value=value) for index in range(count)]
        if metrics is None:
            metrics = {metric.alias: 1.0 for metric in plan.metrics}
        return {
            "key": [
                {"fieldName": field, "fieldId": 100 + index, "value": actual}
                for index, (field, actual) in enumerate(
                    zip(plan.fields, (value,) if not isinstance(value, tuple) else value)
                )
            ],
            "count": count,
            "metrics": dict(metrics),
            "hits": list(hits),
            "subGroups": list(subs),
        }

    def hit(self, row_id=1, value="alpha", score=0.9, **fields):
        payload = {"id": row_id, "distance": score, "category": value}
        payload.update(fields)
        return payload

    def observation(self, buckets, *, query=None, agg_topks=None, columns=None, collection_rows=None):
        query = query or self.query()
        return Observation(
            query=query,
            rows=[],
            collection_rows=collection_rows,
            vocabulary=MILVUS_VOCABULARY,
            columns=columns or {},
            payload={
                "code": 0,
                "data": [{"buckets": list(buckets)}],
                "aggTopks": [len(buckets)] if agg_topks is None else agg_topks,
            },
        )

    def profile(self, field: str, counts: dict) -> ColumnProfile:
        return ColumnProfile(
            field=field,
            values=tuple(counts),
            distinct=len(counts),
            sampled=sum(counts.values()),
            counts=dict(counts),
        )

    def test_a_consistent_response_passes(self):
        buckets = [
            self.bucket("alpha", count=2, hits=[self.hit(1), self.hit(2, score=0.5)]),
            self.bucket("beta", count=1, hits=[self.hit(3, value="beta")], metrics={"m0": 3}),
        ]
        self.assertEqual(check_search_aggregation(self.observation(buckets)), [])

    def test_an_empty_result_is_a_valid_shape(self):
        self.assertEqual(check_search_aggregation(self.observation([], agg_topks=[0])), [])

    def test_agg_topks_must_match_the_bucket_blocks(self):
        observation = self.observation([self.bucket()], agg_topks=[2])
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_SHAPE])

    def test_a_bucket_page_cannot_exceed_its_size(self):
        buckets = [self.bucket(value) for value in ("a", "b", "c")]
        observation = self.observation(buckets, query=self.query(search_aggregation=self.plan(size=2)))
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_BUCKET_BOUND])

    def test_duplicate_bucket_keys_are_reported(self):
        observation = self.observation([self.bucket("alpha"), self.bucket("alpha")])
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_KEY_UNIQUE])

    def test_a_count_above_the_profiled_cardinality_is_reported(self):
        columns = {"category": self.profile("category", {"alpha": 2, "beta": 9})}
        observation = self.observation(
            [self.bucket("alpha", count=5, metrics={})],
            query=self.query(search_aggregation=self.plan(metrics=())),
            columns=columns,
            collection_rows=11,
        )
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_COUNT_BOUND])

    def test_sum_must_equal_avg_times_count(self):
        query = self.query(
            search_aggregation=self.plan(
                metrics=(
                    AggregationMetric("a", "avg", "year"),
                    AggregationMetric("s", "sum", "year"),
                )
            )
        )
        observation = self.observation(
            [self.bucket("alpha", count=4, metrics={"a": 2.0, "s": 7.0})], query=query
        )
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_METRIC])

    def test_a_sum_and_an_average_over_different_fields_are_not_compared(self):
        # sum(price) and avg(doc_id) are unrelated numbers; pairing them by position was a false
        # invariant (found on a live run, fixed here).
        query = self.query(
            search_aggregation=self.plan(
                metrics=(
                    AggregationMetric("s", "sum", "price"),
                    AggregationMetric("a", "avg", "year"),
                )
            )
        )
        observation = self.observation(
            [self.bucket("alpha", count=10, metrics={"s": 1000, "a": 4})], query=query
        )
        self.assertEqual(kinds(check_search_aggregation(observation)), [])

    def test_a_count_metric_must_equal_the_bucket_count(self):
        query = self.query(
            search_aggregation=self.plan(metrics=(AggregationMetric("n", "count", "year"),))
        )
        observation = self.observation(
            [self.bucket("alpha", count=4, metrics={"n": 3})], query=query
        )
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_METRIC])

    def test_hit_count_must_be_the_visible_part_of_the_bucket(self):
        observation = self.observation([self.bucket("alpha", count=3, hits=[self.hit(1)])])
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_HITS])

    def test_a_hit_outside_its_bucket_key_is_reported(self):
        observation = self.observation(
            [self.bucket("alpha", count=1, hits=[self.hit(1, value="beta")])]
        )
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_HITS])

    def test_hits_must_follow_the_requested_sort(self):
        query = self.query(
            search_aggregation=self.plan(
                metrics=(),
                top_hits=AggregationTopHits(size=5, sort=(AggregationSort("year", "desc"),)),
            )
        )
        hits = [self.hit(1, year=2020), self.hit(2, year=2024)]
        observation = self.observation([self.bucket("alpha", count=2, hits=hits, metrics={})], query=query)
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_HITS])

    def test_a_multi_key_sort_is_checked_lexicographically(self):
        # The second key only orders rows whose first key ties; a page whose second key is not
        # globally monotone is still correctly sorted.
        query = self.query(
            search_aggregation=self.plan(
                metrics=(),
                top_hits=AggregationTopHits(
                    size=5,
                    sort=(AggregationSort("doc_id", "asc"), AggregationSort("year", "asc")),
                ),
            )
        )
        hits = [
            self.hit(1, doc_id=1, year=2020),
            self.hit(2, doc_id=1, year=2024),
            self.hit(3, doc_id=2, year=1999),
        ]
        observation = self.observation([self.bucket("alpha", count=3, hits=hits, metrics={})], query=query)
        self.assertEqual(kinds(check_search_aggregation(observation)), [])

    def test_buckets_must_follow_the_requested_order(self):
        query = self.query(
            search_aggregation=self.plan(metrics=(), order=(AggregationOrder("_key", "desc"),))
        )
        buckets = [self.bucket("alpha", metrics={}), self.bucket("beta", metrics={})]
        observation = self.observation(buckets, query=query)
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_ORDER])

    def test_null_key_bucket_may_omit_numeric_metrics(self):
        bucket = self.bucket(value=None, count=1, metrics={})
        observation = self.observation([bucket])
        self.assertNotIn(CHECK_AGG_METRIC, kinds(check_search_aggregation(observation)))

    def test_a_sub_level_cannot_hold_more_than_its_parent(self):
        query = self.query(
            search_aggregation=self.plan(
                metrics=(),
                sub=SearchAggregation(
                    fields=("year",), size=3, top_hits=AggregationTopHits(size=2)
                ),
            )
        )
        sub_hits = [{"id": 10, "distance": 0.9, "year": 2024}, {"id": 11, "distance": 0.8, "year": 2024}]
        subs = [
            {
                "key": [{"fieldName": "year", "value": 2024}],
                "count": 9,
                "metrics": {},
                "hits": sub_hits,
                "subGroups": [],
            }
        ]
        observation = self.observation(
            [self.bucket("alpha", count=3, metrics={}, subs=subs)], query=query
        )
        self.assertEqual(kinds(check_search_aggregation(observation)), [CHECK_AGG_SHAPE])

    # -- cross-endpoint replay -------------------------------------------------------------
    def companion(self, rows, aggregations=("count(*)", "avg(year)")):
        query = spec(
            kind=QueryKind.QUERY,
            search_aggregation=None,
            group_by_fields=("category",),
            aggregations=aggregations,
            limit=0,
            offset=None,
        )
        return Observation(query=query, rows=list(rows), vocabulary=MILVUS_VOCABULARY)

    def test_a_saturated_page_must_match_the_query_endpoint(self):
        columns = {"category": self.profile("category", {"alpha": 2, "beta": 1})}
        observation = self.observation(
            [self.bucket("alpha", count=2, hits=[self.hit(1), self.hit(2)], metrics={"m0": 3.0})],
            columns=columns,
            collection_rows=3,
        )
        companion = self.companion(
            [{"category": "alpha", "count(*)": 2, "avg(year)": 3.0}]
        )
        self.assertEqual(check_aggregation_matches_query(observation, companion), [])

    def test_a_bucket_that_disagrees_with_the_query_is_reported(self):
        columns = {"category": self.profile("category", {"alpha": 2, "beta": 1})}
        observation = self.observation(
            [self.bucket("alpha", count=2, hits=[self.hit(1), self.hit(2)], metrics={"m0": 3.0})],
            columns=columns,
            collection_rows=3,
        )
        companion = self.companion(
            [{"category": "alpha", "count(*)": 3, "avg(year)": 3.0}]
        )
        self.assertEqual(
            kinds(check_aggregation_matches_query(observation, companion)),
            [CHECK_AGG_MATCHES_QUERY],
        )

    def test_a_truncated_window_keeps_the_replay_silent(self):
        columns = {"category": self.profile("category", {"alpha": 50, "beta": 1})}
        observation = self.observation(
            [self.bucket("alpha", count=5, hits=[], metrics={})],
            query=self.query(search_aggregation=self.plan(metrics=(), top_hits=AggregationTopHits(size=20))),
            columns=columns,
            collection_rows=51,
        )
        companion = self.companion([{"category": "alpha", "count(*)": 50, "avg(year)": 1.0}])
        self.assertEqual(check_aggregation_matches_query(observation, companion), [])

    def test_the_replay_needs_a_complete_profile(self):
        observation = self.observation([self.bucket("alpha", count=2)], collection_rows=3)
        companion = self.companion([{"category": "alpha", "count(*)": 2, "avg(year)": 3.0}])
        self.assertEqual(check_aggregation_matches_query(observation, companion), [])


class FtsOracleTests(unittest.TestCase):
    """Containment/count/set equality against a synthetic token index."""

    def profile(self, **overrides) -> TextProfile:
        values = {
            "field": "text",
            "sparse_field": "text_sparse",
            "documents": 3,
            "token_ids": {
                "wireless": frozenset({1, 2}),
                "camera": frozenset({2, 3}),
            },
            "id_tokens": {1: ("wireless",), 2: ("wireless", "camera"), 3: ("camera",)},
        }
        values.update(overrides)
        return TextProfile(**values)

    def observation(self, rows, *, limit=2, predicate=None, profile=None) -> Observation:
        query = spec(
            kind=QueryKind.FTS,
            text="wireless camera",
            text_field="text",
            vector_field="text_sparse",
            vector=[],
            limit=limit,
            metric="BM25",
            filter=predicate,
        )
        return Observation(
            query=query,
            rows=rows,
            vocabulary=MILVUS_VOCABULARY,
            text_profiles={"text": profile or self.profile()},
        )

    def test_containment_and_count_hold(self):
        observation = self.observation([row(1, 5.0), row(2, 4.0)])
        self.assertEqual(check_fts_response(observation), [])

    def test_an_id_outside_the_union_is_a_containment_violation(self):
        observation = self.observation([row(1, 5.0), row(9, 4.0)])
        violations = check_fts_response(observation)
        self.assertIn(CHECK_FTS_CONTAINMENT, {violation.kind for violation in violations})

    def test_a_short_page_is_a_count_violation(self):
        observation = self.observation([row(1, 5.0)], limit=2)
        violations = check_fts_response(observation)
        self.assertIn(CHECK_FTS_COUNT, {violation.kind for violation in violations})

    def test_set_equality_applies_once_limit_covers_df(self):
        observation = self.observation([row(1, 5.0), row(2, 4.0)], limit=2)
        self.assertEqual(check_fts_response(observation), [])
        # limit >= df and only one id returned: set equality must notice.
        observation = self.observation([row(1, 5.0)], limit=5)
        violations = check_fts_response(observation)
        self.assertIn(CHECK_FTS_SET, {violation.kind for violation in violations})

    def test_a_filter_silences_count_and_set_but_not_containment(self):
        observation = self.observation(
            [row(1, 5.0)], limit=2, predicate=Filter("year", ">", 10)
        )
        self.assertEqual(check_fts_response(observation), [])

    def test_no_profile_means_silence(self):
        observation = self.observation([row(9, 1.0)], profile=self.profile(token_ids={}))
        self.assertEqual(check_fts_response(observation), [])

    def test_fts_gets_a_text_match_query_companion(self):
        query = spec(
            kind=QueryKind.FTS,
            text="wireless camera",
            text_field="text",
            vector_field="text_sparse",
            vector=[],
            limit=5,
            metric="BM25",
        )
        companion = fts_text_companion_for(query)
        self.assertEqual(companion.kind, QueryKind.QUERY)
        self.assertEqual(companion.limit, 0)
        self.assertEqual(companion.text_predicate, TextPredicate("text", "wireless camera"))

    def test_fts_ids_must_agree_with_the_text_match_query(self):
        fts_query = spec(
            kind=QueryKind.FTS,
            text="wireless camera",
            text_field="text",
            vector_field="text_sparse",
            vector=[],
            limit=5,
            metric="BM25",
        )
        query_query = spec(
            kind=QueryKind.QUERY,
            vector=[],
            vector_field="",
            limit=0,
            text_predicate=TextPredicate("text", "wireless camera"),
        )
        fts = obs_of(fts_query, [row(1, 1.0), row(2, 0.9)])
        query = obs_of(query_query, [{"id": 1}, {"id": 2}])
        self.assertEqual(check_fts_text_match(fts, query), [])
        missing = obs_of(fts_query, [row(1, 1.0)])
        self.assertIn(CHECK_FTS_TEXT_MATCH, kinds(check_fts_text_match(missing, query)))


class TextPredicateOracleTests(unittest.TestCase):
    """TEXT_MATCH/PHRASE_MATCH containment and exact-set checks."""

    def profile(self) -> TextProfile:
        return TextProfile(
            field="text",
            sparse_field="text_sparse",
            documents=3,
            token_ids={
                "wireless": frozenset({1, 2}),
                "camera": frozenset({2, 3}),
            },
            id_tokens={1: ("wireless",), 2: ("wireless", "camera"), 3: ("camera",)},
        )

    def observation(self, rows, predicate: TextPredicate, *, limit=5, filter=None):
        return Observation(
            query=spec(
                kind=QueryKind.QUERY,
                filter=filter,
                text_predicate=predicate,
                limit=limit,
            ),
            rows=list(rows),
            vocabulary=MILVUS_VOCABULARY,
            text_profiles={"text": self.profile()},
        )

    def test_text_match_is_exact_when_the_page_covers_the_union(self):
        observation = self.observation(
            [row(1, 0.9), row(2, 0.8)],
            TextPredicate("text", "wireless"),
        )
        self.assertEqual(check_text_predicate(observation), [])

    def test_an_id_outside_the_union_is_a_containment_violation(self):
        observation = self.observation(
            [row(1, 0.9), row(9, 0.8)],
            TextPredicate("text", "wireless"),
        )
        self.assertIn(CHECK_TEXT_MATCH, kinds(check_text_predicate(observation)))

    def test_a_missing_id_is_a_set_violation_when_the_page_covers_df(self):
        observation = self.observation(
            [row(1, 0.9)],
            TextPredicate("text", "wireless"),
        )
        self.assertIn(CHECK_TEXT_MATCH_COUNT, kinds(check_text_predicate(observation)))

    def test_a_scalar_filter_only_leaves_containment(self):
        observation = self.observation(
            [row(1, 0.9)],
            TextPredicate("text", "wireless"),
            filter=Filter("year", ">", 10),
        )
        self.assertEqual(check_text_predicate(observation), [])

    def test_phrase_containment_uses_the_token_union(self):
        observation = self.observation(
            [row(1, 0.9), row(9, 0.8)],
            TextPredicate("text", "wireless camera", slop=0),
        )
        self.assertIn(CHECK_PHRASE_MATCH, kinds(check_text_predicate(observation)))

    def test_phrase_slop_zero_is_exact_against_adjacent_pairs(self):
        observation = self.observation(
            [row(2, 0.9)],
            TextPredicate("text", "wireless camera", slop=0),
        )
        self.assertEqual(check_text_predicate(observation), [])
        missing = self.observation(
            [row(1, 0.9)],
            TextPredicate("text", "wireless camera", slop=0),
        )
        self.assertIn(CHECK_PHRASE_MATCH, kinds(check_text_predicate(missing)))

    def test_no_profile_means_silence(self):
        observation = self.observation(
            [row(9, 0.8)],
            TextPredicate("text", "wireless"),
        )
        observation = Observation(
            query=observation.query,
            rows=observation.rows,
            vocabulary=observation.vocabulary,
            text_profiles={},
        )
        self.assertEqual(check_text_predicate(observation), [])


class AnalyzerOracleTests(unittest.TestCase):
    """Token-stream shape/offset checks and the flag-toggle companions."""

    def query(self, **overrides):
        values = {
            "query_id": "q-analyzer",
            "kind": QueryKind.ANALYZER,
            "phase": Phase.RANDOM,
            "collection": "demo",
            "vector_field": "",
            "vector": [],
            "limit": 0,
            "metric": "",
            "analyzer_texts": ("Foxes running",),
            "analyzer_field": "text",
            "with_detail": True,
            "with_hash": False,
        }
        values.update(overrides)
        return QuerySpec(**values)

    def observation(self, results, query=None) -> Observation:
        return Observation(
            query=query or self.query(),
            payload={"code": 0, "data": {"results": results}},
            vocabulary=MILVUS_VOCABULARY,
        )

    def tokens(self, **overrides):
        token = {
            "token": "fox",
            "startOffset": 0,
            "endOffset": 5,
            "position": 0,
            "positionLength": 1,
        }
        token.update(overrides)
        return token

    def test_a_well_formed_response_passes(self):
        results = [{"tokens": [self.tokens()]}]
        self.assertEqual(check_analyzer_response(self.observation(results)), [])

    def test_a_result_per_text_is_required(self):
        query = self.query(analyzer_texts=("one", "two"))
        results = [{"tokens": []}]
        violations = check_analyzer_response(self.observation(results, query))
        self.assertEqual([violation.kind for violation in violations], [CHECK_ANALYZER_SHAPE])

    def test_offsets_are_utf8_byte_offsets(self):
        # Two Chinese characters are six UTF-8 bytes; a span past six is impossible.
        chinese = self.query(analyzer_texts=("无线",))
        good = self.observation(
            [{"tokens": [self.tokens(token="无线", startOffset=0, endOffset=6)]}], chinese
        )
        self.assertEqual(check_analyzer_response(good), [])
        bad = self.observation(
            [{"tokens": [self.tokens(token="无线", startOffset=0, endOffset=7)]}], chinese
        )
        violations = check_analyzer_response(bad)
        self.assertEqual([violation.kind for violation in violations], [CHECK_ANALYZER_OFFSETS])

    def test_an_empty_text_has_no_tokens(self):
        token = self.tokens(startOffset=0, endOffset=0)
        observation = Observation(
            query=self.query(analyzer_texts=("",)),
            payload={"code": 0, "data": {"results": [{"tokens": [token]}]}},
            vocabulary=MILVUS_VOCABULARY,
        )
        violations = check_analyzer_response(observation)
        self.assertEqual([violation.kind for violation in violations], [CHECK_ANALYZER_SHAPE])

    def test_a_detail_field_is_required_when_with_detail_is_set(self):
        token = {"token": "fox", "startOffset": 0, "endOffset": 5}
        violations = check_analyzer_response(self.observation([{"tokens": [token]}]))
        self.assertEqual([violation.kind for violation in violations], [CHECK_ANALYZER_SHAPE])

    def test_toggling_detail_keeps_the_token_sequence(self):
        primary = self.observation([{"tokens": [self.tokens()]}])
        companion_query = replace(primary.query, with_detail=False)
        companion = Observation(
            query=companion_query,
            payload={"code": 0, "data": {"results": [{"tokens": [{"token": "fox"}]}]}},
            vocabulary=MILVUS_VOCABULARY,
        )
        self.assertEqual(
            check_analyzer_equivalence(primary, companion, CHECK_ANALYZER_DETAIL), []
        )

    def test_a_toggle_that_changes_tokens_is_a_violation(self):
        primary = self.observation([{"tokens": [self.tokens()]}])
        companion_query = replace(primary.query, with_detail=False)
        companion = Observation(
            query=companion_query,
            payload={"code": 0, "data": {"results": [{"tokens": [{"token": "run"}]}]}},
            vocabulary=MILVUS_VOCABULARY,
        )
        violations = check_analyzer_equivalence(primary, companion, CHECK_ANALYZER_DETAIL)
        self.assertEqual([violation.kind for violation in violations], [CHECK_ANALYZER_DETAIL])

    def test_repeatability_compares_the_whole_token(self):
        query = self.query(with_detail=False, with_hash=True)
        left = self.observation([{"tokens": [{"token": "fox", "hash": 7}]}], query)
        right = self.observation([{"tokens": [{"token": "fox", "hash": 8}]}], query)
        violations = check_analyzer_equivalence(left, right, CHECK_ANALYZER_REPEAT, exact=True)
        self.assertEqual([violation.kind for violation in violations], [CHECK_ANALYZER_REPEAT])

    def test_companions_are_the_two_toggles_plus_the_identical_request(self):
        companions = analyzer_companions_for(self.query(with_hash=True))
        self.assertEqual(
            [name for name, _ in companions],
            [CHECK_ANALYZER_DETAIL, CHECK_ANALYZER_HASH, CHECK_ANALYZER_REPEAT],
        )
        self.assertFalse(companions[0][1].with_detail)
        self.assertFalse(companions[1][1].with_hash)


class FilterEquivalenceTests(unittest.TestCase):
    def test_rewrites_must_select_the_same_ids(self):
        query = spec(kind=QueryKind.QUERY, limit=0)
        original = obs_of(query, [{"id": 1}, {"id": 2}])
        same = obs_of(query, [{"id": 2}, {"id": 1}])
        different = obs_of(query, [{"id": 1}])
        self.assertEqual(check_filter_equivalence(original, same), [])
        self.assertIn(
            CHECK_FILTER_EQUIVALENCE,
            kinds(check_filter_equivalence(original, different)),
        )


if __name__ == "__main__":
    unittest.main()
