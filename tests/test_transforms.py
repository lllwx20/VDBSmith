"""Unit tests for the pure transformations behind the mutation rules."""

from __future__ import annotations

import unittest

from vdbsmith import transforms
from vdbsmith.adapters import ADAPTERS
from vdbsmith.models import (
    AggregationMetric,
    AggregationTopHits,
    Filter,
    FilterTemplate,
    HybridSubRequest,
    Phase,
    QueryKind,
    QuerySpec,
    RerankSpec,
    SearchAggregation,
    TemplateSlot,
    TextPredicate,
)

VOCABULARY = ADAPTERS["milvus"].vocabulary
ADAPTER = ADAPTERS["milvus"]()


def query(**overrides) -> QuerySpec:
    base = {
        "query_id": "q-parent",
        "kind": QueryKind.VECTOR,
        "phase": Phase.RANDOM,
        "collection": "demo",
        "vector_field": "embedding",
        "vector": [0.1, 0.2],
        "limit": 5,
        "metric": "COSINE",
    }
    base.update(overrides)
    return QuerySpec(**base)


def assert_serializes(test: unittest.TestCase, transformed: QuerySpec) -> None:
    request = ADAPTER.serialize(transformed)
    test.assertEqual(request.method, "POST")
    test.assertTrue(request.path)


class TemplateAndFilterTransformTests(unittest.TestCase):
    def test_literalize_template_drops_only_the_template(self):
        parent = query(
            filter=Filter("year", "gt", 3),
            filter_template=FilterTemplate((TemplateSlot(0, "p0"),)),
        )
        child = transforms.literalize_template(parent)
        self.assertIsNotNone(child)
        self.assertIsNone(child.filter_template)
        self.assertEqual(child.filter, parent.filter)
        self.assertEqual(transforms.literalize_template(query()), None)

    def test_replace_filter_drops_a_stale_template(self):
        parent = query(
            filter=Filter("year", "gt", 3),
            filter_template=FilterTemplate((TemplateSlot(0, "p0"),)),
        )
        child = transforms.replace_filter(parent, Filter("year", "lt", 10))
        self.assertEqual(child.filter, Filter("year", "lt", 10))
        self.assertIsNone(child.filter_template)


class WindowTransformTests(unittest.TestCase):
    def test_limit_decrement_only_applies_to_a_plain_row_page(self):
        child = transforms.limit_decrement(query(limit=5))
        self.assertEqual(child.limit, 4)
        self.assertIsNone(transforms.limit_decrement(query(limit=1)))
        self.assertIsNone(transforms.limit_decrement(query(limit=5, offset=1)))
        self.assertIsNone(transforms.limit_decrement(query(limit=5, group_by="category")))
        self.assertIsNone(
            transforms.limit_decrement(query(kind=QueryKind.SEARCH_AGG, limit=5))
        )

    def test_unpaginate_widens_to_the_offset_window(self):
        child = transforms.unpaginate(query(offset=3, limit=5), VOCABULARY)
        self.assertEqual(child.offset, None)
        self.assertEqual(child.limit, 8)
        self.assertIsNone(transforms.unpaginate(query(limit=5), VOCABULARY))
        self.assertIsNone(transforms.unpaginate(query(offset=3, limit=5, group_by="category"), VOCABULARY))

    def test_group_unpaginate_keeps_the_grouping(self):
        parent = query(group_by="category", group_size=2, offset=2, limit=3)
        child = transforms.group_unpaginate(parent, VOCABULARY)
        self.assertEqual(child.offset, None)
        self.assertEqual(child.limit, 5)
        self.assertEqual(child.group_by, "category")
        self.assertIsNone(transforms.group_unpaginate(query(offset=2, limit=3), VOCABULARY))

    def test_ungroup_widens_the_limit_by_the_group_size(self):
        parent = query(group_by="category", group_size=3, limit=4, offset=None)
        child = transforms.ungroup(parent, VOCABULARY)
        self.assertIsNone(child.group_by)
        self.assertIsNone(child.group_size)
        self.assertEqual(child.limit, 12)

    def test_query_group_unpaginate_does_not_require_an_ordering(self):
        parent = query(
            kind=QueryKind.QUERY,
            group_by_fields=("category",),
            aggregations=("count(*)",),
            order_by=(),
            offset=2,
            limit=3,
        )
        child = transforms.query_group_unpaginate(parent, VOCABULARY)
        self.assertIsNotNone(child)
        self.assertEqual(child.offset, None)
        self.assertEqual(child.limit, 5)
        self.assertIsNone(
            transforms.query_group_unpaginate(
                query(kind=QueryKind.QUERY, offset=2, limit=3), VOCABULARY
            )
        )

    def test_fts_unpaginate_removes_the_offset(self):
        parent = query(
            kind=QueryKind.FTS,
            text="book",
            text_field="text",
            vector_field="text_sparse",
            vector=[],
            metric="BM25",
            offset=2,
            limit=5,
        )
        child = transforms.fts_unpaginate(parent)
        self.assertEqual(child.offset, None)
        self.assertIsNone(transforms.fts_unpaginate(query(kind=QueryKind.FTS)))


class CrossEndpointTransformTests(unittest.TestCase):
    def test_search_to_query_keeps_only_the_filter(self):
        parent = query(
            kind=QueryKind.FILTERED_VECTOR,
            filter=Filter("year", "gt", 3),
        )
        child = transforms.search_to_query(parent, VOCABULARY)
        self.assertIsNotNone(child)
        self.assertIs(child.kind, QueryKind.QUERY)
        self.assertEqual(child.filter, parent.filter)
        self.assertEqual(child.limit, 0)
        self.assertEqual(child.vector, [])
        self.assertEqual(child.output_fields, ("id",))
        assert_serializes(self, child)
        self.assertIsNone(transforms.search_to_query(query(filter=None), VOCABULARY))
        self.assertIsNone(
            transforms.search_to_query(query(filter=Filter("year", "gt", 3), negative="topk_zero"), VOCABULARY)
        )

    def test_hybrid_sub_to_search_replays_one_dense_sub_request(self):
        parent = query(
            kind=QueryKind.HYBRID,
            vector_field="",
            vector=[],
            limit=10,
            metric="",
            sub_requests=(HybridSubRequest("embedding", [0.1, 0.2], 5),),
            rerank=RerankSpec("rrf", {"k": 60}),
        )
        child = transforms.hybrid_sub_to_search(parent, 0, {"embedding": "COSINE"})
        self.assertIsNotNone(child)
        self.assertIs(child.kind, QueryKind.VECTOR)
        self.assertEqual(child.vector_field, "embedding")
        self.assertEqual(child.limit, 5)
        self.assertEqual(child.rerank, None)
        self.assertEqual(child.sub_requests, ())
        assert_serializes(self, child)

    def test_search_agg_to_query_agg_reuses_the_grouping_and_numeric_metrics(self):
        parent = query(
            kind=QueryKind.SEARCH_AGG,
            search_aggregation=SearchAggregation(
                fields=("category",),
                size=10,
                metrics=(AggregationMetric("avg_price", "avg", "price"),),
                top_hits=AggregationTopHits(10),
            ),
        )
        child = transforms.search_agg_to_query_agg(
            parent, VOCABULARY, {"price": "int", "category": "string"}
        )
        self.assertIsNotNone(child)
        self.assertIs(child.kind, QueryKind.QUERY)
        self.assertEqual(child.group_by_fields, ("category",))
        self.assertEqual(child.aggregations, ("count(*)", "avg(price)"))
        self.assertEqual(child.limit, 0)
        assert_serializes(self, child)

    def test_fts_to_text_match_becomes_a_scalar_query(self):
        parent = query(
            kind=QueryKind.FTS,
            text="book",
            text_field="text",
            vector_field="text_sparse",
            vector=[],
            metric="BM25",
            limit=0,
        )
        child = transforms.fts_to_text_match(parent, VOCABULARY)
        self.assertIsNotNone(child)
        self.assertIs(child.kind, QueryKind.QUERY)
        self.assertEqual(child.text_predicate, TextPredicate("text", "book"))
        self.assertEqual(child.limit, 0)
        assert_serializes(self, child)


class AnalyzerAndFacetTransformTests(unittest.TestCase):
    def test_analyzer_flags_toggle_without_touching_the_text(self):
        parent = query(
            kind=QueryKind.ANALYZER,
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            analyzer_texts=("hello",),
            analyzer_field="text",
        )
        detail = transforms.toggle_analyzer_flag(parent, "detail")
        self.assertIsNotNone(detail)
        self.assertTrue(detail.with_detail)
        self.assertFalse(detail.with_hash)
        hashed = transforms.toggle_analyzer_flag(parent, "hash")
        self.assertIsNotNone(hashed)
        self.assertTrue(hashed.with_hash)
        self.assertIsNone(transforms.toggle_analyzer_flag(query(), "detail"))
        self.assertIsNone(transforms.toggle_analyzer_flag(parent, "unknown"))


if __name__ == "__main__":
    unittest.main()
