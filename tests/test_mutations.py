"""Unit tests for the companion-derived mutation registry."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from support import make_state

from vdbsmith.adapters import ADAPTERS
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import (
    AggregationMetric,
    AggregationTopHits,
    And,
    Filter,
    FilterTemplate,
    HybridSubRequest,
    Phase,
    QueryKind,
    QuerySpec,
    RerankSpec,
    SearchAggregation,
    TemplateSlot,
)
from vdbsmith.mutations import (
    DEFAULT_MUTATION_RULES,
    MAX_MUTATION_ATTEMPTS,
    MutationContext,
    MutationRegistry,
)

VOCABULARY = ADAPTERS["milvus"].vocabulary
ADAPTER = ADAPTERS["milvus"]()


def state():
    return make_state(
        vector_fields={"embedding": 4, "image_dense": 2},
        vector_metrics={"embedding": "COSINE", "image_dense": "DOT"},
        scalar_fields={"year": "int", "category": "string", "active": "bool", "price": "int"},
    )


def query(**overrides) -> QuerySpec:
    base = {
        "query_id": "q-parent",
        "kind": QueryKind.VECTOR,
        "phase": Phase.RANDOM,
        "collection": "demo",
        "vector_field": "embedding",
        "vector": [0.1, 0.2, 0.3, 0.4],
        "limit": 5,
        "metric": "COSINE",
    }
    base.update(overrides)
    return QuerySpec(**base)


def filtered() -> QuerySpec:
    return query(
        kind=QueryKind.FILTERED_VECTOR,
        filter=And((Filter("year", "gt", 3), Filter("category", "eq", "a"))),
    )


def grouped(offset: int | None = None) -> QuerySpec:
    return query(
        kind=QueryKind.FILTERED_VECTOR,
        filter=Filter("year", "gt", 3),
        group_by="category",
        group_size=2,
        offset=offset,
    )


def hybrid() -> QuerySpec:
    return query(
        kind=QueryKind.HYBRID,
        vector_field="",
        vector=[],
        limit=10,
        metric="",
        sub_requests=(HybridSubRequest("embedding", [0.1, 0.2, 0.3, 0.4], 5),),
        rerank=RerankSpec("rrf", {"k": 60}),
    )


def search_agg() -> QuerySpec:
    return query(
        kind=QueryKind.SEARCH_AGG,
        search_aggregation=SearchAggregation(
            fields=("category",),
            size=10,
            metrics=(AggregationMetric("avg_price", "avg", "price"),),
            top_hits=AggregationTopHits(10),
        ),
    )


def analyzer() -> QuerySpec:
    return query(
        kind=QueryKind.ANALYZER,
        vector_field="",
        vector=[],
        limit=0,
        metric="",
        analyzer_texts=("hello",),
        analyzer_field="text",
    )


def fts(offset: int | None = None) -> QuerySpec:
    return query(
        kind=QueryKind.FTS,
        vector_field="text_sparse",
        vector=[],
        metric="BM25",
        text="book",
        text_field="text",
        offset=offset,
    )


class MutationRegistryTests(unittest.TestCase):
    def setUp(self):
        self.state = state()
        self.generator = QueryGenerator(self.state, 7, vocabulary=VOCABULARY)
        self.registry = MutationRegistry(finalize=self.generator.finalize)
        self.context = MutationContext(VOCABULARY, self.state, Phase.RANDOM)

    def rule(self, name: str):
        return next(rule for rule in DEFAULT_MUTATION_RULES if rule.name == name)

    def apply_one(self, name: str, parent: QuerySpec):
        rule = self.rule(name)
        self.assertTrue(rule.applies(parent, self.context), name)
        child = rule.apply(parent, self.context, random.Random(11))
        self.assertIsNotNone(child, name)
        child = self.generator.finalize(
            replace(child, query_id="", parent_id=parent.query_id)
        )
        self.assertNotEqual(child.identity(), parent.identity(), name)
        self.assertEqual(child.parent_id, parent.query_id)
        self.assertRegex(child.query_id, r"^q-[0-9a-f]{16}$")
        ADAPTER.serialize(child)
        return child

    def test_rules_have_unique_names_and_positive_weights(self):
        names = [rule.name for rule in DEFAULT_MUTATION_RULES]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(rule.weight > 0 for rule in DEFAULT_MUTATION_RULES))

    def test_every_companion_delta_has_a_rule(self):
        expected = {
            "filter_rewrite",
            "template_to_literal",
            "limit_decrement",
            "unpaginate",
            "group_unpaginate",
            "ungroup",
            "query_group_unpaginate",
            "search_to_query",
            "hybrid_collapse",
            "search_agg_to_query_agg",
            "analyzer_toggle_detail",
            "analyzer_toggle_hash",
            "fts_unpaginate",
            "fts_to_text_match",
            "vector_perturb",
            "filter_redraw",
        }
        self.assertEqual({rule.name for rule in DEFAULT_MUTATION_RULES}, expected)

    def test_filter_rewrite_changes_syntax_and_keeps_the_capability(self):
        child = self.apply_one("filter_rewrite", filtered())
        self.assertNotEqual(repr(child.filter), repr(filtered().filter))

    def test_template_to_literal_drops_the_template(self):
        parent = query(
            filter=Filter("year", "gt", 3),
            filter_template=FilterTemplate((TemplateSlot(0, "p0"),)),
        )
        child = self.apply_one("template_to_literal", parent)
        self.assertIsNone(child.filter_template)

    def test_window_rules(self):
        self.assertEqual(self.apply_one("limit_decrement", query()).limit, 4)
        self.assertEqual(self.apply_one("unpaginate", query(offset=2)).limit, 7)
        self.assertEqual(self.apply_one("group_unpaginate", grouped(offset=2)).limit, 7)
        ungrouped = self.apply_one("ungroup", grouped())
        self.assertIsNone(ungrouped.group_by)
        self.assertEqual(ungrouped.limit, 10)
        query_group = query(
            kind=QueryKind.QUERY,
            group_by_fields=("category",),
            aggregations=("count(*)",),
            offset=2,
            limit=3,
        )
        self.assertEqual(self.apply_one("query_group_unpaginate", query_group).limit, 5)

    def test_cross_endpoint_rules(self):
        scalar = self.apply_one("search_to_query", filtered())
        self.assertIs(scalar.kind, QueryKind.QUERY)
        self.assertEqual(scalar.limit, 0)
        replayed = self.apply_one("hybrid_collapse", hybrid())
        self.assertIs(replayed.kind, QueryKind.VECTOR)
        self.assertEqual(replayed.limit, 5)
        aggregation = self.apply_one("search_agg_to_query_agg", search_agg())
        self.assertEqual(aggregation.group_by_fields, ("category",))

    def test_analyzer_and_fts_rules(self):
        detail = self.apply_one("analyzer_toggle_detail", analyzer())
        self.assertTrue(detail.with_detail)
        hashed = self.apply_one("analyzer_toggle_hash", analyzer())
        self.assertTrue(hashed.with_hash)
        self.assertEqual(self.apply_one("fts_unpaginate", fts(offset=2)).offset, None)
        text_match = self.apply_one("fts_to_text_match", fts())
        self.assertIs(text_match.kind, QueryKind.QUERY)
        self.assertIsNotNone(text_match.text_predicate)

    def test_a_negative_probe_is_never_a_mutation_parent(self):
        parent = replace(
            hybrid(),
            negative="rrf_k_zero",
            expected_status=(422,),
            expected_message="rrf",
        )
        self.assertIsNone(self.registry.mutate(parent, self.context, random.Random(1)))
        # A non-negative hybrid remains mutable, so the guard is not a blanket hybrid exclusion.
        self.assertIsNotNone(self.registry.mutate(hybrid(), self.context, random.Random(1)))

    def test_a_parent_with_no_applicable_rule_returns_none(self):
        parent = query(kind=QueryKind.LIFECYCLE, vector=[], vector_field="", metric="", op="flush")
        self.assertIsNone(self.registry.mutate(parent, self.context, random.Random(1)))

    def test_mutation_is_reproducible(self):
        first = self.registry.mutate(filtered(), self.context, random.Random(3))
        second = self.registry.mutate(filtered(), self.context, random.Random(3))
        self.assertEqual(first.rule, second.rule)
        self.assertEqual(first.query.to_dict(), second.query.to_dict())

    def test_an_empty_registry_returns_none(self):
        registry = MutationRegistry((), finalize=self.generator.finalize)
        self.assertIsNone(registry.mutate(query(), self.context, random.Random(0)))
        self.assertLessEqual(MAX_MUTATION_ATTEMPTS, 8)


if __name__ == "__main__":
    unittest.main()
