"""Wire-format tests for the Qdrant adapter.

These are request-shape tests, not live tests: the bodies are exactly what Qdrant 1.20's Query API
documents, and a failure means the serializer moved. The response parser is tested against the
documented shapes (``result.points`` for one search, a list of point lists for the batch endpoint).
"""

from __future__ import annotations

import json
import unittest

from vdbsmith.adapters import AdapterError, available_adapters
from vdbsmith.adapters.qdrant import (
    QDRANT_VOCABULARY,
    QdrantAdapter,
    render_qdrant_filter,
)
from vdbsmith.executor import ExecutionResult
from vdbsmith.models import (
    And,
    FacetRequest,
    Filter,
    FilterTemplate,
    HybridSubRequest,
    InSet,
    IsNull,
    Like,
    Not,
    Or,
    OrderByField,
    Phase,
    QueryKind,
    QuerySpec,
    RawFilter,
    RerankSpec,
    TemplateSlot,
)


def spec(**overrides) -> QuerySpec:
    values = {
        "query_id": "q-qdrant",
        "kind": QueryKind.VECTOR,
        "phase": Phase.VALID,
        "collection": "demo",
        "vector_field": "embedding",
        "vector": [0.5, -0.5],
        "limit": 3,
        "metric": "COSINE",
        "search_params": {},
        "output_fields": ("category",),
    }
    values.update(overrides)
    return QuerySpec(**values)


def result(body: dict | str, status: int = 200, code: int | str | None = None) -> ExecutionResult:
    text = body if isinstance(body, str) else json.dumps(body)
    return ExecutionResult(
        status=status,
        elapsed_ms=1.0,
        response_bytes=len(text),
        body=text,
        vdb_code=code,
    )


class QdrantVocabularyTests(unittest.TestCase):
    def test_it_is_registered_and_declares_its_families(self):
        self.assertIn("qdrant", available_adapters())
        self.assertEqual(
            QDRANT_VOCABULARY.supported_kinds,
            (
                QueryKind.VECTOR,
                QueryKind.FILTERED_VECTOR,
                QueryKind.QUERY,
                QueryKind.HYBRID,
                QueryKind.FACET,
                QueryKind.LIFECYCLE,
                QueryKind.FTS,
            ),
        )
        self.assertTrue(QDRANT_VOCABULARY.supports_filter)
        self.assertTrue(QDRANT_VOCABULARY.supports_batch)
        self.assertEqual(QDRANT_VOCABULARY.score_field, "score")
        self.assertEqual(QDRANT_VOCABULARY.id_field, "id")

    def test_it_does_not_claim_families_it_cannot_render(self):
        group = QDRANT_VOCABULARY.group_by
        self.assertIsNotNone(group)
        self.assertFalse(group.supports_strict)
        self.assertFalse(group.supports_order_by)
        self.assertFalse(group.supports_offset)
        self.assertFalse(group.supports_batch)
        self.assertFalse(group.cross_response_stable)
        self.assertEqual(group.field_types, frozenset({"int", "string"}))
        facet = QDRANT_VOCABULARY.facet
        self.assertIsNotNone(facet)
        self.assertTrue(facet.supports_exact)
        self.assertEqual(facet.field_types, frozenset({"int", "string", "bool"}))
        lifecycle = QDRANT_VOCABULARY.lifecycle
        self.assertIsNotNone(lifecycle)
        self.assertFalse(lifecycle.supports_load)
        self.assertIn("has_collection", lifecycle.ops)
        self.assertNotIn("flush", lifecycle.ops)
        self.assertIsNone(QDRANT_VOCABULARY.query_aggregation)
        self.assertIsNone(QDRANT_VOCABULARY.search_aggregation)
        self.assertIsNone(QDRANT_VOCABULARY.analyzer)
        fts = QDRANT_VOCABULARY.full_text_search
        self.assertIsNotNone(fts)
        self.assertTrue(fts.source_is_field)
        self.assertIsNone(QDRANT_VOCABULARY.filter_template)
        self.assertIsNone(QDRANT_VOCABULARY.range_search)

    def test_probe_budgets_are_separate_from_server_bounds(self):
        self.assertIsNone(QDRANT_VOCABULARY.topk_max)
        self.assertEqual(QDRANT_VOCABULARY.topk_probe_max, 10_000)
        self.assertEqual(QDRANT_VOCABULARY.limit_ceiling(), 10_000)
        self.assertIsNone(QDRANT_VOCABULARY.over_bound_limit())
        self.assertIsNone(QDRANT_VOCABULARY.offset_limit)
        self.assertEqual(QDRANT_VOCABULARY.offset_budget(), 10_000)
        self.assertEqual(QDRANT_VOCABULARY.invalid_limits, (-1, 0))
        self.assertFalse(QDRANT_VOCABULARY.offset_window_stable)
        self.assertFalse(QDRANT_VOCABULARY.topk_prefix_stable)

    def test_metric_direction_is_declared_only_for_similarity_metrics(self):
        self.assertTrue(QDRANT_VOCABULARY.similarity("cosine"))
        self.assertTrue(QDRANT_VOCABULARY.similarity("DOT"))
        self.assertFalse(QDRANT_VOCABULARY.similarity("EUCLID"))

    def test_hybrid_declares_qdrant_rrf_coordinates(self):
        hybrid = QDRANT_VOCABULARY.hybrid_search
        self.assertIsNotNone(hybrid)
        self.assertEqual(hybrid.endpoint, "/points/query")
        self.assertEqual(hybrid.rrf_rank_base, 0)
        self.assertEqual(hybrid.rrf_default_k, 2.0)
        self.assertTrue(hybrid.prefetch_covers_page)
        self.assertEqual(hybrid.exact_scoring, frozenset({"rrf"}))


class QdrantFilterTests(unittest.TestCase):
    def test_comparison_operators_use_match_and_range(self):
        self.assertEqual(
            render_qdrant_filter(Filter("year", "eq", 2024)),
            {"must": [{"key": "year", "match": {"value": 2024}}]},
        )
        self.assertEqual(
            render_qdrant_filter(Filter("year", "ne", 2024)),
            {"must_not": [{"key": "year", "match": {"value": 2024}}]},
        )
        for operator, key in (("gt", "gt"), ("ge", "gte"), ("lt", "lt"), ("le", "lte")):
            with self.subTest(operator=operator):
                self.assertEqual(
                    render_qdrant_filter(Filter("price", operator, 10)),
                    {"must": [{"key": "price", "range": {key: 10}}]},
                )

    def test_in_and_not_in_are_match_any_inside_must_not(self):
        items = InSet("category", ("alpha", "beta"))
        self.assertEqual(
            render_qdrant_filter(items),
            {"must": [{"key": "category", "match": {"any": ["alpha", "beta"]}}]},
        )
        self.assertEqual(
            render_qdrant_filter(InSet("category", ("alpha", "beta"), negated=True)),
            {"must_not": [{"key": "category", "match": {"any": ["alpha", "beta"]}}]},
        )

    def test_null_and_not_null(self):
        self.assertEqual(
            render_qdrant_filter(IsNull("note")),
            {"must": [{"is_null": {"key": "note"}}]},
        )
        self.assertEqual(
            render_qdrant_filter(IsNull("note", negated=True)),
            {"must_not": [{"is_null": {"key": "note"}}]},
        )

    def test_boolean_trees_nest_as_filter_conditions(self):
        tree = And(
            (
                Filter("year", "ge", 2020),
                Or((Filter("category", "eq", "a"), Not(Filter("active", "eq", True)))),
            )
        )
        self.assertEqual(
            render_qdrant_filter(tree),
            {
                "must": [
                    {"key": "year", "range": {"gte": 2020}},
                    {
                        "should": [
                            {"key": "category", "match": {"value": "a"}},
                            {"must_not": [{"key": "active", "match": {"value": True}}]},
                        ]
                    },
                ]
            },
        )

    def test_empty_compound_and_empty_in_are_refused(self):
        with self.assertRaises(AdapterError):
            render_qdrant_filter(And(()))
        with self.assertRaises(AdapterError):
            render_qdrant_filter(InSet("category", ()))

    def test_like_and_raw_expressions_are_refused_instead_of_approximated(self):
        with self.assertRaises(AdapterError):
            render_qdrant_filter(Like("category", "a%"))
        with self.assertRaises(AdapterError):
            render_qdrant_filter(RawFilter('category == "a"'))

    def test_unknown_operator_is_refused(self):
        with self.assertRaises(AdapterError):
            render_qdrant_filter(Filter("year", "contains", 1))


class QdrantRequestTests(unittest.TestCase):
    def setUp(self):
        self.adapter = QdrantAdapter()

    def test_a_plain_vector_search_has_the_query_api_shape(self):
        request = self.adapter.serialize(spec())
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.path, "/collections/demo/points/query")
        self.assertEqual(
            request.body,
            {
                "query": [0.5, -0.5],
                "limit": 3,
                "with_payload": ["category"],
                "using": "embedding",
            },
        )

    def test_a_filtered_search_renders_the_filter_object(self):
        request = self.adapter.serialize(
            spec(kind=QueryKind.FILTERED_VECTOR, filter=Filter("year", "ge", 2020))
        )
        self.assertEqual(
            request.body["filter"],
            {"must": [{"key": "year", "range": {"gte": 2020}}]},
        )

    def test_offset_and_parameters_are_top_level_query_fields(self):
        request = self.adapter.serialize(
            spec(offset=7, search_params={"hnsw_ef": 32, "exact": True})
        )
        self.assertEqual(request.body["offset"], 7)
        self.assertEqual(request.body["params"], {"hnsw_ef": 32, "exact": True})

    def test_grouping_uses_the_groups_endpoint(self):
        request = self.adapter.serialize(
            spec(
                kind=QueryKind.FILTERED_VECTOR,
                group_by="doc_id",
                group_size=2,
                limit=3,
                filter=Filter("doc_id", "ge", 0),
                output_fields=("doc_id", "price"),
            )
        )
        self.assertEqual(request.path, "/collections/demo/points/query/groups")
        self.assertEqual(
            request.body,
            {
                "query": [0.5, -0.5],
                "limit": 3,
                "group_by": "doc_id",
                "group_size": 2,
                "with_payload": ["doc_id", "price"],
                "using": "embedding",
                "filter": {"must": [{"key": "doc_id", "range": {"gte": 0}}]},
            },
        )

    def test_facet_count_request_uses_points_count(self):
        query = spec(
            kind=QueryKind.FACET,
            vector_field="",
            vector=[],
            metric="",
            limit=5,
            facet=FacetRequest("doc_id"),
            filter=Filter("price", "ge", 10),
        )
        request = self.adapter.facet_count_request(query)
        self.assertEqual(request.path, "/collections/demo/points/count")
        self.assertEqual(
            request.body,
            {"filter": {"must": [{"key": "price", "range": {"gte": 10}}]}, "exact": True},
        )
        response = result({"result": {"count": 5}, "status": "ok"})
        self.assertEqual(self.adapter.facet_count(response), 5)

    def test_facet_can_omit_limit_for_the_backend_default(self):
        request = self.adapter.serialize(
            spec(
                kind=QueryKind.FACET,
                vector_field="",
                vector=[],
                metric="",
                limit=10,
                facet=FacetRequest("doc_id", use_default_limit=True),
            )
        )
        self.assertNotIn("limit", request.body)
        self.assertEqual(request.body["key"], "doc_id")

    def test_facet_requests_reject_incompatible_axes(self):
        with self.assertRaises(AdapterError):
            self.adapter.serialize(spec(kind=QueryKind.FACET))
        with self.assertRaises(AdapterError):
            self.adapter.serialize(spec(facet=FacetRequest("doc_id")))
        with self.assertRaises(AdapterError):
            self.adapter.serialize(
                spec(kind=QueryKind.FACET, facet=FacetRequest("doc_id"), offset=1)
            )

    def test_facet_uses_the_dedicated_endpoint(self):
        request = self.adapter.serialize(
            spec(
                kind=QueryKind.FACET,
                vector_field="",
                vector=[],
                metric="",
                limit=5,
                facet=FacetRequest("doc_id"),
                filter=Filter("price", "ge", 10),
            )
        )
        self.assertEqual(request.path, "/collections/demo/facet")
        self.assertEqual(
            request.body,
            {
                "key": "doc_id",
                "limit": 5,
                "exact": True,
                "filter": {"must": [{"key": "price", "range": {"gte": 10}}]},
            },
        )

    def test_a_parameter_floor_is_applied_by_the_shared_bound_helper(self):
        request = self.adapter.serialize(spec(search_params={"hnsw_ef": 0}))
        self.assertEqual(request.body["params"]["hnsw_ef"], 1)

    def test_an_unnamed_vector_omits_using(self):
        request = self.adapter.serialize(spec(vector_field=""))
        self.assertNotIn("using", request.body)

    def test_configuring_an_unnamed_collection_omits_using_even_with_a_field_name(self):
        from types import SimpleNamespace

        adapter = QdrantAdapter()
        adapter.configure(SimpleNamespace(named_vectors=False))
        request = adapter.serialize(spec())
        self.assertNotIn("using", request.body)
        self.assertEqual(request.body["query"], [0.5, -0.5])

    def test_batch_orders_use_the_batch_endpoint_and_one_search_per_vector(self):
        request = self.adapter.serialize(spec(extra_vectors=([0.1, 0.2], [0.3, 0.4])))
        self.assertEqual(request.path, "/collections/demo/points/query/batch")
        self.assertEqual(len(request.body["searches"]), 3)
        self.assertEqual(request.body["searches"][1]["query"], [0.1, 0.2])

    def test_scalar_query_omits_query_and_caps_limit_zero(self):
        request = self.adapter.serialize(
            spec(kind=QueryKind.QUERY, limit=0, filter=Filter("year", "eq", 2020))
        )
        self.assertNotIn("query", request.body)
        self.assertEqual(request.body["limit"], QDRANT_VOCABULARY.scalar_query.all_rows_cap)
        self.assertEqual(request.body["filter"], {"must": [{"key": "year", "match": {"value": 2020}}]})

    def test_scalar_query_rejects_nq_greater_than_one(self):
        with self.assertRaises(AdapterError):
            self.adapter.serialize(
                spec(kind=QueryKind.QUERY, extra_vectors=([0.1, 0.2],), filter=Filter("x", "eq", 1))
            )

    def test_hybrid_uses_prefetch_and_rrf(self):
        subs = (
            HybridSubRequest("embedding", [0.1, 0.2], 10),
            HybridSubRequest("image", [0.3, 0.4], 8, filter=Filter("year", "eq", 2024)),
        )
        request = self.adapter.serialize(
            spec(
                kind=QueryKind.HYBRID,
                vector=[],
                vector_field="",
                limit=5,
                sub_requests=subs,
                rerank=RerankSpec("rrf", {"k": 60}),
            )
        )
        self.assertEqual(request.path, "/collections/demo/points/query")
        self.assertEqual(len(request.body["prefetch"]), 2)
        self.assertEqual(request.body["prefetch"][0], {"query": [0.1, 0.2], "limit": 10, "using": "embedding"})
        self.assertEqual(
            request.body["prefetch"][1]["filter"],
            {"must": [{"key": "year", "match": {"value": 2024}}]},
        )
        self.assertEqual(request.body["query"], {"rrf": {"k": 60}})
        self.assertEqual(request.body["limit"], 5)

    def test_hybrid_accepts_text_prefetch_and_rejects_non_rrf_fusion(self):
        request = self.adapter.serialize(
            spec(
                kind=QueryKind.HYBRID,
                vector=[],
                vector_field="",
                sub_requests=(HybridSubRequest("text", "hello", 10), HybridSubRequest("image", [0.1], 10)),
                rerank=RerankSpec("rrf", {"k": 60}),
            )
        )
        self.assertEqual(
            request.body["prefetch"][0],
            {"query": {"text": "hello"}, "using": "text", "limit": 10},
        )
        with self.assertRaises(AdapterError):
            self.adapter.serialize(
                spec(
                    kind=QueryKind.HYBRID,
                    vector=[],
                    vector_field="",
                    sub_requests=(HybridSubRequest("a", [0.1], 10), HybridSubRequest("b", [0.2], 10)),
                    rerank=RerankSpec("dbsf", {}),
                )
            )

    def test_unsupported_axes_are_refused_not_dropped(self):
        with self.assertRaises(AdapterError):
            self.adapter.serialize(spec(filter_template=FilterTemplate((TemplateSlot(0, "p0"),)), filter=Filter("year", "eq", 1)))
        with self.assertRaises(AdapterError):
            self.adapter.serialize(spec(group_by="category", offset=1))
        with self.assertRaises(AdapterError):
            self.adapter.serialize(spec(group_by="category", strict_group_size=True))
        with self.assertRaises(AdapterError):
            self.adapter.serialize(spec(group_by="category", order_by=(OrderByField("price", "asc"),)))
        with self.assertRaises(AdapterError):
            self.adapter.serialize(spec(aggregations=("count(*)",)))
        with self.assertRaises(AdapterError):
            self.adapter.serialize(spec(kind=QueryKind.FTS))

    def test_a_query_id_is_stable_for_the_same_content(self):
        first = spec()
        second = spec(query_id="different-id")
        self.assertEqual(first.identity(), second.identity())


class QdrantResponseTests(unittest.TestCase):
    def setUp(self):
        self.adapter = QdrantAdapter()

    def test_single_query_response_is_flattened_with_id_and_score(self):
        response = result(
            {
                "result": {
                    "points": [
                        {"id": 7, "version": 2, "score": 0.93, "payload": {"category": "a", "year": 2024}},
                        {"id": 9, "version": 1, "score": 0.81, "payload": {"category": "b"}},
                    ]
                },
                "status": "ok",
            }
        )
        rows = self.adapter.rows(response)
        self.assertEqual(
            rows,
            [
                {"category": "a", "year": 2024, "id": 7, "score": 0.93},
                {"category": "b", "id": 9, "score": 0.81},
            ],
        )

    def test_batch_response_is_split_into_exact_blocks(self):
        response = result(
            {
                "result": [
                    {"points": [{"id": 1, "score": 0.9, "payload": {"g": "a"}}]},
                    {
                        "points": [
                            {"id": 2, "score": 0.8, "payload": {"g": "b"}},
                            {"id": 3, "score": 0.7, "payload": {}},
                        ]
                    },
                ],
                "status": "ok",
            }
        )
        blocks = self.adapter.blocks(response)
        self.assertIsNotNone(blocks)
        self.assertEqual([len(block) for block in blocks], [1, 2])
        self.assertEqual(len(self.adapter.rows(response)), 3)

    def test_batch_response_also_accepts_a_list_of_lists(self):
        # The Qdrant 1.20 server returns objects with ``points``; the client-shaped list-of-lists
        # form is accepted too so a proxy or a future response shape does not break parsing.
        response = result(
            {
                "result": [
                    [{"id": 1, "score": 0.9}],
                    [{"id": 2, "score": 0.8}],
                ],
                "status": "ok",
            }
        )
        self.assertEqual([len(block) for block in self.adapter.blocks(response)], [1, 1])

    def test_grouped_response_is_flattened_with_the_group_key(self):
        response = result(
            {
                "result": {
                    "groups": [
                        {
                            "id": 7,
                            "hits": [
                                {"id": 1, "score": 0.9, "payload": {"doc_id": 7, "price": 10}},
                                {"id": 2, "score": 0.8, "payload": {"doc_id": 7, "price": 20}},
                            ],
                        },
                        {
                            "id": 9,
                            "hits": [{"id": 3, "score": 0.7, "payload": {"doc_id": 9, "price": 30}}],
                        },
                    ]
                },
                "status": "ok",
            }
        )
        self.assertEqual(self.adapter.rows(response), [])
        rows = self.adapter.grouped_rows(response, "doc_id")
        self.assertEqual(
            rows,
            [
                {"doc_id": 7, "price": 10, "id": 1, "score": 0.9},
                {"doc_id": 7, "price": 20, "id": 2, "score": 0.8},
                {"doc_id": 9, "price": 30, "id": 3, "score": 0.7},
            ],
        )

    def test_facet_payload_is_exposed_without_rows(self):
        response = result(
            {
                "result": {"hits": [{"value": 1, "count": 7}, {"value": 2, "count": 3}]},
                "status": "ok",
            }
        )
        self.assertEqual(self.adapter.rows(response), [])
        self.assertEqual(
            self.adapter.facet_payload(response)["result"]["hits"],
            [{"value": 1, "count": 7}, {"value": 2, "count": 3}],
        )

    def test_scalar_response_without_scores_still_yields_rows(self):
        response = result(
            {
                "result": {"points": [{"id": 1, "payload": {"year": 2020}}]},
                "status": "ok",
            }
        )
        self.assertEqual(self.adapter.rows(response), [{"year": 2020, "id": 1}])

    def test_an_error_or_unparseable_body_has_no_rows(self):
        self.assertEqual(self.adapter.rows(result({"status": {"error": "bad"}}, status=400, code="error")), [])
        self.assertEqual(self.adapter.rows(result("not json")), [])
        self.assertIsNone(self.adapter.blocks(result("not json")))

    def test_empty_result_object_is_an_empty_page(self):
        response = result({"result": {"points": []}, "status": "ok"})
        self.assertEqual(self.adapter.rows(response), [])
        self.assertIsNone(self.adapter.blocks(response))


if __name__ == "__main__":
    unittest.main()
