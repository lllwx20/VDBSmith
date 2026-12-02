"""Baseline invariants for the backend registry, the vocabulary and the Milvus serializer.

Request-shape tests are written to fail if the wire format changes silently. The expected shapes
are exactly what the current serializer emits, verified against dry-run output and a live
instance, so a failure means the serialization contract moved.
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace

from support import DEFAULT_VECTOR_FIELD, make_state

from vdbsmith.adapters import (
    ADAPTERS,
    Adapter,
    AdapterError,
    RangeSearchSpec,
    Vocabulary,
    available_adapters,
    register_adapter,
    resolve_adapter,
)
from vdbsmith.adapters.milvus import (
    MILVUS_SEARCH_PARAM_POOL,
    MILVUS_TOPK_MAX,
    MILVUS_VOCABULARY,
    MilvusAdapter,
    milvus_filter,
    milvus_string_literal,
    render_milvus,
)
from vdbsmith.executor import ExecutionResult
from vdbsmith.expressions import FILTER_LIKE
from vdbsmith.models import (
    AggregationMetric,
    AggregationOrder,
    AggregationSort,
    AggregationTopHits,
    And,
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
    RerankSpec,
    SearchAggregation,
    TemplateSlot,
    TextPredicate,
)


def spec(**overrides) -> QuerySpec:
    values = {
        "query_id": "q-test",
        "kind": QueryKind.VECTOR,
        "phase": Phase.VALID,
        "collection": "demo",
        "vector_field": DEFAULT_VECTOR_FIELD,
        "vector": [0.5, -0.5],
        "limit": 3,
        "metric": "COSINE",
        "filter": None,
        "search_params": {"ef": 64},
        "output_fields": ("category",),
    }
    values.update(overrides)
    return QuerySpec(**values)


def decode_milvus_literal(literal: str) -> str:
    """Decode a Milvus string literal the way the expression parser does.

    Mirrors the escape table independently of the backend on purpose: if the table changes, both
    the emitting and the decoding side have to be updated, instead of the test agreeing with the
    implementation by construction.
    """
    assert literal.startswith('"') and literal.endswith('"'), literal
    inner = literal[1:-1]
    short = {'"': '"', "\\": "\\", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
    decoded: list[str] = []
    index = 0
    while index < len(inner):
        character = inner[index]
        if character != "\\":
            decoded.append(character)
            index += 1
            continue
        marker = inner[index + 1]
        if marker == "u":
            decoded.append(chr(int(inner[index + 2 : index + 6], 16)))
            index += 6
        else:
            decoded.append(short[marker])
            index += 2
    return "".join(decoded)


class RegistryTests(unittest.TestCase):
    def test_the_shipped_backend_is_registered_under_its_name(self):
        self.assertEqual(sorted(available_adapters()), ["milvus", "qdrant"])
        self.assertIs(ADAPTERS["milvus"], MilvusAdapter)

    def test_every_registered_backend_is_an_adapter_with_a_vocabulary(self):
        for name, adapter_type in available_adapters().items():
            with self.subTest(vdb=name):
                adapter = adapter_type()
                self.assertIsInstance(adapter, Adapter)
                self.assertIsInstance(adapter.vocabulary, Vocabulary)
                self.assertEqual(adapter.vocabulary.name, name)
                self.assertTrue(adapter.vocabulary.supported_kinds)

    def test_a_backend_outside_this_package_resolves_by_import_path(self):
        # The extension point: a backend in its own package is named, not registered here.
        resolved = resolve_adapter("vdbsmith.adapters.milvus:MilvusAdapter")
        self.assertIs(resolved, MilvusAdapter)

    def test_unknown_names_and_bad_paths_are_refused(self):
        with self.assertRaisesRegex(AdapterError, "unknown backend"):
            resolve_adapter("not-a-backend")
        with self.assertRaisesRegex(AdapterError, "cannot import"):
            resolve_adapter("vdbsmith.nope:Adapter")
        with self.assertRaisesRegex(AdapterError, "no attribute"):
            resolve_adapter("vdbsmith.adapters.milvus:NoSuchAdapter")
        with self.assertRaisesRegex(AdapterError, "not an Adapter subclass"):
            resolve_adapter("vdbsmith.adapters.milvus:MILVUS_VOCABULARY")

    def test_a_second_registration_of_the_same_name_is_refused(self):
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_adapter("milvus")(type("Other", (Adapter,), {"serialize": lambda self, query: None}))

    def test_registering_something_that_is_not_an_adapter_is_refused(self):
        with self.assertRaises(TypeError):
            register_adapter("not-an-adapter")(object)

    def test_declared_capabilities_come_from_the_vocabulary(self):
        vocabulary = MilvusAdapter.vocabulary
        self.assertEqual(
            vocabulary.supported_kinds,
            (
                QueryKind.VECTOR,
                QueryKind.FILTERED_VECTOR,
                QueryKind.QUERY,
                QueryKind.HYBRID,
                QueryKind.SEARCH_AGG,
                QueryKind.FTS,
                QueryKind.ANALYZER,
            ),
        )
        self.assertIsNotNone(vocabulary.analyzer)
        self.assertEqual(vocabulary.analyzer.endpoint, "/v2/vectordb/common/run_analyzer")
        self.assertIsNotNone(vocabulary.full_text_search)
        self.assertEqual(vocabulary.full_text_search.metric, "BM25")
        self.assertTrue(vocabulary.supports_filter)
        self.assertTrue(vocabulary.supports_batch)
        self.assertEqual(vocabulary.topk_max, MILVUS_TOPK_MAX)
        self.assertEqual(vocabulary.offset_limit, MILVUS_TOPK_MAX)
        self.assertEqual(vocabulary.score_field, "distance")
        self.assertEqual(vocabulary.id_field, "id")

    def test_the_grouping_family_is_declared_with_its_measured_bounds(self):
        spec = MILVUS_VOCABULARY.group_by
        self.assertIsNotNone(spec)
        self.assertEqual(spec.field_key, "groupingField")
        self.assertEqual(spec.group_size_max, 10)

    def test_the_hybrid_family_is_declared_with_its_measured_rerankers(self):
        spec = MILVUS_VOCABULARY.hybrid_search
        self.assertIsNotNone(spec)
        self.assertEqual(spec.endpoint, "/v2/vectordb/entities/hybrid_search")
        self.assertEqual(spec.sub_limit_max, MILVUS_TOPK_MAX)
        self.assertEqual(set(spec.rerankers), {"rrf", "weighted"})

    def test_the_scalar_query_family_is_declared_separately_from_the_search_bounds(self):
        spec = MILVUS_VOCABULARY.scalar_query
        self.assertIsNotNone(spec)
        self.assertEqual(spec.endpoint, "/v2/vectordb/entities/query")
        # Verified: `limit = 0` means every row here, and the window rule is the same 16384.
        self.assertTrue(spec.limit_zero_means_all)
        self.assertEqual(spec.window_limit, MILVUS_TOPK_MAX)
        self.assertEqual(spec.effective_limit_cap(MILVUS_TOPK_MAX), MILVUS_TOPK_MAX)

    def test_metric_families_and_range_order_are_declared(self):
        self.assertIs(MILVUS_VOCABULARY.similarity("COSINE"), True)
        self.assertIs(MILVUS_VOCABULARY.similarity("IP"), True)
        self.assertIs(MILVUS_VOCABULARY.similarity("L2"), False)
        spec = MILVUS_VOCABULARY.range_search
        self.assertEqual((spec.lower, spec.upper), ("radius", "range_filter"))
        # Similarity metrics need range_filter > radius; distance metrics need the opposite.
        self.assertTrue(spec.accepts(1.0, 0.5, similarity=True))
        self.assertFalse(spec.accepts(0.5, 1.0, similarity=True))
        self.assertTrue(spec.accepts(0.5, 1.0, similarity=False))

    def test_a_vocabulary_is_frozen(self):
        with self.assertRaises(Exception):
            MILVUS_VOCABULARY.topk_max = 10  # type: ignore[misc]

    def test_range_spec_outside_the_vocabulary_default_is_neutral(self):
        neutral = Vocabulary(name="neutral")
        self.assertIsNone(neutral.topk_max)
        self.assertIsNone(neutral.offset_limit)
        self.assertIsNone(neutral.range_search)
        self.assertIsNone(neutral.similarity("COSINE"))
        self.assertEqual(neutral.over_bound_limit(), None)


class HybridUnsupportedTests(unittest.TestCase):
    def test_a_hybrid_query_without_sub_requests_is_refused(self):
        # The model grew a hybrid family; a hybrid query with no sub-requests still has no wire
        # shape, so it is refused before serialization rather than sent as an empty request.
        for name, adapter_type in available_adapters().items():
            with self.subTest(vdb=name):
                with self.assertRaises(AdapterError):
                    adapter_type().serialize(spec(kind=QueryKind.HYBRID, text="hello"))

    def test_adapter_error_is_a_value_error(self):
        self.assertTrue(issubclass(AdapterError, ValueError))


class GroupingRequestTests(unittest.TestCase):
    """The grouping axes render under the measured wire names and refuse the silent-ignore case."""

    def test_grouping_axes_render_under_the_measured_wire_names(self):
        request = MilvusAdapter().serialize(
            spec(
                group_by="doc_id",
                group_size=3,
                strict_group_size=True,
                order_by=(OrderByField("price", "asc"), OrderByField("doc_id", "desc")),
            )
        )
        self.assertEqual(request.path, "/v2/vectordb/entities/search")
        self.assertEqual(request.body["groupingField"], "doc_id")
        self.assertEqual(request.body["groupSize"], 3)
        self.assertTrue(request.body["strictGroupSize"])
        self.assertEqual(request.body["orderByFields"], ["price:asc", "doc_id:desc"])

    def test_unset_grouping_axes_leave_the_body_plain(self):
        body = MilvusAdapter().serialize(spec()).body
        for key in ("groupingField", "groupSize", "strictGroupSize", "orderByFields"):
            self.assertNotIn(key, body)

    def test_size_or_strict_without_a_group_field_is_refused(self):
        # The endpoint silently ignores a groupSize without a groupingField (measured 1100 only
        # when the field is absent), so the adapter refuses instead of changing the query.
        with self.assertRaises(AdapterError):
            MilvusAdapter().serialize(spec(group_size=2))

    def test_a_scalar_query_with_grouping_is_refused(self):
        # Measured: the scalar endpoint silently ignores grouping fields, which would turn the
        # query into something else without an error.
        with self.assertRaises(AdapterError):
            MilvusAdapter().serialize(spec(kind=QueryKind.QUERY, filter=Filter("year", "gt", 0), group_by="year"))


class HybridRequestTests(unittest.TestCase):
    """The hybrid body renders sub-requests and the rerank block under the measured wire shape."""

    def request(self, **overrides) -> dict:
        values = dict(
            kind=QueryKind.HYBRID,
            vector_field="",
            vector=[],
            metric="",
            limit=4,
            filter=None,
            text=None,
            search_params={},
            sub_requests=(
                HybridSubRequest("text_dense", [0.1, 0.2, 0.3], 3),
                HybridSubRequest("image_dense", [0.4, 0.5], 2),
            ),
            rerank=RerankSpec("rrf", {"k": 60}),
        )
        values.update(overrides)
        return MilvusAdapter().serialize(spec(**values)).body

    def test_the_hybrid_body_uses_the_measured_endpoint_and_shape(self):
        request = MilvusAdapter().serialize(spec(
            kind=QueryKind.HYBRID,
            vector_field="", vector=[], metric="", limit=4,
            sub_requests=(
                HybridSubRequest("text_dense", [0.1, 0.2], 3),
                HybridSubRequest("image_dense", [0.4, 0.5], 2, filter=Filter("year", "gt", 0)),
            ),
            rerank=RerankSpec("weighted", {"weights": [0.6, 0.4]}),
        ))
        self.assertEqual(request.path, "/v2/vectordb/entities/hybrid_search")
        self.assertEqual(request.body["search"][0], {
            "data": [[0.1, 0.2]], "annsField": "text_dense", "limit": 3,
        })
        self.assertEqual(request.body["search"][1]["filter"], "year > 0")
        self.assertEqual(request.body["rerank"], {"strategy": "weighted", "params": {"weights": [0.6, 0.4]}})
        self.assertEqual(request.body["limit"], 4)

    def test_text_sub_data_is_sent_as_a_string_for_the_bm25_field(self):
        body = self.request(
            sub_requests=(HybridSubRequest("text_sparse", "wireless headphones", 3),),
            rerank=RerankSpec("rrf", {"k": 100}),
        )
        self.assertEqual(body["search"][0]["data"], ["wireless headphones"])

    def test_limit_zero_means_the_limit_is_left_out(self):
        # Measured: the top-level limit is optional on this endpoint; missing = the union.
        body = self.request(limit=0)
        self.assertNotIn("limit", body)

    def test_offset_renders_at_the_top_level(self):
        self.assertEqual(self.request(offset=2)["offset"], 2)

    def test_an_empty_hybrid_is_refused(self):
        with self.assertRaises(AdapterError):
            MilvusAdapter().serialize(spec(kind=QueryKind.HYBRID, sub_requests=()))

    def test_batch_vectors_are_not_expressible_in_hybrid(self):
        with self.assertRaises(AdapterError):
            MilvusAdapter().serialize(spec(
                kind=QueryKind.HYBRID,
                sub_requests=(HybridSubRequest("text_dense", [0.1, 0.2], 3),),
                extra_vectors=([0.1, 0.2],),
            ))


class LiteralRenderingTests(unittest.TestCase):
    def test_operators_and_literal_formatting(self):
        self.assertEqual(milvus_filter(Filter("year", "eq", 10)), "year == 10")
        self.assertEqual(milvus_filter(Filter("category", "eq", "book")), 'category == "book"')
        self.assertEqual(milvus_filter(Filter("active", "eq", True)), "active == true")
        self.assertEqual(milvus_filter(Filter("active", "eq", False)), "active == false")

    def test_range_operators_are_symbols_not_names(self):
        # Milvus rejects "year lt 10" with code 1100 (cannot parse expression), so the canonical
        # operator names must be mapped to the symbols the parser accepts.
        self.assertEqual(milvus_filter(Filter("year", "gt", 10)), "year > 10")
        self.assertEqual(milvus_filter(Filter("year", "lt", 10)), "year < 10")

    def test_empty_string_literal_stays_quoted(self):
        self.assertEqual(milvus_filter(Filter("category", "eq", "")), 'category == ""')

    def test_none_filter(self):
        self.assertIsNone(milvus_filter(None))

    def test_both_operator_names_and_symbols_are_accepted(self):
        for name, symbol in (("eq", "=="), ("ne", "!="), ("gt", ">"), ("ge", ">="), ("lt", "<"), ("le", "<=")):
            with self.subTest(operator=name):
                self.assertEqual(milvus_filter(Filter("year", name, 10)), f"year {symbol} 10")
                self.assertEqual(milvus_filter(Filter("year", symbol, 10)), f"year {symbol} 10")

    def test_unsupported_operators_are_refused_before_serialization(self):
        with self.assertRaises(AdapterError):
            milvus_filter(Filter("category", "like", "bo"))
        with self.assertRaises(AdapterError):
            milvus_filter(Filter("year", "between", 10))

    def test_string_literals_escape_what_the_lexer_would_misread(self):
        # Without escaping, the literal ends at the embedded quote, a backslash starts an escape
        # the parser may not know, and a raw carriage return does not lex at all. Each expected
        # value below is the exact expression Milvus 3.0.1 accepts for that filter value.
        self.assertEqual(milvus_filter(Filter("category", "eq", "book")), 'category == "book"')
        self.assertEqual(milvus_filter(Filter("category", "eq", 'quote"inside')), 'category == "quote\\"inside"')
        self.assertEqual(milvus_filter(Filter("category", "eq", "back\\slash")), 'category == "back\\\\slash"')
        self.assertEqual(milvus_filter(Filter("category", "eq", "new\nline")), 'category == "new\\nline"')
        self.assertEqual(milvus_filter(Filter("category", "eq", "tab\there")), 'category == "tab\\there"')
        self.assertEqual(milvus_filter(Filter("category", "eq", "cr\rhere")), 'category == "cr\\rhere"')
        self.assertEqual(milvus_filter(Filter("category", "eq", "bel\x07")), 'category == "bel\\u0007"')
        self.assertEqual(milvus_filter(Filter("category", "eq", "del\x7f")), 'category == "del\\u007f"')

    def test_literals_leave_accepted_characters_alone(self):
        for value in ("", "%", "_", "*", "'", "zh-涓枃", "a/b"):
            with self.subTest(value=value):
                self.assertEqual(milvus_filter(Filter("category", "eq", value)), f'category == "{value}"')

    def test_literals_round_trip_through_the_escape_table(self):
        values = [
            "".join(chr(code) for code in range(0x20)),
            "del\x7f",
            'quote"inside',
            "back\\slash",
            'both\\"together',
            'trailing backslash\\',
            "new\nline\ttab\rcr",
            "zh-涓枃",
            "",
        ]
        for value in values:
            with self.subTest(value=repr(value)):
                self.assertEqual(decode_milvus_literal(milvus_string_literal(value)), value)

    def test_every_random_phase_string_literal_is_expressible(self):
        from vdbsmith.randomgen import STRING_VALUES

        for value in STRING_VALUES:
            with self.subTest(value=repr(value)):
                literal = milvus_string_literal(value)
                self.assertEqual(decode_milvus_literal(literal), value)
                self.assertEqual(milvus_filter(Filter("category", "==", value)), f"category == {literal}")

    def test_literals_never_emit_a_rejected_escape(self):
        allowed = set('"\\bfnrtu')
        for value in ("a/b", "a\\/b", "a\\0b", "a\\zb", "\\", 'x\\"', "".join(chr(c) for c in range(0x20))):
            with self.subTest(value=repr(value)):
                literal = milvus_string_literal(value)
                self.assertTrue(literal.startswith('"') and literal.endswith('"'), literal)
                inner = literal[1:-1]
                index = 0
                while index < len(inner):
                    if inner[index] == "\\":
                        self.assertIn(inner[index + 1], allowed, literal)
                        index += 2
                    else:
                        index += 1


class TreeRenderingTests(unittest.TestCase):
    """A filter is a tree; the backend turns it into its own expression language."""

    def test_compound_nodes_are_parenthesised(self):
        # Milvus accepts the parentheses, and without them `&&` binding tighter than `||` would
        # silently change the meaning of a tree the generator grouped differently.
        expression = And(
            (
                Filter("year", "gt", 10),
                Or((Filter("category", "eq", "book"), Filter("active", "eq", True))),
            )
        )
        self.assertEqual(
            render_milvus(expression),
            '(year > 10 && (category == "book" || active == true))',
        )

    def test_negation_wraps_its_operand(self):
        self.assertEqual(render_milvus(Not(Filter("year", "lt", 5))), "not (year < 5)")

    def test_set_membership_and_null_tests(self):
        self.assertEqual(render_milvus(InSet("year", (1, 2, 3))), "year in [1, 2, 3]")
        self.assertEqual(render_milvus(InSet("year", (1,), negated=True)), "year not in [1]")
        self.assertEqual(render_milvus(IsNull("category")), "category is null")
        self.assertEqual(render_milvus(IsNull("category", negated=True)), "category is not null")

    def test_like_keeps_its_wildcards_unescaped(self):
        # The literal escaper must not touch `%`/`_`: they are the pattern language, not data.
        self.assertEqual(render_milvus(Like("category", "gr%")), 'category like "gr%"')
        self.assertEqual(render_milvus(Like("category", 'a"b%')), 'category like "a\\"b%"')

    def test_escaping_applies_inside_a_tree_too(self):
        expression = And((Filter("category", "eq", "back\\slash"), Like("category", "x%y")))
        rendered = render_milvus(expression)
        self.assertIn('"back\\\\slash"', rendered)
        index = 0
        while index < len(rendered):
            if rendered[index] == "\\":
                self.assertIn(rendered[index + 1], '"\\bfnrtu', rendered)
                index += 2
            else:
                index += 1

    def test_unsupported_operator_and_empty_compound_are_refused(self):
        with self.assertRaises(AdapterError):
            render_milvus(Filter("category", "like", "x"))
        with self.assertRaises(AdapterError):
            render_milvus(And(()))

    def test_none_renders_to_none(self):
        self.assertIsNone(render_milvus(None))


class MilvusRequestTests(unittest.TestCase):
    def test_request_shape(self):
        request = MilvusAdapter().serialize(spec())
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.path, "/v2/vectordb/entities/search")
        self.assertEqual(request.headers, {"Content-Type": "application/json"})
        self.assertEqual(
            request.body,
            {
                "collectionName": "demo",
                "data": [[0.5, -0.5]],
                "annsField": "embedding",
                "limit": 3,
                "filter": None,
                "outputFields": ["category"],
                "searchParams": {"metric_type": "COSINE", "params": {"ef": 64}},
            },
        )

    def test_filter_is_rendered_as_expression_string(self):
        request = MilvusAdapter().serialize(spec(kind=QueryKind.FILTERED_VECTOR, filter=Filter("year", "gt", 10)))
        self.assertEqual(request.body["filter"], "year > 10")

    def test_metric_is_moved_into_search_params(self):
        request = MilvusAdapter().serialize(spec(metric="L2"))
        self.assertEqual(request.body["searchParams"]["metric_type"], "L2")
        self.assertNotIn("metric_type", request.body)

    def test_output_fields_are_listed(self):
        request = MilvusAdapter().serialize(spec(output_fields=("category", "year")))
        self.assertEqual(request.body["outputFields"], ["category", "year"])


class SearchParamBoundTests(unittest.TestCase):
    """Milvus validates page-dependent search parameters; the serializer raises them first."""

    def test_ef_is_raised_to_cover_limit_plus_offset(self):
        query = spec(limit=100, offset=50, search_params={"ef": 16})
        params = MilvusAdapter().serialize(query).body["searchParams"]["params"]
        self.assertEqual(params["ef"], 150)

    def test_ef_is_raised_to_at_least_one(self):
        params = MilvusAdapter().serialize(
            spec(limit=1, search_params={"ef": -1})
        ).body["searchParams"]["params"]
        self.assertEqual(params["ef"], 1)

    def test_refine_k_is_raised_to_at_least_one(self):
        params = MilvusAdapter().serialize(
            spec(search_params={"refine_k": 0.5})
        ).body["searchParams"]["params"]
        self.assertEqual(params["refine_k"], 1.0)

    def test_non_numeric_and_absent_parameters_are_left_alone(self):
        params = MilvusAdapter().serialize(
            spec(search_params={"ef": "auto", "nprobe": 8})
        ).body["searchParams"]["params"]
        self.assertEqual(params, {"ef": "auto", "nprobe": 8})

    def test_the_pool_holds_values_that_are_valid_on_their_own(self):
        self.assertTrue(all(value >= 1 for value in MILVUS_SEARCH_PARAM_POOL["ef"]))
        self.assertTrue(all(value >= 1 for value in MILVUS_SEARCH_PARAM_POOL["refine_k"]))


class RequestLevelAxisTests(unittest.TestCase):
    """Offset and batch vectors are request-level axes the backend renders or refuses."""

    def test_offset_is_omitted_until_it_is_set(self):
        plain = MilvusAdapter().serialize(spec())
        self.assertNotIn("offset", plain.body)
        paged = MilvusAdapter().serialize(spec(offset=5))
        # Top-level, not inside searchParams: Milvus silently ignores the latter (verified).
        self.assertEqual(paged.body["offset"], 5)
        self.assertNotIn("offset", paged.body["searchParams"]["params"])

    def test_every_query_vector_is_sent(self):
        query = spec(extra_vectors=([0.1, 0.2], [0.3, 0.4]))
        body = MilvusAdapter().serialize(query).body
        self.assertEqual(body["data"], [[0.5, -0.5], [0.1, 0.2], [0.3, 0.4]])
        self.assertEqual(query.nq(), 3)

    def test_rows_exposes_the_response_rows(self):
        adapter = MilvusAdapter()
        body = json.dumps({"code": 0, "data": [{"id": 1, "distance": 0.5}, {"id": 2, "distance": 0.4}]})
        result = ExecutionResult(status=200, elapsed_ms=1.0, response_bytes=len(body), body=body, vdb_code=0)
        self.assertEqual([row["id"] for row in adapter.rows(result)], [1, 2])

    def test_rows_is_empty_when_there_is_nothing_to_read(self):
        adapter = MilvusAdapter()
        rejected = ExecutionResult(
            status=200, elapsed_ms=1.0, response_bytes=10, body='{"code":1100}', vdb_code=1100
        )
        self.assertEqual(adapter.rows(rejected), [])
        unparsable = ExecutionResult(status=200, elapsed_ms=1.0, response_bytes=3, body="not json", vdb_code=0)
        self.assertEqual(adapter.rows(unparsable), [])
        self.assertEqual(adapter.rows(ExecutionResult(status=200, elapsed_ms=1.0, response_bytes=0, body="")), [])

    def test_the_vocabulary_gates_the_optional_axes(self):
        # A backend that declares no batch support and no LIKE must never receive either: the
        # generic modules read these flags instead of assuming one backend's feature set.
        self.assertIn(FILTER_LIKE, MILVUS_VOCABULARY.filter_features)
        self.assertTrue(MILVUS_VOCABULARY.supports_batch)
        self.assertIsInstance(MILVUS_VOCABULARY.range_search, RangeSearchSpec)


class ScalarQueryRequestTests(unittest.TestCase):
    """The scalar-query family: another endpoint, and none of the search fields."""

    def query_spec(self, **overrides) -> QuerySpec:
        return spec(kind=QueryKind.QUERY, filter=Filter("year", "gt", 10), search_params={}, **overrides)

    def test_request_goes_to_the_query_endpoint_without_any_search_field(self):
        request = MilvusAdapter().serialize(self.query_spec(limit=5))
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.path, "/v2/vectordb/entities/query")
        self.assertEqual(
            request.body,
            {
                "collectionName": "demo",
                "filter": "year > 10",
                "outputFields": ["category"],
                "limit": 5,
            },
        )
        for absent in ("data", "annsField", "searchParams", "offset"):
            self.assertNotIn(absent, request.body)

    def test_offset_is_top_level_when_set(self):
        request = MilvusAdapter().serialize(self.query_spec(limit=5, offset=3))
        self.assertEqual(request.body["offset"], 3)

    def test_limit_zero_is_expressible(self):
        # `limit = 0` means "every row" on this endpoint, so it must reach the wire unchanged.
        request = MilvusAdapter().serialize(self.query_spec(limit=0))
        self.assertEqual(request.body["limit"], 0)

    def test_a_batch_is_not_expressible_for_a_scalar_query(self):
        with self.assertRaises(AdapterError):
            MilvusAdapter().serialize(self.query_spec(extra_vectors=([0.1, 0.2],)))

    def test_rows_reads_the_query_response_the_same_way(self):
        adapter = MilvusAdapter()
        body = json.dumps({"code": 0, "data": [{"id": 7, "year": 11}]})
        result = ExecutionResult(status=200, elapsed_ms=1.0, response_bytes=len(body), body=body, vdb_code=0)
        self.assertEqual(adapter.rows(result), [{"id": 7, "year": 11}])

    def test_a_backend_without_the_family_refuses_it(self):
        # A backend that does not declare the family must refuse it rather than guess an endpoint.
        class SearchOnlyMilvus(MilvusAdapter):
            vocabulary = replace(MILVUS_VOCABULARY, scalar_query=None)

        with self.assertRaises(AdapterError):
            SearchOnlyMilvus().serialize(self.query_spec())

class QueryAggregationRequestTests(unittest.TestCase):
    """The scalar-query endpoint's grouping/aggregation family (measured on Milvus 3.0.3)."""

    def query_spec(self, **overrides) -> QuerySpec:
        values = {
            "kind": QueryKind.QUERY,
            "filter": Filter("year", "gt", 10),
            "search_params": {},
            "output_fields": ("category",),
        }
        values.update(overrides)
        return spec(**values)

    def test_grouped_aggregation_renders_keys_aggregations_and_order(self):
        request = MilvusAdapter().serialize(
            self.query_spec(
                limit=5,
                group_by_fields=("category",),
                aggregations=("count(*)", "sum(year)"),
                order_by=(OrderByField("category", "desc"),),
            )
        )
        self.assertEqual(request.path, "/v2/vectordb/entities/query")
        self.assertEqual(request.body["groupByFields"], ["category"])
        self.assertEqual(request.body["outputFields"], ["category", "count(*)", "sum(year)"])
        self.assertEqual(request.body["orderByFields"], ["category:desc"])
        self.assertEqual(request.body["limit"], 5)
        for absent in ("data", "annsField", "searchParams"):
            self.assertNotIn(absent, request.body)

    def test_aggregation_without_grouping_projects_only_the_aggregation(self):
        # Measured: any other projected field is refused ("output field ... is not allowed").
        request = MilvusAdapter().serialize(self.query_spec(limit=1, aggregations=("count(*)",)))
        self.assertEqual(request.body["outputFields"], ["count(*)"])
        self.assertNotIn("groupByFields", request.body)

    def test_count_plus_another_aggregate_is_only_expressible_unpaginated(self):
        # Measured 1100 "count entities with pagination is not allowed"; refusing here keeps the
        # generator from sending a request the backend is known to reject.
        with self.assertRaises(AdapterError):
            MilvusAdapter().serialize(
                self.query_spec(limit=1, aggregations=("count(*)", "sum(year)"))
            )
        request = MilvusAdapter().serialize(
            self.query_spec(limit=0, aggregations=("count(*)", "sum(year)"))
        )
        self.assertEqual(request.body["limit"], 0)

    def test_ordering_needs_a_positive_limit(self):
        # Measured 1100 "ORDER BY requires explicit limit".
        with self.assertRaises(AdapterError):
            MilvusAdapter().serialize(
                self.query_spec(limit=0, order_by=(OrderByField("category", "asc"),))
            )

    def test_aggregations_on_a_search_are_refused_before_serialization(self):
        with self.assertRaisesRegex(AdapterError, "scalar-query"):
            MilvusAdapter().serialize(spec(aggregations=("count(*)",)))


class SearchAggregationRequestTests(unittest.TestCase):
    """Faceted search on the ordinary search endpoint (measured on Milvus 3.0.3)."""

    def agg_spec(self, **overrides) -> QuerySpec:
        values = {
            "kind": QueryKind.SEARCH_AGG,
            "search_aggregation": SearchAggregation(
                fields=("category",),
                size=5,
                metrics=(AggregationMetric("m0", "avg", "year"),),
                order=(AggregationOrder("_key", "desc"),),
                top_hits=AggregationTopHits(
                    size=20, sort=(AggregationSort("year", "asc"),)
                ),
            ),
        }
        values.update(overrides)
        return spec(**values)

    def test_the_plan_rides_the_ordinary_search_body(self):
        request = MilvusAdapter().serialize(
            self.agg_spec(filter=Filter("year", "gt", 10))
        )
        self.assertEqual(request.path, "/v2/vectordb/entities/search")
        self.assertEqual(request.body["collectionName"], "demo")
        self.assertEqual(request.body["annsField"], DEFAULT_VECTOR_FIELD)
        self.assertEqual(request.body["limit"], 3)
        self.assertIn("data", request.body)
        self.assertIn("searchParams", request.body)
        plan = request.body["searchAggregation"]
        self.assertEqual(plan["fields"], ["category"])
        self.assertEqual(plan["size"], 5)
        self.assertEqual(plan["metrics"], {"m0": {"op": "avg", "fieldName": "year"}})
        self.assertEqual(plan["order"], [{"key": "_key", "direction": "desc"}])
        self.assertEqual(plan["topHits"], {"size": 20, "sort": [{"fieldName": "year", "direction": "asc"}]})

    def test_ef_is_raised_to_the_aggregation_window(self):
        # The server's HNSW reader uses topHits.size as k and rejects ef < k with 2042, even when
        # the top-level limit is much smaller. The serializer must bound ef against that window.
        request = MilvusAdapter().serialize(
            self.agg_spec(search_params={"ef": 16})
        )
        self.assertGreaterEqual(request.body["searchParams"]["params"]["ef"], 20)

    def test_a_nested_level_is_rendered_inside_the_parent(self):
        request = MilvusAdapter().serialize(
            self.agg_spec(
                search_aggregation=SearchAggregation(
                    fields=("category",),
                    size=2,
                    top_hits=AggregationTopHits(size=10),
                    sub=SearchAggregation(fields=("year",), size=3, top_hits=AggregationTopHits(size=2)),
                )
            )
        )
        sub = request.body["searchAggregation"]["subAggregation"]
        self.assertEqual(sub["fields"], ["year"])
        self.assertEqual(sub["size"], 3)
        self.assertEqual(sub["topHits"], {"size": 2})

    def test_an_offset_is_refused_before_serialization(self):
        # Measured 1100 "offset is not supported with searchAggregation".
        with self.assertRaisesRegex(AdapterError, "offset"):
            MilvusAdapter().serialize(self.agg_spec(offset=2))

    def test_the_grouping_axes_are_refused_before_serialization(self):
        # Measured 1100 "groupingField/groupSize/strictGroupSize and searchAggregation ...".
        with self.assertRaisesRegex(AdapterError, "grouping axes"):
            MilvusAdapter().serialize(self.agg_spec(group_by="category"))
        with self.assertRaisesRegex(AdapterError, "grouping axes"):
            MilvusAdapter().serialize(self.agg_spec(order_by=(OrderByField("year", "asc"),)))

    def test_a_zero_topk_is_refused(self):
        # Measured: the top-k validator runs first, "topk [0] is invalid".
        with self.assertRaisesRegex(AdapterError, "top-k"):
            MilvusAdapter().serialize(self.agg_spec(limit=0))

    def test_the_entry_budget_is_enforced(self):
        # Measured 1100 "number of search_aggregation result entries is too large" above 10000.
        over = SearchAggregation(fields=("category",), size=2, top_hits=AggregationTopHits(size=5001))
        with self.assertRaisesRegex(AdapterError, "request budget"):
            MilvusAdapter().serialize(self.agg_spec(search_aggregation=over))

    def test_the_entry_budget_counts_nq_and_the_nested_level(self):
        # Measured: `size=3, topHits=2000` is accepted for one query vector and refused for two,
        # and a sub-level's bucket count scales the parent's entries.
        plan = SearchAggregation(fields=("category",), size=3, top_hits=AggregationTopHits(size=2000))
        request = MilvusAdapter().serialize(self.agg_spec(search_aggregation=plan))
        self.assertEqual(request.body["searchAggregation"]["size"], 3)
        with self.assertRaisesRegex(AdapterError, "request budget"):
            MilvusAdapter().serialize(
                self.agg_spec(search_aggregation=plan, extra_vectors=([0.1, -0.1],))
            )
        nested = SearchAggregation(
            fields=("category",),
            size=33,
            top_hits=AggregationTopHits(size=264),
            sub=SearchAggregation(fields=("year",), size=2, top_hits=AggregationTopHits(size=1)),
        )
        with self.assertRaisesRegex(AdapterError, "request budget"):
            MilvusAdapter().serialize(self.agg_spec(search_aggregation=nested))

    def test_an_order_key_must_be_the_reserved_key_or_an_alias(self):
        # Measured 1100 "order key ... is neither reserved key nor metric alias".
        plan = SearchAggregation(
            fields=("category",), size=2, order=(AggregationOrder("count", "asc"),)
        )
        with self.assertRaisesRegex(AdapterError, "neither the reserved key"):
            MilvusAdapter().serialize(self.agg_spec(search_aggregation=plan))
        plan = SearchAggregation(
            fields=("category",),
            size=2,
            metrics=(AggregationMetric("m0", "avg", "year"),),
            order=(AggregationOrder("m0", "asc"),),
        )
        request = MilvusAdapter().serialize(self.agg_spec(search_aggregation=plan))
        self.assertEqual(request.body["searchAggregation"]["order"], [{"key": "m0", "direction": "asc"}])

    def test_an_unknown_operator_is_refused(self):
        plan = SearchAggregation(
            fields=("category",), size=2, metrics=(AggregationMetric("m", "median", "year"),)
        )
        with self.assertRaisesRegex(AdapterError, "operator"):
            MilvusAdapter().serialize(self.agg_spec(search_aggregation=plan))

    def test_a_missing_plan_is_refused(self):
        with self.assertRaisesRegex(AdapterError, "aggregation plan"):
            MilvusAdapter().serialize(spec(kind=QueryKind.SEARCH_AGG))

    def test_an_aggregation_response_is_not_a_row_list_and_exposes_its_payload(self):
        adapter = MilvusAdapter()
        body = json.dumps(
            {
                "code": 0,
                "data": [{"buckets": [{"key": [{"fieldName": "category", "value": "alpha"}], "count": 1}]}],
                "aggTopks": [1],
            }
        )
        result = ExecutionResult(status=200, elapsed_ms=1.0, response_bytes=len(body), body=body, vdb_code=0)
        self.assertEqual(adapter.rows(result), [])
        payload = adapter.payload(result)
        self.assertEqual(payload["aggTopks"], [1])
        self.assertEqual(payload["data"][0]["buckets"][0]["count"], 1)

    def test_a_plain_search_response_exposes_no_payload(self):
        body = json.dumps({"code": 0, "data": [{"id": 1, "distance": 0.9}]})
        result = ExecutionResult(status=200, elapsed_ms=1.0, response_bytes=len(body), body=body, vdb_code=0)
        self.assertEqual(len(MilvusAdapter().rows(result)), 1)
        self.assertEqual(MilvusAdapter().payload(result), {})


class FilterTemplateRequestTests(unittest.TestCase):
    """Named-value filter templates (exprParams), measured on Milvus 3.0.3."""
    def test_comparison_and_in_list_become_placeholders(self):
        tree = And((Filter("year", ">", 10), InSet("category", ("a", "b"))))
        request = MilvusAdapter().serialize(
            spec(
                kind=QueryKind.FILTERED_VECTOR,
                filter=tree,
                filter_template=FilterTemplate((TemplateSlot(0, "lo"), TemplateSlot(1, "cats"))),
            )
        )
        self.assertEqual(request.body["filter"], "(year > {lo} && category in {cats})")
        self.assertEqual(request.body["exprParams"], {"lo": 10, "cats": ["a", "b"]})

    def test_a_like_pattern_is_templated_as_a_string_value(self):
        request = MilvusAdapter().serialize(
            spec(
                kind=QueryKind.FILTERED_VECTOR,
                filter=Like("category", "a%"),
                filter_template=FilterTemplate((TemplateSlot(0, "pat"),)),
            )
        )
        self.assertEqual(request.body["filter"], "category like {pat}")
        self.assertEqual(request.body["exprParams"], {"pat": "a%"})

    def test_a_scalar_query_can_carry_a_template_and_an_aggregation(self):
        request = MilvusAdapter().serialize(
            spec(
                kind=QueryKind.QUERY,
                filter=Filter("year", "gt", 1),
                filter_template=FilterTemplate((TemplateSlot(0, "p0"),)),
                group_by_fields=("category",),
                aggregations=("count(*)",),
                search_params={},
                limit=3,
            )
        )
        self.assertEqual(request.body["filter"], "year > {p0}")
        self.assertEqual(request.body["exprParams"], {"p0": 1})
        self.assertEqual(request.body["groupByFields"], ["category"])
        self.assertEqual(request.body["outputFields"], ["category", "count(*)"])

    def test_an_unbindable_leaf_is_refused(self):
        # `is null` carries no literal, so there is nothing to bind (measured: the placeholder is
        # a parse error in that position).
        with self.assertRaisesRegex(AdapterError, "cannot be templated"):
            MilvusAdapter().serialize(
                spec(
                    kind=QueryKind.FILTERED_VECTOR,
                    filter=IsNull("category"),
                    filter_template=FilterTemplate((TemplateSlot(0, "p0"),)),
                )
            )

    def test_an_empty_in_list_is_refused(self):
        # Measured 1100: "expression template parameter xs must not be an empty array".
        with self.assertRaisesRegex(AdapterError, "empty in-list"):
            MilvusAdapter().serialize(
                spec(
                    kind=QueryKind.FILTERED_VECTOR,
                    filter=InSet("category", ()),
                    filter_template=FilterTemplate((TemplateSlot(0, "xs"),)),
                )
            )

    def test_a_name_that_does_not_lex_is_refused(self):
        with self.assertRaisesRegex(AdapterError, "does not lex"):
            MilvusAdapter().serialize(
                spec(
                    kind=QueryKind.FILTERED_VECTOR,
                    filter=Filter("year", ">", 1),
                    filter_template=FilterTemplate((TemplateSlot(0, "p-0"),)),
                )
            )

    def test_duplicate_names_and_out_of_range_slots_are_refused(self):
        tree = Filter("year", ">", 1)
        with self.assertRaisesRegex(AdapterError, "unique"):
            MilvusAdapter().serialize(
                spec(
                    kind=QueryKind.FILTERED_VECTOR,
                    filter=tree,
                    filter_template=FilterTemplate((TemplateSlot(0, "p0"), TemplateSlot(1, "p0"))),
                )
            )
        with self.assertRaisesRegex(AdapterError, "outside"):
            MilvusAdapter().serialize(
                spec(
                    kind=QueryKind.FILTERED_VECTOR,
                    filter=tree,
                    filter_template=FilterTemplate((TemplateSlot(3, "p0"),)),
                )
            )

    def test_a_template_without_a_filter_is_refused(self):
        with self.assertRaisesRegex(AdapterError, "needs a filter"):
            MilvusAdapter().serialize(
                spec(
                    kind=QueryKind.FILTERED_VECTOR,
                    filter=None,
                    filter_template=FilterTemplate((TemplateSlot(0, "p0"),)),
                )
            )

    def test_template_parameters_are_not_expression_text(self):
        # The value is bound as a typed value, so a quote or backslash in it is data, not syntax.
        request = MilvusAdapter().serialize(
            spec(
                kind=QueryKind.FILTERED_VECTOR,
                filter=Filter("category", "==", 'quote"inside\\'),
                filter_template=FilterTemplate((TemplateSlot(0, "p0"),)),
            )
        )
        self.assertEqual(request.body["filter"], "category == {p0}")
        self.assertEqual(request.body["exprParams"], {"p0": 'quote"inside\\'})


class AnalyzerRequestTests(unittest.TestCase):
    """The analyzer family's wire shape, measured on Milvus 3.0.3."""

    def analyzer(self, **overrides):
        values = {
            "kind": QueryKind.ANALYZER,
            "vector_field": "",
            "vector": [],
            "limit": 0,
            "metric": "",
            "filter": None,
            "search_params": {},
            "output_fields": (),
            "analyzer_texts": ("wireless headphones", ""),
            "analyzer_field": "text",
            "analyzer_params": None,
            "with_detail": True,
            "with_hash": False,
        }
        values.update(overrides)
        return spec(**values)

    def test_a_field_selector_uses_the_common_endpoint_and_the_collection(self):
        request = MilvusAdapter().serialize(self.analyzer())
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.path, "/v2/vectordb/common/run_analyzer")
        self.assertEqual(
            request.body,
            {
                "text": ["wireless headphones", ""],
                "collectionName": "demo",
                "fieldName": "text",
                "withDetail": True,
            },
        )

    def test_an_inline_analyzer_config_is_a_json_string(self):
        request = MilvusAdapter().serialize(
            self.analyzer(analyzer_field=None, analyzer_params='{"type":"english"}', with_hash=True)
        )
        self.assertNotIn("collectionName", request.body)
        self.assertNotIn("fieldName", request.body)
        self.assertEqual(request.body["analyzerParams"], '{"type":"english"}')
        self.assertTrue(request.body["withHash"])

    def test_a_field_and_params_together_are_refused(self):
        with self.assertRaisesRegex(AdapterError, "cannot be sent together"):
            MilvusAdapter().serialize(self.analyzer(analyzer_params='{"type":"english"}'))

    def test_an_empty_text_list_is_refused(self):
        with self.assertRaisesRegex(AdapterError, "at least one text"):
            MilvusAdapter().serialize(self.analyzer(analyzer_texts=()))

    def test_non_string_texts_are_refused(self):
        with self.assertRaisesRegex(AdapterError, "strings"):
            MilvusAdapter().serialize(self.analyzer(analyzer_texts=("ok", 7)))

    def test_an_analyzer_response_is_payload_not_rows(self):
        body = json.dumps({"code": 0, "data": {"results": [{"tokens": [{"token": "wireless"}]}]}})
        result = ExecutionResult(
            status=200, elapsed_ms=1.0, response_bytes=len(body), body=body, vdb_code=0
        )
        adapter = MilvusAdapter()
        self.assertEqual(adapter.rows(result), [])
        payload = adapter.payload(result)
        self.assertEqual(payload["data"]["results"][0]["tokens"][0]["token"], "wireless")


class FullTextSearchRequestTests(unittest.TestCase):
    """BM25 full-text search rides the search endpoint with raw text (measured on 3.0.3)."""

    def query(self, **overrides):
        values = {
            "kind": QueryKind.FTS,
            "vector_field": "text_sparse",
            "vector": [],
            "limit": 5,
            "metric": "BM25",
            "filter": None,
            "search_params": {},
            "output_fields": ("text",),
            "text": "wireless camera",
            "text_field": "text",
        }
        values.update(overrides)
        return spec(**values)

    def test_the_body_uses_the_search_endpoint_with_text_data(self):
        request = MilvusAdapter().serialize(self.query())
        self.assertEqual(request.path, "/v2/vectordb/entities/search")
        self.assertEqual(request.body["data"], ["wireless camera"])
        self.assertEqual(request.body["annsField"], "text_sparse")
        self.assertEqual(request.body["limit"], 5)
        self.assertEqual(request.body["searchParams"]["metric_type"], "BM25")
        self.assertNotIn("vector", request.body)

    def test_an_empty_text_is_refused(self):
        with self.assertRaisesRegex(AdapterError, "non-empty query text"):
            MilvusAdapter().serialize(self.query(text=""))

    def test_nq_greater_than_one_is_refused(self):
        with self.assertRaisesRegex(AdapterError, "nq = 1"):
            MilvusAdapter().serialize(self.query(extra_vectors=([0.1, 0.2],)))

    def test_grouping_is_refused(self):
        with self.assertRaisesRegex(AdapterError, "grouping"):
            MilvusAdapter().serialize(self.query(group_by="category"))


class TextPredicateRequestTests(unittest.TestCase):
    """TEXT_MATCH/PHRASE_MATCH joins the scalar filter with a quoted literal (measured 3.0.3)."""

    def test_text_match_is_joined_with_the_scalar_filter(self):
        request = MilvusAdapter().serialize(
            spec(
                filter=Filter("price", "gt", 10),
                text_predicate=TextPredicate("text", "wireless"),
            )
        )
        self.assertEqual(
            request.body["filter"],
            '(price > 10) && (TEXT_MATCH(text, "wireless"))',
        )

    def test_phrase_match_carries_the_integer_slop(self):
        request = MilvusAdapter().serialize(
            spec(text_predicate=TextPredicate("text", "camera number", slop=1))
        )
        self.assertEqual(
            request.body["filter"],
            'PHRASE_MATCH(text, "camera number", 1)',
        )

    def test_the_text_literal_is_escaped(self):
        request = MilvusAdapter().serialize(
            spec(text_predicate=TextPredicate("text", 'a "quote" and \\backslash'))
        )
        self.assertIn(r"\"quote\"", request.body["filter"])
        self.assertIn(r"\\backslash", request.body["filter"])


if __name__ == "__main__":
    unittest.main()

