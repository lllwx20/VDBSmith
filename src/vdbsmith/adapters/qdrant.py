"""The Qdrant backend: Query API wire format, filter JSON, response rows and vocabulary.

Everything Qdrant-specific lives here: the ``points/query`` bodies, the filter-object rendering,
the response shape (``result.points``), the accepted metric names and the hybrid prefetch/fusion
form. The generic modules read all of it from :data:`QDRANT_VOCABULARY`; nothing outside this
module needs to know the backend's name.

Facts are taken from Qdrant 1.20's documentation and will be re-measured by
``scripts/probe_qdrant_*.py`` before any of them is trusted by an oracle. The parts that are
deliberately *not* claimed yet -- SQL ``LIKE``, two-sided score ranges, payload aggregation,
grouping, text analysis, the management plane -- are left out of the vocabulary instead of being
emulated approximately, so dependent checks stay silent rather than report a false finding.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

from ..errors import AdapterError
from ..executor import ExecutionResult
from ..expressions import ALL_FILTER_FEATURES, FILTER_LIKE, canonical_operator
from ..models import (
    And,
    Filter,
    FilterExpression,
    InSet,
    IsNull,
    Like,
    Not,
    OpKind,
    Or,
    QueryKind,
    QuerySpec,
    RawFilter,
    RerankSpec,
    Request,
)
from ..negatives import NegativeCase
from .base import (
    Adapter,
    FacetSpec,
    FullTextSearchSpec,
    GroupBySpec,
    HybridSearchSpec,
    LifecycleSpec,
    ScalarQuerySpec,
    Vocabulary,
    bound_search_params,
    register_adapter,
)

#: Qdrant's own response keys. Keeping them in one place makes the row/block parser easy to audit.
QDRANT_POINTS_KEY = "points"
QDRANT_RESULT_KEY = "result"


def _q_limit_zero(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return None
    return replace(query, limit=0)


def _q_limit_negative(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR, QueryKind.QUERY):
        return None
    return replace(query, limit=-1)


def _q_offset_negative(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR, QueryKind.QUERY):
        return None
    return replace(query, offset=-1, limit=max(1, min(query.limit or 1, 10)))


def _q_wrong_dimension(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return None
    return replace(query, vector=list(query.vector[:-1]) or [0.0])


def _q_rrf_k_zero(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind is not QueryKind.HYBRID or query.rerank is None:
        return None
    if query.rerank.strategy != "rrf":
        return None
    return replace(query, rerank=RerankSpec("rrf", {**query.rerank.params, "k": 0}))


def _q_unknown_collection(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR, QueryKind.QUERY):
        return None
    return replace(query, collection="__no_such_collection__")


def _q_group_size_zero(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.group_by is None:
        return None
    return replace(query, group_size=0)


def _q_group_size_negative(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.group_by is None:
        return None
    return replace(query, group_size=-1)


def _q_group_limit_zero(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.group_by is None:
        return None
    return replace(query, limit=0)


def _q_facet_limit_zero(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind is not QueryKind.FACET or query.facet is None:
        return None
    return replace(query, limit=0, facet=replace(query.facet, use_default_limit=False))


def _q_facet_limit_negative(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind is not QueryKind.FACET or query.facet is None:
        return None
    return replace(query, limit=-1, facet=replace(query.facet, use_default_limit=False))


def _q_facet_unknown_field(query: QuerySpec, state: Any, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind is not QueryKind.FACET or query.facet is None:
        return None
    return replace(query, facet=replace(query.facet, field="__no_such_facet_key__"))


#: Qdrant reports refusals through HTTP status + ``status.error`` rather than a numeric body code.
#: These are measured on Qdrant 1.20.2 (``scripts/probe_qdrant_surface.py``):
#: limit=-1 -> 400, limit=0 -> 422, offset=-1 -> 400, wrong dimension -> 400,
#: rrf.k=0 -> 422, missing collection -> 404.
QDRANT_NEGATIVE_CASES: tuple[NegativeCase, ...] = (
    NegativeCase(
        "limit_zero",
        (),
        _q_limit_zero,
        expected_status=(422,),
        expected_message="limit",
    ),
    NegativeCase(
        "limit_negative",
        (),
        _q_limit_negative,
        expected_status=(400,),
        expected_message="usize",
    ),
    NegativeCase(
        "offset_negative",
        (),
        _q_offset_negative,
        expected_status=(400,),
        expected_message="usize",
    ),
    NegativeCase(
        "wrong_dimension",
        (),
        _q_wrong_dimension,
        expected_status=(400,),
        expected_message="dimension",
    ),
    NegativeCase(
        "rrf_k_zero",
        (),
        _q_rrf_k_zero,
        expected_status=(422,),
        expected_message="rrf",
    ),
    NegativeCase(
        "unknown_collection",
        (),
        _q_unknown_collection,
        expected_status=(404,),
        expected_message="doesn't exist",
    ),
    NegativeCase(
        "group_size_zero",
        (),
        _q_group_size_zero,
        expected_status=(422,),
        expected_message="group_size",
    ),
    NegativeCase(
        "group_size_negative",
        (),
        _q_group_size_negative,
        expected_status=(400,),
        expected_message="usize",
    ),
    NegativeCase(
        "group_limit_zero",
        (),
        _q_group_limit_zero,
        expected_status=(422,),
        expected_message="limit",
    ),
    NegativeCase(
        "facet_limit_zero",
        (),
        _q_facet_limit_zero,
        expected_status=(422,),
        expected_message="facet_request.limit",
    ),
    NegativeCase(
        "facet_limit_negative",
        (),
        _q_facet_limit_negative,
        expected_status=(400,),
        expected_message="usize",
    ),
    NegativeCase(
        "facet_unknown_field",
        (),
        _q_facet_unknown_field,
        expected_status=(400,),
        expected_message="No appropriate index for faceting",
    ),
)


QDRANT_VOCABULARY = Vocabulary(
    name="qdrant",
    supported_kinds=(
        QueryKind.VECTOR,
        QueryKind.FILTERED_VECTOR,
        QueryKind.QUERY,
        QueryKind.HYBRID,
        QueryKind.FACET,
        QueryKind.LIFECYCLE,
        QueryKind.FTS,
    ),
    supports_filter=True,
    # JSON/array payloads can be stored and faceted, and the adapter now translates the
    # generator's JSON/array expression subset into Qdrant filter objects.
    supports_json_array_filter=True,
    # Qdrant implements BM25 as a text query, not a TEXT_MATCH-style scalar predicate.
    supports_text_match=False,
    # The batch endpoint returns one block per search, so the adapter can describe the blocks
    # exactly and the oracle no longer has to infer a flat-list split.
    supports_batch=True,
    # Qdrant has exact/prefix/substring matches but no SQL LIKE. A declared capability is a
    # promise the adapter can render every node in it; LIKE is therefore excluded.
    filter_features=ALL_FILTER_FEATURES - {FILTER_LIKE},
    # The zero-selectivity band uses an empty in-list, whose Qdrant behaviour has not been
    # measured; the probe skips that band instead of sending an unverified filter.
    supports_empty_in=False,
    # Qdrant publishes no hard top-k or offset ceiling. The probe budgets give the generator a
    # ceiling bucket without turning ``budget + 1`` into a promised rejection.
    topk_max=None,
    topk_probe_max=10_000,
    offset_limit=None,
    offset_probe_max=10_000,
    # HNSW is approximate: Qdrant explicitly documents duplicate/skipped points under offset
    # pagination, so the window relation is not a contract.
    topk_prefix_stable=False,
    offset_window_stable=False,
    # Qdrant parses ``limit`` as an unsigned integer; -1 is a 400 and 0 is a 422. Both are
    # measured and both are safe invalid-phase probes (a scalar QUERY maps 0 to the cap, so the
    # zero case is restricted to the search families above).
    invalid_limits=(-1, 0),
    search_param_pool={
        "hnsw_ef": (16, 32, 64, 128, 256),
        "exact": (True, False),
    },
    search_param_minimums={"hnsw_ef": 1.0},
    # Qdrant's own measured cases report HTTP statuses; the Milvus code table is not reused.
    negative_cases=QDRANT_NEGATIVE_CASES,
    supports_negative_probes=True,
    # Qdrant raises ef to at least the requested limit internally; no min-k rule is needed.
    scalar_query=ScalarQuerySpec(
        endpoint="/points/query",
        window_limit=None,
        limit_zero_means_all=False,
        requires_filter=True,
        all_rows_cap=10_000,
    ),
    group_by=GroupBySpec(
        field_key="group_by",
        size_key="group_size",
        group_size_max=None,
        group_size_probe_max=10,
        supports_strict=False,
        supports_order_by=False,
        supports_offset=False,
        supports_batch=False,
        cross_response_stable=False,
        field_types=frozenset({"int", "string"}),
    ),
    facet=FacetSpec(
        endpoint="facet",
        supports_exact=True,
        field_types=frozenset({"int", "string", "bool"}),
    ),
    full_text_search=FullTextSearchSpec(
        endpoint="/points/query",
        metric="BM25",
        source_is_field=True,
    ),
    lifecycle=LifecycleSpec(
        endpoints={
            OpKind.CREATE_COLLECTION.value: "/collections",
            OpKind.DROP_COLLECTION.value: "/collections",
            OpKind.DESCRIBE_COLLECTION.value: "/collections",
            OpKind.HAS_COLLECTION.value: "/collections",
            OpKind.INSERT.value: "/collections",
            OpKind.UPSERT.value: "/collections",
            OpKind.DELETE.value: "/collections",
            OpKind.LIST_COLLECTIONS.value: "/collections",
            OpKind.COLLECTION_STATISTICS.value: "/collections",
        },
        ops=frozenset(
            {
                OpKind.CREATE_COLLECTION.value,
                OpKind.DROP_COLLECTION.value,
                OpKind.DESCRIBE_COLLECTION.value,
                OpKind.HAS_COLLECTION.value,
                OpKind.INSERT.value,
                OpKind.UPSERT.value,
                OpKind.DELETE.value,
                OpKind.LIST_COLLECTIONS.value,
                OpKind.COLLECTION_STATISTICS.value,
            }
        ),
        async_ops=frozenset(),
        supports_flush=False,
        supports_load=False,
        supports_index=False,
        supports_partitions=False,
        supports_compaction=False,
        supports_aliases=False,
        supports_databases=False,
        supports_release=False,
        response_key="result",
        insert_count_key=None,
        has_key="exists",
        compaction_id_key=None,
        load_state_key=None,
        describe_name_key=None,
    ),
    hybrid_search=HybridSearchSpec(
        endpoint="/points/query",
        sub_limit_max=None,
        rerankers={"rrf": frozenset({"k"})},
        # Qdrant prefetches before fusing; every prefetch must cover the main page. The generator
        # draws sub-limits at least this large and bounds the main limit by the smallest one.
        sub_limit_min=10,
        rrf_k_pool=(1, 2, 60, 100),
        # Qdrant's RRF rank is zero-based and its default k is 2; the oracle reads both facts.
        rrf_rank_base=0,
        rrf_default_k=2.0,
        prefetch_covers_page=True,
        exact_scoring=frozenset({"rrf"}),
    ),
    similarity_metrics=frozenset({"COSINE", "DOT", "IP", "BM25"}),
    score_field="score",
    id_field="id",
)


#: Top-level keys that make a rendered object a Qdrant ``Filter`` rather than a condition. A
#: Query API ``filter`` field expects the former; a bare field condition is rejected with
#: "unknown field `key`". The wrapper below turns a lone leaf into ``{"must": [leaf]}``.
QDRANT_CLAUSE_KEYS = frozenset({"must", "should", "must_not", "min_should"})

#: The canonical operator spelling is not Qdrant's range-key spelling: Qdrant uses ``gte``/``lte``
#: for inclusive bounds, while the model (and Milvus) call them ``ge``/``le``. Using ``ge`` is
#: silently ignored inside a range object, which broadens the filter instead of failing.
QDRANT_RANGE_KEYS: dict[str, str] = {"gt": "gt", "ge": "gte", "lt": "lt", "le": "lte"}


def _render_qdrant_condition(item: FilterExpression | None) -> dict[str, Any] | None:
    """Render one node as a Qdrant *condition* (or a nested ``Filter``)."""
    if item is None:
        return None
    if isinstance(item, Filter):
        operator = canonical_operator(item.operator)
        if operator == "eq":
            return {"key": item.field, "match": {"value": item.value}}
        if operator == "ne":
            return {"must_not": [{"key": item.field, "match": {"value": item.value}}]}
        if operator in QDRANT_RANGE_KEYS:
            return {"key": item.field, "range": {QDRANT_RANGE_KEYS[operator]: item.value}}
        raise AdapterError(f"unsupported filter operator: {item.operator}")
    if isinstance(item, InSet):
        if not item.values:
            # Qdrant's match.any needs at least one value; refusing keeps an empty list from
            # becoming an accidental match-nothing or a validator error.
            raise AdapterError("an empty in-list has no Qdrant filter form")
        condition: dict[str, Any] = {"key": item.field, "match": {"any": list(item.values)}}
        return {"must_not": [condition]} if item.negated else condition
    if isinstance(item, IsNull):
        condition = {"is_null": {"key": item.field}}
        return {"must_not": [condition]} if item.negated else condition
    if isinstance(item, Not):
        return {"must_not": [_render_qdrant_condition(item.operand)]}
    if isinstance(item, (And, Or)):
        if not item.operands:
            raise AdapterError("a compound filter needs at least one operand")
        rendered = [_render_qdrant_condition(operand) for operand in item.operands]
        if isinstance(item, And):
            return {"must": rendered}
        return {"should": rendered}
    if isinstance(item, Like):
        raise AdapterError("Qdrant has no SQL LIKE; prefix/substring are separate filter nodes")
    if isinstance(item, RawFilter):
        return _raw_qdrant_filter(item.expression)
    raise AdapterError(f"unknown filter expression: {item!r}")


def _raw_literal(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise AdapterError(f"Qdrant raw filter literal is not JSON: {text!r}") from error


def _raw_qdrant_condition(expression: str) -> tuple[dict[str, Any], bool]:
    """Render one Milvus-style JSON/array predicate as a Qdrant condition.

    Returns ``(condition, negate)``; negation is lifted to the filter's ``must_not`` clause so
    the condition itself stays a plain Qdrant condition.
    """
    text = expression.strip()
    match = re.fullmatch(r'(\w+)\["([^"]+)"\]\s*(==|!=|>=|<=|>|<)\s*(.+)', text)
    if match:
        field, key, operator, raw = match.groups()
        path = f"{field}.{key}"
        value = _raw_literal(raw.strip())
        if operator == "==":
            return {"key": path, "match": {"value": value}}, False
        if operator == "!=":
            return {"key": path, "match": {"value": value}}, True
        bound = {">": "gt", ">=": "gte", "<": "lt", "<=": "lte"}[operator]
        return {"key": path, "range": {bound: value}}, False
    match = re.fullmatch(r"(\w+)\s+is\s+(not\s+)?null", text)
    if match:
        field, negated = match.groups()
        return {"is_null": {"key": field}}, bool(negated)
    match = re.fullmatch(r"array_contains\(\s*(\w+)\s*,\s*(.+)\)", text)
    if match:
        field, raw = match.groups()
        return {"key": field, "match": {"value": _raw_literal(raw.strip())}}, False
    match = re.fullmatch(r"array_length\(\s*(\w+)\s*\)\s*(==|!=|>=|<=|>|<)\s*(\d+)", text)
    if match:
        field, operator, raw = match.groups()
        value = int(raw)
        if operator == "==":
            condition = {"key": field, "values_count": {"gte": value, "lte": value}}
            return condition, False
        if operator == "!=":
            condition = {"key": field, "values_count": {"gte": value, "lte": value}}
            return condition, True
        bound = {">": "gt", ">=": "gte", "<": "lt", "<=": "lte"}[operator]
        return {"key": field, "values_count": {bound: value}}, False
    match = re.fullmatch(r"(\w+)\[(\d+)\]\s*(==|!=)\s*(.+)", text)
    if match:
        field, index, operator, raw = match.groups()
        condition = {"key": f"{field}[{index}]", "match": {"value": _raw_literal(raw.strip())}}
        return condition, operator == "!="
    raise AdapterError(f"unsupported Qdrant raw filter predicate: {expression!r}")


def _raw_qdrant_object_condition(
    expression: str,
) -> tuple[str, str, dict[str, Any], bool] | None:
    """Parse ``items[].kind == "a"`` into ``(root, relative_key, condition, negate)``."""
    match = re.fullmatch(r"(\w+)\[\]\.(\w+)\s*(==|!=|>=|<=|>|<)\s*(.+)", expression.strip())
    if not match:
        return None
    root, prop, operator, raw = match.groups()
    value = _raw_literal(raw.strip())
    if operator == "==":
        return root, prop, {"key": prop, "match": {"value": value}}, False
    if operator == "!=":
        return root, prop, {"key": prop, "match": {"value": value}}, True
    bound = {">": "gt", ">=": "gte", "<": "lt", "<=": "lte"}[operator]
    return root, prop, {"key": prop, "range": {bound: value}}, False


def _raw_qdrant_filter(expression: str) -> dict[str, Any]:
    """Translate the generator's JSON/array expression into a Qdrant ``Filter`` object."""
    must: list[dict[str, Any]] = []
    must_not: list[dict[str, Any]] = []
    nested: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for part in expression.split(" && "):
        object_condition = _raw_qdrant_object_condition(part)
        if object_condition is not None:
            root, _prop, condition, negate = object_condition
            group = nested.setdefault(root, {"must": [], "must_not": []})
            group["must_not" if negate else "must"].append(condition)
            continue
        condition, negate = _raw_qdrant_condition(part)
        (must_not if negate else must).append(condition)
    for root, group in nested.items():
        body: dict[str, Any] = {}
        if group["must"]:
            body["must"] = group["must"]
        if group["must_not"]:
            body["must_not"] = group["must_not"]
        must.append({"nested": {"key": root, "filter": body}})
    result: dict[str, Any] = {}
    if must:
        result["must"] = must
    if must_not:
        result["must_not"] = must_not
    if not result:
        raise AdapterError(f"empty Qdrant raw filter: {expression!r}")
    return result


def render_qdrant_filter(item: FilterExpression | None) -> dict[str, Any] | None:
    """Render a canonical filter tree as the Qdrant ``Filter`` object the API expects.

    A Query API ``filter`` field is a clause object with ``must``/``should``/``must_not``, not a
    single field condition. Qdrant rejects a bare ``{"key": ...}`` at that position with
    "unknown field `key`, expected one of `should`, `min_should`, `must`, `must_not`", so a lone
    leaf is wrapped in ``must`` here. The same wrapper is used for a hybrid prefetch's filter,
    which has the identical shape.
    """
    condition = _render_qdrant_condition(item)
    if condition is None:
        return None
    if QDRANT_CLAUSE_KEYS & condition.keys():
        return condition
    return {"must": [condition]}


def qdrant_filter(item: FilterExpression | None) -> dict[str, Any] | None:
    """Alias kept beside the Milvus renderer's name, for symmetry in call sites."""
    return render_qdrant_filter(item)


@register_adapter("qdrant")
class QdrantAdapter(Adapter):
    vocabulary = QDRANT_VOCABULARY

    def __init__(self) -> None:
        #: Whether the target collection uses named vectors. A config can say otherwise; without
        #: one the adapter assumes the named schema it also produces in ``qdrant_setup.py``.
        self.named_vectors = True

    def configure(self, config: Any) -> None:
        """Read the collection's named-vs-unnamed vector schema from a setup config."""
        self.named_vectors = bool(getattr(config, "named_vectors", True))

    # -- request construction ----------------------------------------------------------------

    @staticmethod
    def _collection_path(collection: str) -> str:
        # Collection names are validated by the setup config; quoting still protects names with
        # characters Qdrant allows but a naive path join would mangle.
        from urllib.parse import quote

        return f"/collections/{quote(collection, safe='')}"

    @staticmethod
    def _with_payload(query: QuerySpec) -> Any:
        """The ``with_payload`` value: a projection when configured, otherwise ``False``."""
        return list(query.output_fields) if query.output_fields else False

    def _guard_common(self, query: QuerySpec) -> None:
        """Refuse axes this adapter cannot express instead of dropping them silently."""
        if query.kind is QueryKind.LIFECYCLE:
            spec = self.vocabulary.lifecycle
            if spec is None or query.op not in spec.ops:
                raise AdapterError(f"Qdrant does not declare lifecycle operation {query.op!r}")
            return
        if query.filter_template is not None:
            raise AdapterError("Qdrant has no named-value filter templates")
        if query.text_predicate is not None:
            raise AdapterError("Qdrant text predicates are not implemented in this adapter yet")
        if query.search_aggregation is not None:
            raise AdapterError("Qdrant faceting is not the searchAggregation family")
        if query.group_by is not None:
            if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
                raise AdapterError("Qdrant grouping is only defined for vector searches")
            if query.offset is not None:
                raise AdapterError("Qdrant's query/groups endpoint has no offset")
            if query.strict_group_size:
                raise AdapterError("Qdrant's group_size is best-effort, not strict")
            if query.order_by:
                raise AdapterError("Qdrant's query/groups endpoint has no order_by")
            if query.nq() > 1:
                raise AdapterError("Qdrant's query/groups endpoint accepts one query vector")
        if query.group_by_fields or query.aggregations:
            raise AdapterError("Qdrant query-side aggregation is not enabled in this adapter yet")
        if query.kind is QueryKind.FACET:
            if query.facet is None:
                raise AdapterError("Qdrant facet requests need a facet field")
            if query.offset is not None or query.group_by is not None:
                raise AdapterError("Qdrant facet requests have no offset or grouping axis")
            if query.extra_vectors:
                raise AdapterError("Qdrant facet requests accept one value, not a vector batch")
        elif query.facet is not None:
            raise AdapterError("Qdrant facet metadata is only valid for the FACET kind")
        if query.analyzer_texts or query.analyzer_field is not None or query.analyzer_params is not None:
            raise AdapterError("Qdrant has no text-analysis endpoint")

    def _search_body(self, query: QuerySpec, vector: list[float] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "query": list(query.vector if vector is None else vector),
            "limit": query.limit,
            "with_payload": self._with_payload(query),
        }
        if self.named_vectors and query.vector_field:
            # An unnamed single-vector collection must omit ``using``; a named one must carry it.
            body["using"] = query.vector_field
        if query.filter is not None:
            body["filter"] = qdrant_filter(query.filter)
        params = bound_search_params(
            self.vocabulary, query.search_params, query.limit + (query.offset or 0)
        )
        if params:
            body["params"] = params
        if query.offset is not None:
            body["offset"] = query.offset
        return body

    def _search_request(self, query: QuerySpec) -> Request:
        path = f"{self._collection_path(query.collection)}/points/query"
        if query.nq() == 1:
            body: dict[str, Any] = self._search_body(query)
        else:
            # Qdrant has no nq>1 form on the single query endpoint; its batch endpoint takes one
            # independent search per query vector and returns one block per search.
            body = {"searches": [self._search_body(query, vector) for vector in query.vectors()]}
            path = f"{self._collection_path(query.collection)}/points/query/batch"
        return Request("POST", path, {"Content-Type": "application/json"}, body)

    def _scalar_body(self, query: QuerySpec) -> dict[str, Any]:
        if query.extra_vectors:
            raise AdapterError("a scalar Qdrant query carries no query vectors")
        limit = query.limit
        if limit == 0:
            spec = self.vocabulary.scalar_query
            cap = None if spec is None else spec.all_rows_cap
            if cap is None:
                raise AdapterError(
                    "Qdrant cannot return every matching row in one request; declare all_rows_cap"
                )
            limit = cap
        body: dict[str, Any] = {
            "limit": limit,
            "with_payload": self._with_payload(query),
        }
        if query.filter is not None:
            body["filter"] = qdrant_filter(query.filter)
        if query.offset is not None:
            body["offset"] = query.offset
        return body

    def _hybrid_body(self, query: QuerySpec) -> dict[str, Any]:
        spec = self.vocabulary.hybrid_search
        if spec is None:
            raise AdapterError("this backend has no hybrid search")
        if query.extra_vectors:
            raise AdapterError("a Qdrant hybrid request fuses one query per prefetch, not nq>1")
        if query.filter is not None:
            raise AdapterError("a hybrid request carries filters on its prefetches, not at the top")
        if not query.sub_requests:
            raise AdapterError("a hybrid query needs at least one sub-request")
        rerank = query.rerank
        if rerank is None:
            raise AdapterError("a hybrid query needs a reranker")
        if rerank.strategy != "rrf":
            raise AdapterError(f"Qdrant fusion strategy {rerank.strategy!r} is not enabled yet")
        prefetches: list[dict[str, Any]] = []
        for sub_request in query.sub_requests:
            if isinstance(sub_request.data, str):
                prefetch = {
                    "query": {"text": sub_request.data},
                    "using": sub_request.anns_field,
                    "limit": sub_request.limit,
                }
            elif isinstance(sub_request.data, (list, tuple)):
                prefetch = {"query": list(sub_request.data), "limit": sub_request.limit}
                if self.named_vectors and sub_request.anns_field:
                    prefetch["using"] = sub_request.anns_field
            else:
                raise AdapterError("Qdrant hybrid sub-request has no vector or text")
            if sub_request.filter is not None:
                prefetch["filter"] = qdrant_filter(sub_request.filter)
            params = bound_search_params(
                self.vocabulary, sub_request.search_params, sub_request.limit
            )
            if params:
                prefetch["params"] = params
            prefetches.append(prefetch)
        rrf: dict[str, Any] = {}
        k = rerank.params.get("k")
        if isinstance(k, int | float):
            rrf["k"] = k
        body: dict[str, Any] = {
            "prefetch": prefetches,
            "query": {"rrf": rrf},
            "with_payload": self._with_payload(query),
        }
        if query.limit > 0:
            body["limit"] = query.limit
        if query.offset is not None:
            body["offset"] = query.offset
        return body

    def _hybrid_request(self, query: QuerySpec) -> Request:
        return Request(
            "POST",
            f"{self._collection_path(query.collection)}/points/query",
            {"Content-Type": "application/json"},
            self._hybrid_body(query),
        )

    def _grouped_body(self, query: QuerySpec) -> dict[str, Any]:
        body: dict[str, Any] = {
            "query": list(query.vector),
            "limit": query.limit,
            "group_by": query.group_by,
            "with_payload": self._with_payload(query),
        }
        if self.named_vectors and query.vector_field:
            body["using"] = query.vector_field
        if query.group_size is not None:
            body["group_size"] = query.group_size
        if query.filter is not None:
            body["filter"] = qdrant_filter(query.filter)
        params = bound_search_params(self.vocabulary, query.search_params, query.limit)
        if params:
            body["params"] = params
        return body

    def _grouped_request(self, query: QuerySpec) -> Request:
        return Request(
            "POST",
            f"{self._collection_path(query.collection)}/points/query/groups",
            {"Content-Type": "application/json"},
            self._grouped_body(query),
        )

    def _facet_body(self, query: QuerySpec) -> dict[str, Any]:
        spec = self.vocabulary.facet
        facet = query.facet
        if spec is None or facet is None:
            raise AdapterError("Qdrant facet support is not declared")
        body: dict[str, Any] = {
            spec.key_field: facet.field,
        }
        if not facet.use_default_limit:
            body["limit"] = query.limit
        if spec.supports_exact:
            body[spec.exact_field] = facet.exact
        if query.filter is not None:
            body["filter"] = qdrant_filter(query.filter)
        return body

    def _facet_request(self, query: QuerySpec) -> Request:
        spec = self.vocabulary.facet
        endpoint = spec.endpoint if spec is not None else "facet"
        return Request(
            "POST",
            f"{self._collection_path(query.collection)}/{endpoint}",
            {"Content-Type": "application/json"},
            self._facet_body(query),
        )

    def _lifecycle_point(self, row: dict[str, Any]) -> dict[str, Any]:
        vector: dict[str, Any] = {}
        payload: dict[str, Any] = {}
        for key, value in row.items():
            if key == "id":
                continue
            if isinstance(value, list) and value and all(
                isinstance(item, int | float) and not isinstance(item, bool) for item in value
            ):
                vector[key] = value
            else:
                payload[key] = value
        if not vector:
            raise AdapterError("Qdrant lifecycle rows need at least one dense vector")
        return {"id": int(row["id"]), "vector": vector, "payload": payload}

    def _lifecycle(self, query: QuerySpec) -> Request:
        spec = self.vocabulary.lifecycle
        if spec is None or query.op not in spec.ops:
            raise AdapterError(f"Qdrant does not declare lifecycle operation {query.op!r}")
        args = dict(query.op_args)
        collection_path = self._collection_path(query.collection)
        if query.op == OpKind.CREATE_COLLECTION.value:
            schema = args.get("schema")
            fields = schema.get("fields", []) if isinstance(schema, dict) else []
            vectors: dict[str, Any] = {}
            for field in fields:
                if not isinstance(field, dict) or field.get("dataType") != "FloatVector":
                    continue
                name = str(field.get("fieldName") or "embedding")
                params = field.get("elementTypeParams") or {}
                dimension = int(params.get("dim", params.get("dimension", 0)) or 0)
                if dimension < 1:
                    raise AdapterError(f"Qdrant lifecycle vector {name!r} has no dimension")
                vectors[name] = {"size": dimension, "distance": "Cosine"}
            if not vectors:
                raise AdapterError("Qdrant lifecycle create has no dense vector field")
            return Request("PUT", collection_path, {"Content-Type": "application/json"}, {"vectors": vectors})
        if query.op in (OpKind.INSERT.value, OpKind.UPSERT.value):
            rows = args.get("data") or []
            points = [self._lifecycle_point(row) for row in rows if isinstance(row, dict)]
            if not points:
                raise AdapterError("Qdrant lifecycle insert/upsert carries no rows")
            return Request(
                "PUT",
                f"{collection_path}/points?wait=true",
                {"Content-Type": "application/json"},
                {"points": points},
            )
        if query.op == OpKind.DELETE.value:
            ids = [int(value) for value in re.findall(r"-?\d+", str(args.get("filter") or ""))]
            if not ids:
                raise AdapterError("Qdrant lifecycle delete carries no point ids")
            return Request(
                "POST",
                f"{collection_path}/points/delete?wait=true",
                {"Content-Type": "application/json"},
                {"points": ids},
            )
        if query.op == OpKind.DROP_COLLECTION.value:
            return Request("DELETE", collection_path, {"Content-Type": "application/json"})
        if query.op == OpKind.HAS_COLLECTION.value:
            return Request("GET", f"{collection_path}/exists", {"Content-Type": "application/json"})
        if query.op == OpKind.LIST_COLLECTIONS.value:
            return Request("GET", "/collections", {"Content-Type": "application/json"})
        if query.op == OpKind.DESCRIBE_COLLECTION.value:
            return Request("GET", collection_path, {"Content-Type": "application/json"})
        if query.op == OpKind.COLLECTION_STATISTICS.value:
            return Request(
                "POST",
                f"{collection_path}/points/count",
                {"Content-Type": "application/json"},
                {"exact": True},
            )
        raise AdapterError(f"Qdrant lifecycle operation {query.op!r} has no serializer")

    def _fts_request(self, query: QuerySpec) -> Request:
        """Qdrant 1.20 BM25: a text query against the indexed payload field."""
        spec = self.vocabulary.full_text_search
        if spec is None:
            raise AdapterError("Qdrant full-text search support is not declared")
        if not query.text or not query.text_field:
            raise AdapterError("Qdrant full-text search needs text and text_field")
        body: dict[str, Any] = {
            "query": {"text": query.text},
            "using": query.text_field,
            "limit": query.limit,
            "with_payload": self._with_payload(query),
        }
        if query.filter is not None:
            body["filter"] = qdrant_filter(query.filter)
        if query.offset is not None:
            body["offset"] = query.offset
        return Request(
            "POST",
            f"{self._collection_path(query.collection)}/points/query",
            {"Content-Type": "application/json"},
            body,
        )

    def serialize(self, query: QuerySpec) -> Request:
        self._guard_common(query)
        if query.kind is QueryKind.FTS:
            return self._fts_request(query)
        if query.kind is QueryKind.LIFECYCLE:
            return self._lifecycle(query)
        if query.kind is QueryKind.FACET:
            return self._facet_request(query)
        if query.group_by is not None:
            return self._grouped_request(query)
        if query.kind is QueryKind.HYBRID:
            return self._hybrid_request(query)
        if query.kind is QueryKind.QUERY:
            return Request(
                "POST",
                f"{self._collection_path(query.collection)}/points/query",
                {"Content-Type": "application/json"},
                self._scalar_body(query),
            )
        if query.kind in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
            return self._search_request(query)
        raise AdapterError(f"Qdrant adapter does not express query kind {query.kind.value!r}")

    # -- response parsing --------------------------------------------------------------------

    @staticmethod
    def _parsed(result: ExecutionResult) -> dict[str, Any] | None:
        if not result.succeeded or not result.body:
            return None
        try:
            payload = json.loads(result.body)
        except (json.JSONDecodeError, TypeError):
            return None
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _row(point: dict[str, Any], id_field: str, score_field: str) -> dict[str, Any]:
        payload = point.get("payload")
        row = dict(payload) if isinstance(payload, dict) else {}
        row[id_field] = point.get("id")
        score = point.get("score")
        if isinstance(score, int | float):
            row[score_field] = score
        return row

    def _point_blocks(self, result: ExecutionResult) -> list[list[dict[str, Any]]]:
        """The response as one list of points per search, or ``[]`` when the shape is unknown.

        A single query answers ``result.points``. The batch endpoint answers ``result`` as a list
        of point lists. Returning explicit blocks is what lets the oracle check a batch response
        whose blocks have different lengths (a filtered or range page can be short).
        """
        payload = self._parsed(result)
        if payload is None:
            return []
        result_obj = payload.get(QDRANT_RESULT_KEY)
        if isinstance(result_obj, dict):
            points = result_obj.get(QDRANT_POINTS_KEY)
            return [[point for point in points if isinstance(point, dict)]] if isinstance(points, list) else []
        if isinstance(result_obj, list):
            # Qdrant 1.20's batch endpoint answers ``result`` as a list of objects, each with a
            # ``points`` list ("result": [{"points": [...]}, ...]); older/client-shaped responses
            # used a list of lists. Both are accepted, and a flat list of points is the classic
            # search shape.
            if all(
                isinstance(item, dict) and isinstance(item.get(QDRANT_POINTS_KEY), list)
                for item in result_obj
            ):
                return [
                    [point for point in item[QDRANT_POINTS_KEY] if isinstance(point, dict)]
                    for item in result_obj
                ]
            if all(isinstance(item, list) for item in result_obj):
                return [
                    [point for point in block if isinstance(point, dict)]
                    for block in result_obj
                ]
            return [[point for point in result_obj if isinstance(point, dict)]]
        return []

    def rows(self, result: ExecutionResult) -> list[dict[str, Any]]:
        id_field = self.vocabulary.id_field
        score_field = self.vocabulary.score_field
        return [
            self._row(point, id_field, score_field)
            for block in self._point_blocks(result)
            for point in block
        ]

    def grouped_rows(self, result: ExecutionResult, group_field: str) -> list[dict[str, Any]]:
        """Flatten Qdrant's nested groups and project the group id into every hit.

        A groups response is ``result.groups[].hits``; the group id lives on the group object, not
        in each hit's payload. The oracle compares consecutive runs of equal group values, so the
        flattening writes the group id back into the row under the query's group field.
        """
        payload = self._parsed(result)
        if payload is None:
            return []
        result_obj = payload.get(QDRANT_RESULT_KEY)
        groups = result_obj.get("groups") if isinstance(result_obj, dict) else None
        if not isinstance(groups, list):
            return []
        id_field = self.vocabulary.id_field
        score_field = self.vocabulary.score_field
        rows: list[dict[str, Any]] = []
        for group in groups:
            if not isinstance(group, dict):
                continue
            group_id = group.get("id")
            hits = group.get("hits")
            if not isinstance(hits, list):
                continue
            for hit in hits:
                if not isinstance(hit, dict):
                    continue
                row = self._row(hit, id_field, score_field)
                row[group_field] = group_id
                rows.append(row)
        return rows

    def facet_payload(self, result: ExecutionResult) -> dict[str, Any]:
        """The parsed facet response, or ``{}`` when the body is not a facet answer."""
        payload = self._parsed(result)
        if payload is None:
            return {}
        result_obj = payload.get(QDRANT_RESULT_KEY)
        if not isinstance(result_obj, dict) or not isinstance(result_obj.get("hits"), list):
            return {}
        return payload

    def lifecycle_payload(self, result: ExecutionResult) -> dict[str, Any]:
        payload = self._parsed(result)
        return payload if payload is not None else {}

    def facet_count_request(self, query: QuerySpec) -> Request | None:
        """Count the filtered population with Qdrant's exact count endpoint."""
        if query.filter is None:
            return None
        return Request(
            "POST",
            f"{self._collection_path(query.collection)}/points/count",
            {"Content-Type": "application/json"},
            {"filter": qdrant_filter(query.filter), "exact": True},
        )

    def facet_count(self, result: ExecutionResult) -> int | None:
        payload = self._parsed(result)
        if payload is None:
            return None
        result_obj = payload.get(QDRANT_RESULT_KEY)
        count = result_obj.get("count") if isinstance(result_obj, dict) else None
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return None
        return count

    def facet_bucket_count_request(
        self, query: QuerySpec, value: Any
    ) -> Request | None:
        """Count one filtered facet bucket by adding ``key == value`` to the predicate."""
        if query.filter is None or query.facet is None:
            return None
        base = qdrant_filter(query.filter)
        if base is None:
            return None
        bucket = {"key": query.facet.field, "match": {"value": value}}
        if set(base) <= {"must"}:
            condition = {**base, "must": [*(base.get("must") or []), bucket]}
        else:
            condition = {"must": [base, bucket]}
        return Request(
            "POST",
            f"{self._collection_path(query.collection)}/points/count",
            {"Content-Type": "application/json"},
            {"filter": condition, "exact": True},
        )

    def blocks(self, result: ExecutionResult) -> list[list[dict[str, Any]]] | None:
        id_field = self.vocabulary.id_field
        score_field = self.vocabulary.score_field
        blocks = self._point_blocks(result)
        if len(blocks) <= 1:
            # A single block is exactly what the flat-list convention would derive; returning
            # ``None`` keeps every non-batch response on the same path it had before.
            return None
        return [
            [self._row(point, id_field, score_field) for point in block]
            for block in blocks
        ]
