"""The Milvus REST v2 backend: wire format, filter rendering, response rows and vocabulary.

Everything Milvus-specific lives here -- the search body, the expression language's escape table
and operator symbols, the response shape, the accepted top-k and offset bounds, the search
parameter names, and which metrics sort by similarity. The generic modules read all of that from
:data:`MILVUS_VOCABULARY` instead of knowing the backend's name.

Facts marked *verified* below were measured against Milvus 3.0.1 (git ``658cbd1689``) or, for the
grouping, hybrid and faceted-search families, Milvus 3.0.3; the probe scripts that establish them
are named in the README and in ``output/FRAMEWORK.md`` (the capabilities/facts document).
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..errors import AdapterError
from ..executor import ExecutionResult
from ..expressions import (
    FILTER_COMPARISON,
    FILTER_IN,
    FILTER_LIKE,
    canonical_operator,
    iter_leaves,
    leaf_capability,
)
from ..models import (
    And,
    AggregationMetric,
    AggregationOrder,
    AggregationSort,
    AggregationTopHits,
    Filter,
    FilterExpression,
    HybridSubRequest,
    InSet,
    IsNull,
    Like,
    Not,
    Or,
    QueryKind,
    QuerySpec,
    RawFilter,
    Request,
    SearchAggregation,
    OpKind,
)
from .base import (
    Adapter,
    AnalyzerSpec,
    FilterTemplateSpec,
    FullTextSearchSpec,
    GroupBySpec,
    HybridSearchSpec,
    LifecycleSpec,
    QueryAggregationSpec,
    RangeSearchSpec,
    ScalarQuerySpec,
    SearchAggregationSpec,
    Vocabulary,
    bound_search_params,
    register_adapter,
)

# The canonical model names operators after their meaning, but Milvus expressions require the
# symbols. All six are verified against a live instance.
MILVUS_OPERATORS: dict[str, str] = {
    "eq": "==",
    "ne": "!=",
    "gt": ">",
    "ge": ">=",
    "lt": "<",
    "le": "<=",
}

# The escape sequences a Milvus string literal understands, verified against Milvus 3.0.1.
# Only these short forms and ``\uXXXX`` lex: ``\/``, ``\0`` and a trailing lone backslash are
# all rejected with code 1100, so nothing outside this table may be emitted.
MILVUS_STRING_ESCAPES: dict[str, str] = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}

#: Milvus refuses ``limit`` above this, and refuses ``offset + limit`` above it too (verified).
MILVUS_TOPK_MAX = 16384

#: Placeholder names that lex between the braces (measured on 3.0.3: ``{p-0}``, ``{p.0}``,
#: ``{0p}`` and ``{}`` are all parse errors, while ``{p0}`` and ``{ p0 }`` are accepted).
MILVUS_TEMPLATE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

#: The filter leaves that carry a literal a template can bind (``is null`` carries none).
MILVUS_TEMPLATE_CAPABILITIES = frozenset({FILTER_COMPARISON, FILTER_IN, FILTER_LIKE})

#: Search parameters worth attaching, by name. The values are candidate pools, not single
#: choices; the random phase draws from them without asking which index the collection has.
#: Every value is one Milvus accepts on its own: ``ef`` must be at least 1 and must cover the
#: requested page (``limit + offset``), and ``refine_k`` must be at least 1. The dependent bounds
#: are enforced by ``bound_search_params`` when the query is built, so a value drawn here cannot
#: turn the request into one the server rejects.
MILVUS_SEARCH_PARAM_POOL: dict[str, tuple[Any, ...]] = {
    "ef": (16, 32, 64, 128, 256),
    "nprobe": (1, 8, 16, 32, 128),
    "search_list": (10, 100, 1000),
    "radius": (0.0, 0.5, 0.9, 1.0, 1.5, -0.5),
    "range_filter": (0.0, 0.1, 0.5, 1.0, 2.0),
    "level": (1, 2, 3),
    "refine_k": (1.0, 2.0, 4.0),
    "ignore_growing": (True, False),
    "nonsense_param": (1, "x", None),
}

MILVUS_VOCABULARY = Vocabulary(
    name="milvus",
    supported_kinds=(
        QueryKind.VECTOR,
        QueryKind.FILTERED_VECTOR,
        QueryKind.QUERY,
        QueryKind.HYBRID,
        QueryKind.SEARCH_AGG,
        QueryKind.FTS,
        QueryKind.ANALYZER,
    ),
    supports_filter=True,
    supports_batch=True,
    topk_max=MILVUS_TOPK_MAX,
    offset_limit=MILVUS_TOPK_MAX,
    invalid_limits=(0, -1),
    search_param_pool=MILVUS_SEARCH_PARAM_POOL,
    # Measured on 3.0.3: `ef` is rejected below 1 and when it is smaller than k = limit + offset
    # (2042), and `refine_k` is rejected below 1. The floor is applied when the query is built.
    search_param_minimums={"ef": 1.0, "refine_k": 1.0},
    search_param_min_k=frozenset({"ef"}),
    # The default dense index is AUTOINDEX (HNSW-like), so top-k is approximate: a smaller limit
    # can miss a row a larger one finds, and per-segment top-k merging can reorder the tail. The
    # prefix invariant is therefore not a contract on this backend (observed: limit=5 omitted the
    # 4th-best row that limit=6 returned; `ef` is ignored by AUTOINDEX, so the effective search
    # changes with k). Declaring it unstable keeps the check silent instead of reporting the
    # approximation as a violation.
    topk_prefix_stable=False,
    # IP and COSINE sort by similarity, so their range keeps `range_filter > radius`; the distance
    # metrics Milvus accepts (L2, HAMMING, JACCARD) need the opposite order.
    range_search=RangeSearchSpec(lower="radius", upper="range_filter"),
    # The scalar-only query endpoint is a different family: no vectors, and `limit = 0` returns
    # every row instead of failing (verified, along with the `offset + limit` window rule).
    scalar_query=ScalarQuerySpec(
        endpoint="/v2/vectordb/entities/query",
        window_limit=MILVUS_TOPK_MAX,
        limit_zero_means_all=True,
    ),
    # Query-side grouping/aggregation on the same endpoint; every bound below was measured on
    # Milvus 3.0.3 (scripts/probe_milvus_query_agg.py): limit counts groups, offset skips groups,
    # grouping projects only the keys plus the aggregations, ordering needs a positive limit, and a
    # count(*) combined with another aggregate cannot be paginated.
    query_aggregation=QueryAggregationSpec(),
    # Named-value filter templates (exprParams); the syntax and type rules were measured on 3.0.3.
    filter_template=FilterTemplateSpec(templatable=MILVUS_TEMPLATE_CAPABILITIES),
    # Grouping search shares the search endpoint; every bound below was measured on Milvus 3.0.3
    # (scripts/probe_milvus_grouping.py): the wire key is `groupingField`, `limit` counts groups,
    # and the server-configured max group size is 10.
    group_by=GroupBySpec(group_size_max=10),
    # Hybrid search has its own endpoint; the measured reranker facts live in HybridSearchSpec.
    hybrid_search=HybridSearchSpec(
        endpoint="/v2/vectordb/entities/hybrid_search",
        sub_limit_max=MILVUS_TOPK_MAX,
        rerankers={"rrf": frozenset({"k"}), "weighted": frozenset({"weights"})},
    ),
    # Faceted search on the ordinary search endpoint; every bound was measured on 3.0.3
    # (scripts/probe_milvus_search_agg*.py): `size` counts buckets, `topHits.size` is the
    # per-bucket window and `size * topHits.size` must stay <= 10000, `order` takes `_key` or a
    # metric alias, and offset/grouping/orderByFields/ids are refused alongside it.
    search_aggregation=SearchAggregationSpec(),
    # Text analysis on the common endpoint. The inline analyzer configs are JSON strings because
    # that is the wire form (a nested object is rejected with 1801); the names were measured on
    # 3.0.3 (`scripts/probe_milvus_analyzer*.py`).
    analyzer=AnalyzerSpec(
        endpoint="/v2/vectordb/common/run_analyzer",
        analyzer_params=('{"type":"standard"}', '{"type":"english"}', '{"tokenizer":"jieba"}'),
    ),
    # BM25 full-text search rides the ordinary search endpoint; the score is a similarity
    # (larger is more relevant) and multi-word queries are a union (measured on 3.0.3).
    full_text_search=FullTextSearchSpec(endpoint="/v2/vectordb/entities/search", metric="BM25"),
    # The management plane: one endpoint per operation, all under the same REST v2 prefix.
    # load/flush/compact return before their effect is visible, so the checker polls a probe.
    lifecycle=LifecycleSpec(
        endpoints={
            OpKind.CREATE_COLLECTION.value: "/v2/vectordb/collections/create",
            OpKind.DROP_COLLECTION.value: "/v2/vectordb/collections/drop",
            OpKind.DESCRIBE_COLLECTION.value: "/v2/vectordb/collections/describe",
            OpKind.HAS_COLLECTION.value: "/v2/vectordb/collections/has",
            OpKind.INSERT.value: "/v2/vectordb/entities/insert",
            OpKind.FLUSH.value: "/v2/vectordb/collections/flush",
            OpKind.LOAD.value: "/v2/vectordb/collections/load",
            OpKind.RELEASE.value: "/v2/vectordb/collections/release",
            OpKind.CREATE_INDEX.value: "/v2/vectordb/indexes/create",
            OpKind.LIST_INDEXES.value: "/v2/vectordb/indexes/list",
            OpKind.DROP_INDEX.value: "/v2/vectordb/indexes/drop",
            OpKind.COMPACT.value: "/v2/vectordb/collections/compact",
            OpKind.CREATE_PARTITION.value: "/v2/vectordb/partitions/create",
            OpKind.DROP_PARTITION.value: "/v2/vectordb/partitions/drop",
            OpKind.UPSERT.value: "/v2/vectordb/entities/upsert",
            OpKind.DELETE.value: "/v2/vectordb/entities/delete",
            OpKind.CREATE_ALIAS.value: "/v2/vectordb/aliases/create",
            OpKind.DROP_ALIAS.value: "/v2/vectordb/aliases/drop",
            OpKind.LIST_ALIASES.value: "/v2/vectordb/aliases/list",
            OpKind.CREATE_DATABASE.value: "/v2/vectordb/databases/create",
            OpKind.DROP_DATABASE.value: "/v2/vectordb/databases/drop",
            OpKind.TRUNCATE.value: "/v2/vectordb/collections/truncate",
            OpKind.LIST_COLLECTIONS.value: "/v2/vectordb/collections/list",
            OpKind.RENAME_COLLECTION.value: "/v2/vectordb/collections/rename",
            OpKind.ALTER_COLLECTION_PROPERTIES.value: "/v2/vectordb/collections/alter_properties",
            OpKind.GET_LOAD_STATE.value: "/v2/vectordb/collections/get_load_state",
            OpKind.REFRESH_LOAD.value: "/v2/vectordb/collections/refresh_load",
            OpKind.DESCRIBE_INDEX.value: "/v2/vectordb/indexes/describe",
            OpKind.LIST_PARTITIONS.value: "/v2/vectordb/partitions/list",
            OpKind.LIST_DATABASES.value: "/v2/vectordb/databases/list",
            OpKind.DESCRIBE_DATABASE.value: "/v2/vectordb/databases/describe",
            OpKind.ALTER_DATABASE.value: "/v2/vectordb/databases/alter",
            OpKind.GET_COMPACTION_STATE.value: "/v2/vectordb/collections/get_compaction_state",
            OpKind.ADD_COLLECTION_FIELD.value: "/v2/vectordb/collections/fields/add",
            OpKind.LOAD_PARTITION.value: "/v2/vectordb/partitions/load",
            OpKind.RELEASE_PARTITION.value: "/v2/vectordb/partitions/release",
            OpKind.COLLECTION_STATISTICS.value: "/v2/vectordb/collections/get_stats",
        },
        ops=frozenset(operation.value for operation in OpKind),
        async_ops=frozenset({OpKind.LOAD.value, OpKind.FLUSH.value, OpKind.COMPACT.value}),
    ),
    similarity_metrics=frozenset({"IP", "COSINE", "BM25"}),
    score_field="distance",
    id_field="id",
)


def milvus_string_literal(value: str) -> str:
    """Render ``value`` as a Milvus string literal, escapes included.

    A Milvus expression ends its literal at the first unescaped ``"``, starts an escape at every
    backslash, and refuses some raw control characters outright (a raw carriage return is
    rejected while a raw tab is accepted). Concatenating the value between two quotes therefore
    produces an expression the parser refuses whenever the value contains one of those
    characters: the query then fails with "cannot parse expression" instead of testing whatever
    the filter was meant to test.

    The escapes are semantic, not cosmetic: ``"bet\\u0061"`` and ``"bet\\x61"`` both match the row
    ``beta``, while ``"bet\\a"`` does not, because ``\\a`` is a BEL rather than the letter ``a``.
    """
    rendered: list[str] = []
    for character in value:
        escape = MILVUS_STRING_ESCAPES.get(character)
        if escape is not None:
            rendered.append(escape)
        elif ord(character) < 0x20 or ord(character) == 0x7F:
            # No short form: ``\uXXXX`` is the one escape that can name any code point.
            rendered.append(f"\\u{ord(character):04x}")
        else:
            # Everything else reaches the parser literally: non-ASCII, the other quote character,
            # and the LIKE wildcards are all accepted as they are.
            rendered.append(character)
    return '"' + "".join(rendered) + '"'


def milvus_literal(value: Any) -> str:
    """Render one scalar literal for a Milvus expression."""
    if isinstance(value, str):
        return milvus_string_literal(value)
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def render_milvus(item: FilterExpression | None) -> str | None:
    """Render a whole filter tree as the expression string Milvus parses.

    Composite nodes are always parenthesised: the parser accepts the parentheses, and without them
    the precedence of ``&&`` over ``||`` would silently change the meaning of a tree the generator
    built with a different grouping in mind. ``in``, ``not in``, ``like`` and ``is [not] null`` are
    all verified accepted.
    """
    if item is None:
        return None
    if isinstance(item, Filter):
        operator = MILVUS_OPERATORS.get(canonical_operator(item.operator))
        if operator is None:
            raise AdapterError(f"unsupported filter operator: {item.operator}")
        return f"{item.field} {operator} {milvus_literal(item.value)}"
    if isinstance(item, InSet):
        values = ", ".join(milvus_literal(value) for value in item.values)
        keyword = "not in" if item.negated else "in"
        return f"{item.field} {keyword} [{values}]"
    if isinstance(item, Like):
        return f"{item.field} like {milvus_string_literal(item.pattern)}"
    if isinstance(item, IsNull):
        return f"{item.field} is {'not null' if item.negated else 'null'}"
    if isinstance(item, RawFilter):
        return item.expression
    if isinstance(item, Not):
        return f"not ({render_milvus(item.operand)})"
    if isinstance(item, (And, Or)):
        if not item.operands:
            raise AdapterError("a compound filter needs at least one operand")
        joiner = " && " if isinstance(item, And) else " || "
        return "(" + joiner.join(render_milvus(operand) or "" for operand in item.operands) + ")"
    raise AdapterError(f"unknown filter expression: {item!r}")


def milvus_filter(item: FilterExpression | None) -> str | None:
    """Render a filter tree as a Milvus expression string."""
    return render_milvus(item)


def render_text_predicate(predicate) -> str:
    """Render TEXT_MATCH/PHRASE_MATCH; the text is a quoted literal, not an expression."""
    if predicate.is_phrase:
        return f"PHRASE_MATCH({predicate.field}, {milvus_literal(predicate.text)}, {predicate.slop})"
    return f"TEXT_MATCH({predicate.field}, {milvus_literal(predicate.text)})"


def _render_placeholder(
    node: FilterExpression, name: str, params: dict[str, Any]
) -> str:
    """Render one leaf as ``{name}``, recording the typed value the request must carry."""
    if isinstance(node, Filter):
        operator = MILVUS_OPERATORS.get(canonical_operator(node.operator))
        if operator is None:
            raise AdapterError(f"unsupported filter operator: {node.operator}")
        params[name] = node.value
        return f"{node.field} {operator} {{{name}}}"
    if isinstance(node, InSet):
        if not node.values:
            # Measured: "expression template parameter xs must not be an empty array" (1100).
            raise AdapterError("an empty in-list cannot be templated (measured 1100)")
        params[name] = list(node.values)
        keyword = "not in" if node.negated else "in"
        return f"{node.field} {keyword} {{{name}}}"
    if isinstance(node, Like):
        params[name] = node.pattern
        return f"{node.field} like {{{name}}}"
    raise AdapterError(f"this filter leaf carries no literal to bind: {node!r}")


def render_milvus_template(
    item: FilterExpression | None, slots
) -> tuple[str, dict[str, Any]]:
    """Render ``item`` with the leaves named by ``slots`` as typed placeholders.

    Returns ``(expression, exprParams)``. Slot indices are positions in
    :func:`vdbsmith.expressions.iter_leaves` order, so the generator picks them without knowing
    this expression language, and the adapter derives each value from the leaf itself. Refusing an
    unbindable leaf (``is null``), an empty ``in`` list or a malformed name here keeps the request
    from being one the backend is known to reject.
    """
    if item is None:
        raise AdapterError("a filter template needs a filter")
    if not slots:
        raise AdapterError("a filter template needs at least one slot")
    names = [slot.name for slot in slots]
    if len(set(names)) != len(names):
        raise AdapterError("filter template slot names must be unique")
    for name in names:
        if not MILVUS_TEMPLATE_NAME.match(name):
            raise AdapterError(f"filter template name {name!r} does not lex as a placeholder")
    plan = {slot.leaf_index: slot.name for slot in slots}
    if len(plan) != len(slots):
        raise AdapterError("filter template slot indices must be unique")
    leaves = iter_leaves(item)
    for index in plan:
        if not 0 <= index < len(leaves):
            raise AdapterError(f"filter template slot {index} is outside the filter's leaves")
        if leaf_capability(leaves[index]) not in MILVUS_TEMPLATE_CAPABILITIES:
            raise AdapterError(f"filter leaf {leaves[index]!r} cannot be templated")
    params: dict[str, Any] = {}
    position = 0

    def walk(node: FilterExpression) -> str:
        nonlocal position
        if isinstance(node, Filter | InSet | Like | IsNull):
            index = position
            position += 1
            name = plan.get(index)
            if name is None:
                return render_milvus(node) or ""
            return _render_placeholder(node, name, params)
        if isinstance(node, Not):
            return f"not ({walk(node.operand)})"
        if isinstance(node, And | Or):
            if not node.operands:
                raise AdapterError("a compound filter needs at least one operand")
            joiner = " && " if isinstance(node, And) else " || "
            return "(" + joiner.join(walk(operand) for operand in node.operands) + ")"
        raise AdapterError(f"unknown filter expression: {node!r}")

    return walk(item), params


@register_adapter("milvus")
class MilvusAdapter(Adapter):
    vocabulary = MILVUS_VOCABULARY

    def _lifecycle(self, query: QuerySpec) -> Request:
        """Render one management operation: endpoint from the vocabulary, payload from ``op_args``.

        The operation names its endpoint and carries its own arguments, so a backend that declares
        a different path or body key needs no change here. An operation the backend does not
        declare is a generator bug, and is refused rather than sent to an unknown route.
        """
        spec = self.vocabulary.lifecycle
        operation = query.op or ""
        if spec is None or operation not in spec.ops:
            raise AdapterError(
                f"backend {self.vocabulary.name} has no lifecycle operation {operation!r}"
            )
        body: dict[str, Any] = {}
        for key, value in query.op_args:
            body[key] = value
        if query.collection:
            body.setdefault(spec.collection_key, query.collection)
        return Request(
            method="POST",
            path=spec.endpoints[operation],
            headers={"Content-Type": "application/json"},
            body=body,
        )

    def serialize(self, query: QuerySpec) -> Request:
        if query.kind == QueryKind.LIFECYCLE:
            return self._lifecycle(query)
        if query.kind == QueryKind.ANALYZER:
            return self._analyze(query)
        if query.kind == QueryKind.FTS:
            return self._full_text_search(query)
        if query.kind == QueryKind.HYBRID:
            return self._hybrid_search(query)
        if query.kind == QueryKind.QUERY:
            return self._scalar_query(query)
        if query.kind == QueryKind.SEARCH_AGG:
            return self._agg_search(query)
        if query.aggregations or query.group_by_fields:
            # The aggregation family lives on the scalar-query endpoint; the search endpoint has no
            # ``groupByFields`` at all (its search grouping is the unrelated ``groupingField``).
            raise AdapterError(
                "aggregations and group_by_fields belong to the scalar-query endpoint, not a search"
            )
        if query.search_aggregation is not None:
            raise AdapterError("a search aggregation is only expressible on the SEARCH_AGG kind")
        filter_string, expr_params = self._filter_body(query)
        top_k = query.limit + (query.offset or 0)
        body: dict[str, Any] = {
            "collectionName": query.collection,
            "data": [list(vector) for vector in query.vectors()],
            "annsField": query.vector_field,
            "limit": query.limit,
            "filter": filter_string,
            "outputFields": list(query.output_fields),
            **({"partitionNames": list(query.partition_names)} if query.partition_names else {}),
            "searchParams": {
                "metric_type": query.metric,
                "params": bound_search_params(self.vocabulary, query.search_params, top_k),
            },
        }
        self._attach_expr_params(body, expr_params)
        # ``offset`` is a top-level search parameter, not a member of ``searchParams``: sent inside
        # searchParams it is silently ignored (verified), which would turn a pagination test into a
        # repeat of the unpaginated query.
        if query.offset is not None:
            body["offset"] = query.offset
        self._attach_grouping(body, query)
        return Request("POST", "/v2/vectordb/entities/search", {"Content-Type": "application/json"}, body)

    def _filter_body(self, query: QuerySpec) -> tuple[str | None, dict[str, Any] | None]:
        """The wire filter and, when the query uses a template, the typed parameters it binds.

        The tree stays canonical (the oracle evaluates it); only the rendering changes. A backend
        with no template spec never receives ``filter_template``, and the adapter refuses it
        rather than sending placeholders without a parameter map.
        """
        if query.filter_template is None:
            filter_string, expr_params = milvus_filter(query.filter), None
        else:
            spec = self.vocabulary.filter_template
            if spec is None:
                raise AdapterError("this backend has no filter templates")
            filter_string, expr_params = render_milvus_template(
                query.filter, query.filter_template.slots
            )
        if query.text_predicate is not None:
            text_expression = render_text_predicate(query.text_predicate)
            filter_string = (
                f"({filter_string}) && ({text_expression})"
                if filter_string
                else text_expression
            )
        return filter_string, expr_params

    def _attach_expr_params(
        self, body: dict[str, Any], expr_params: dict[str, Any] | None
    ) -> None:
        """Put the template's typed values on the body under the backend's own key."""
        if expr_params is None:
            return
        spec = self.vocabulary.filter_template
        if spec is None:
            raise AdapterError("this backend has no filter templates")
        body[spec.body_key] = expr_params

    def _attach_grouping(self, body: dict[str, Any], query: QuerySpec) -> None:
        """Grouping axes onto a search body, when the query carries them.

        The scalar-query endpoint silently *ignores* grouping fields (measured), so a scalar query
        with ``group_by`` is refused here rather than silently becoming an ungrouped query.
        """
        if query.group_by is None:
            if any(axis is not None for axis in (query.group_size, query.strict_group_size)) or query.order_by:
                raise AdapterError("group_size/strict_group_size/order_by require a group_by field")
            return
        spec = self.vocabulary.group_by
        if spec is None:
            raise AdapterError("this backend has no grouping search")
        body[spec.field_key] = query.group_by
        if query.group_size is not None:
            body[spec.size_key] = query.group_size
        if query.strict_group_size is not None:
            body[spec.strict_key] = query.strict_group_size
        if query.order_by:
            body[spec.order_by_key] = [
                f"{item.field}:{item.direction}" for item in query.order_by
            ]

    def _full_text_search(self, query: QuerySpec) -> Request:
        """A BM25 query: raw text against the sparse field an analysed text field feeds.

        Measured on 3.0.3 (``scripts/probe_milvus_fts.py``): the body is the ordinary search shape
        with ``data`` holding a string list, ``annsField`` naming the function-output sparse field,
        and ``metric_type`` exactly ``BM25``. nq > 1 would need a list of strings in ``data`` and a
        block-per-vector response; this serializer keeps the family at nq = 1 until the oracle can
        reason about the blocks.
        """
        spec = self.vocabulary.full_text_search
        if spec is None:
            raise AdapterError("this backend has no full-text search")
        if not isinstance(query.text, str) or not query.text:
            raise AdapterError("a full-text search needs a non-empty query text")
        if not query.vector_field:
            raise AdapterError("a full-text search needs the sparse field as annsField")
        if query.extra_vectors:
            raise AdapterError("a full-text search is only expressible at nq = 1")
        if query.group_by is not None or query.group_size is not None or query.strict_group_size is not None:
            raise AdapterError("grouping is not measured for a full-text search")
        if query.search_aggregation is not None:
            raise AdapterError("faceted search is not measured for a full-text search")
        filter_string, expr_params = self._filter_body(query)
        top_k = query.limit + (query.offset or 0)
        body: dict[str, Any] = {
            "collectionName": query.collection,
            "data": [query.text],
            "annsField": query.vector_field,
            "limit": query.limit,
            "filter": filter_string,
            "outputFields": list(query.output_fields),
            "searchParams": {
                "metric_type": spec.metric,
                "params": bound_search_params(self.vocabulary, query.search_params, top_k),
            },
        }
        self._attach_expr_params(body, expr_params)
        if query.offset is not None:
            body["offset"] = query.offset
        return Request("POST", spec.endpoint, {"Content-Type": "application/json"}, body)

    def _analyze(self, query: QuerySpec) -> Request:
        """The text-analysis request: strings plus one analyzer selector.

        Measured on 3.0.3: ``text`` is required; ``fieldName`` uses that field's configured
        analyzer and needs the collection; ``analyzerParams`` is a JSON **string** that overrides
        the field analyzer; sending both is refused with 1100; ``withDetail``/``withHash`` add
        offsets/positions and token hashes. ``analyzerNames`` is accepted but silently ignored, so
        this adapter never sends it.
        """
        spec = self.vocabulary.analyzer
        if spec is None:
            raise AdapterError("this backend has no text-analysis endpoint")
        if not query.analyzer_texts:
            raise AdapterError("an analyzer request needs at least one text")
        if any(not isinstance(text, str) for text in query.analyzer_texts):
            raise AdapterError("analyzer texts must be strings")
        if query.analyzer_field is not None and query.analyzer_params is not None:
            raise AdapterError("fieldName and analyzerParams cannot be sent together")
        if query.analyzer_field is not None and not spec.supports_field_name:
            raise AdapterError("this backend does not accept a fieldName")
        if query.analyzer_params is not None and not isinstance(query.analyzer_params, str):
            raise AdapterError("analyzerParams must be a JSON string")
        body: dict[str, Any] = {"text": list(query.analyzer_texts)}
        if query.analyzer_field is not None:
            if not query.collection:
                raise AdapterError("a fieldName analyzer request needs a collection")
            body["collectionName"] = query.collection
            body["fieldName"] = query.analyzer_field
        if query.analyzer_params is not None:
            body["analyzerParams"] = query.analyzer_params
        if query.with_detail:
            body["withDetail"] = True
        if query.with_hash:
            body["withHash"] = True
        return Request("POST", spec.endpoint, {"Content-Type": "application/json"}, body)

    def _agg_search(self, query: QuerySpec) -> Request:
        """One faceted-search request: the ordinary search body plus the bucket plan.

        Measured on Milvus 3.0.3 (``scripts/probe_milvus_search_agg*.py``): the aggregation rides
        the search endpoint, the top-level ``limit`` is still a top-k -- it must be at least 1 and
        it does *not* bound the bucket counts -- and ``offset``, the grouping axes, ``orderByFields``
        and ``ids`` are all refused next to ``searchAggregation``. ``size * topHits.size`` and
        ``searchSize`` have to stay inside the endpoint's entry budget. Refusing those shapes here
        keeps the family's requests ones the server actually aggregates instead of rejects.
        """
        spec = self.vocabulary.search_aggregation
        if spec is None:
            raise AdapterError("this backend has no search aggregation")
        plan = query.search_aggregation
        if plan is None:
            raise AdapterError("a SEARCH_AGG query needs an aggregation plan")
        if query.offset is not None:
            raise AdapterError("offset is not supported with a search aggregation (measured 1100)")
        if (
            query.group_by is not None
            or query.group_size is not None
            or query.strict_group_size is not None
            or query.order_by
        ):
            raise AdapterError(
                "grouping axes and orderByFields cannot be combined with a search aggregation (measured 1100)"
            )
        if query.group_by_fields or query.aggregations:
            raise AdapterError("query-side grouping/aggregation belongs to the scalar-query endpoint")
        if query.limit < 1:
            # The top-k validator runs before the aggregation one: limit 0 is "topk [0] is invalid".
            raise AdapterError("a search aggregation needs a top-k of at least 1 (measured 1100)")
        filter_string, expr_params = self._filter_body(query)
        # The aggregation's per-bucket window is also an HNSW ``k`` for the underlying search:
        # the server rejects ``ef < k`` with 2042 even when the top-level limit is small. Raise
        # ``ef`` against the largest window the plan asks for, not just ``query.limit``.
        aggregation_window = max(
            query.limit,
            plan.search_size,
            plan.hit_limit(),
        )
        body: dict[str, Any] = {
            "collectionName": query.collection,
            "data": [list(vector) for vector in query.vectors()],
            "annsField": query.vector_field,
            "limit": query.limit,
            "filter": filter_string,
            "outputFields": list(query.output_fields),
            "searchParams": {
                "metric_type": query.metric,
                "params": bound_search_params(self.vocabulary, query.search_params, aggregation_window),
            },
        }
        self._attach_expr_params(body, expr_params)
        body[spec.body_key] = self._aggregation_body(plan, spec, query.nq())
        return Request(
            "POST", "/v2/vectordb/entities/search", {"Content-Type": "application/json"}, body
        )

    def _aggregation_body(
        self, plan: SearchAggregation, spec: SearchAggregationSpec, nq: int = 1
    ) -> dict[str, Any]:
        """Render one aggregation level, refusing every shape the endpoint is known to reject."""
        if not plan.fields:
            raise AdapterError("a search aggregation needs at least one field (measured 1100)")
        if plan.size < 1:
            raise AdapterError("search aggregation size must be positive (measured 1100)")
        if plan.entries(nq) > spec.entry_budget:
            # Measured: the budget covers nq and the nested level's bucket count, not just
            # size * topHits ("number of search_aggregation result entries is too large").
            raise AdapterError(
                f"{plan.entries(nq)} entries exceed the request budget {spec.entry_budget} (measured 1100)"
            )
        if plan.search_size and not (plan.size <= plan.search_size <= spec.entry_budget):
            raise AdapterError("searchSize must be >= size and inside the entry budget (measured 1100)")
        body: dict[str, Any] = {spec.fields_key: list(plan.fields), spec.size_key: plan.size}
        if plan.search_size:
            body[spec.search_size_key] = plan.search_size
        if plan.metrics:
            metrics: dict[str, Any] = {}
            for metric in plan.metrics:
                if not metric.alias:
                    raise AdapterError("a search aggregation metric needs a non-empty alias")
                if metric.alias in metrics:
                    raise AdapterError(f"duplicate search aggregation alias {metric.alias!r}")
                if metric.op not in spec.operators:
                    raise AdapterError(f"unsupported search aggregation operator {metric.op!r}")
                metrics[metric.alias] = {"op": metric.op, "fieldName": metric.field}
            body[spec.metrics_key] = metrics
        if plan.order:
            aliases = set(plan.aliases())
            for item in plan.order:
                if item.key != spec.key_alias and item.key not in aliases:
                    raise AdapterError(
                        f"order key {item.key!r} is neither the reserved key nor a metric alias (measured 1100)"
                    )
                if item.direction not in ("asc", "desc"):
                    raise AdapterError(f"unsupported order direction {item.direction!r}")
            body[spec.order_key] = [
                {"key": item.key, "direction": item.direction} for item in plan.order
            ]
        if plan.top_hits is not None:
            if plan.top_hits.size < 1:
                raise AdapterError("topHits.size must be positive (measured 1100)")
            top_hits: dict[str, Any] = {"size": plan.top_hits.size}
            if plan.top_hits.sort:
                top_hits["sort"] = [
                    {"fieldName": item.field, "direction": item.direction}
                    for item in plan.top_hits.sort
                ]
            body[spec.top_hits_key] = top_hits
        if plan.sub is not None:
            body[spec.sub_key] = self._aggregation_body(plan.sub, spec, nq)
        return body

    def _hybrid_search(self, query: QuerySpec) -> Request:
        """One hybrid request: N sub-searches over the vector fields plus a reranker.

        The wire facts were measured on Milvus 3.0.3 (``scripts/probe_milvus_hybrid.py``): the
        rerank block is required, sub data is a dense vector or -- for a BM25 function field --
        raw text, every sub-request shares one nq (the generator draws one vector per sub), and
        the top-level ``limit`` is optional. The response distance is the rerank score.
        """
        spec = self.vocabulary.hybrid_search
        if spec is None:
            raise AdapterError("this backend has no hybrid search endpoint")
        if not query.sub_requests:
            raise AdapterError("a hybrid query needs at least one sub-request")
        if query.extra_vectors:
            raise AdapterError("hybrid sub-requests share one nq; batch vectors are not expressible here")
        search: list[dict[str, Any]] = []
        for sub_request in query.sub_requests:
            sub_body: dict[str, Any] = {
                "data": [sub_request.data] if isinstance(sub_request.data, str) else [list(sub_request.data)],
                "annsField": sub_request.anns_field,
                "limit": sub_request.limit,
            }
            if sub_request.filter is not None:
                sub_body["filter"] = milvus_filter(sub_request.filter)
            if sub_request.search_params:
                sub_body["params"] = bound_search_params(
                    self.vocabulary, sub_request.search_params, sub_request.limit
                )
            search.append(sub_body)
        body: dict[str, Any] = {
            "collectionName": query.collection,
            "search": search,
            "rerank": {
                "strategy": query.rerank.strategy if query.rerank else "",
                "params": dict(query.rerank.params) if query.rerank else {},
            },
            "outputFields": list(query.output_fields),
        }
        # Top-level limit is optional on this endpoint (measured: missing means "the whole
        # deduplicated union"). The model's limit is 0 for "leave it out".
        if query.limit > 0:
            body["limit"] = query.limit
        if query.offset is not None:
            body["offset"] = query.offset
        return Request("POST", spec.endpoint, {"Content-Type": "application/json"}, body)

    def _scalar_query(self, query: QuerySpec) -> Request:
        """The scalar-only query: a predicate over the collection, with no vector involved.

        The body carries none of the search fields -- no ``data``, no ``annsField``, no
        ``searchParams.metric_type`` -- because there is no vector index in this path. ``limit`` and
        ``offset`` follow this endpoint's own rules (``offset + limit <= 16384``, and ``limit = 0``
        means every row), which is why the vocabulary names them separately from the search bounds.

        On this family the endpoint also answers *grouping and aggregation*: ``groupByFields`` names
        the keys and each aggregation is an expression in ``outputFields`` (measured on 3.0.3). The
        projection is then exactly the keys plus the aggregations -- any other field is refused --
        so it is built here instead of being taken from the query, and the two pagination rules the
        endpoint enforces are checked before the request is sent.
        """
        spec = self.vocabulary.scalar_query
        if spec is None:
            raise AdapterError("this backend has no scalar-query endpoint")
        if query.extra_vectors:
            raise AdapterError("a scalar query carries no vectors, so nq > 1 is not expressible")
        if query.group_by is not None:
            raise AdapterError("the scalar query endpoint silently ignores grouping (measured); refusing instead")
        aggregation = self.vocabulary.query_aggregation
        group_fields = tuple(query.group_by_fields)
        aggregations = tuple(query.aggregations)
        if (group_fields or aggregations) and aggregation is None:
            raise AdapterError("this backend has no query-side grouping or aggregation")
        limit = self._query_limit(query, aggregation)
        filter_string, expr_params = self._filter_body(query)
        body: dict[str, Any] = {
            "collectionName": query.collection,
            "filter": filter_string,
            "outputFields": list(self._query_output_fields(query, group_fields, aggregations)),
            **({"partitionNames": list(query.partition_names)} if query.partition_names else {}),
            "limit": limit,
        }
        self._attach_expr_params(body, expr_params)
        if group_fields:
            body[aggregation.group_by_key] = list(group_fields)
        if query.order_by:
            body[aggregation.order_by_key] = [
                f"{item.field}:{item.direction}" for item in query.order_by
            ]
        if query.offset is not None:
            body["offset"] = query.offset
        return Request("POST", spec.endpoint, {"Content-Type": "application/json"}, body)

    @staticmethod
    def _query_output_fields(
        query: QuerySpec,
        group_fields: tuple[str, ...],
        aggregations: tuple[str, ...],
    ) -> tuple[str, ...]:
        """What this query family may project.

        Measured on 3.0.3: with ``groupByFields`` the projection may contain only the grouping keys
        plus the aggregations ("output field 'price' is not allowed"), and an aggregate query
        without grouping projects only the aggregation expressions. Everything else keeps the
        configured projection.
        """
        if group_fields:
            return group_fields + aggregations
        if aggregations:
            return aggregations
        return tuple(query.output_fields)

    def _query_limit(self, query: QuerySpec, aggregation: QueryAggregationSpec | None) -> int:
        """The limit this query may carry, or a refusal naming the rule it would break.

        Two measured rules constrain it: ordering needs an explicit positive limit ("ORDER BY
        requires explicit limit"), and a ``count(*)`` combined with another aggregate cannot be
        paginated ("count entities with pagination is not allowed"), so that shape needs
        ``limit = 0``. Refusing here beats sending a request the backend is known to reject.
        """
        limit = query.limit
        if aggregation is None:
            return limit
        counts = [
            expression
            for expression in query.aggregations
            if expression == f"{aggregation.count_function}(*)"
        ]
        if (
            aggregation.count_with_others_requires_unbounded_limit
            and not query.group_by_fields
            and counts
            and len(query.aggregations) > 1
            and limit != 0
        ):
            raise AdapterError(
                "a count(*) combined with another aggregate cannot be paginated (measured 1100); limit must be 0"
            )
        if aggregation.order_requires_positive_limit and query.order_by and limit <= 0:
            raise AdapterError("query ordering needs an explicit positive limit (measured 1100)")
        return limit

    @staticmethod
    def _parsed(result: ExecutionResult) -> dict[str, Any] | None:
        """The response body as a dict, or ``None`` when the call failed or the body is not one."""
        if not result.succeeded or not result.body:
            return None
        try:
            payload = json.loads(result.body)
        except (json.JSONDecodeError, TypeError):
            return None
        return payload if isinstance(payload, dict) else None

    def rows(self, result: ExecutionResult) -> list[dict[str, Any]]:
        """Rows of a search response, flattened across query vectors in request order.

        Milvus answers a multi-vector request with one flat list: the first ``limit`` rows belong to
        the first query vector, the next ``limit`` to the second, and so on -- unless a range search
        is involved, in which case the blocks have different sizes (see ``Adapter.blocks``, which
        keeps one block per query vector for callers that need the split).

        An aggregation response is *not* a row list: ``data`` holds one bucket block per query
        vector. Returning those as rows would let row-shaped checks reason about a dict with a
        ``buckets`` key, so this family exposes no rows and the aggregation checks read
        :meth:`payload` instead.
        """
        payload = self._parsed(result)
        if payload is None or "aggTopks" in payload:
            return []
        data = payload.get("data")
        if not isinstance(data, list):
            return []
        return [row for row in data if isinstance(row, dict)]

    def payload(self, result: ExecutionResult) -> dict[str, Any]:
        """The raw response body of a family whose answer is not rows.

        Two shapes are exposed: an aggregation response (recognised by ``aggTopks``) and an
        analyzer response (``data.results``). Both are families whose checks cannot be expressed
        over ``rows``; keying on those markers keeps every other family on exactly the behaviour it
        had (an empty row list stays unexamined there).
        """
        payload = self._parsed(result)
        if payload is None:
            return {}
        data = payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("results"), list):
            return payload
        if "aggTopks" in payload:
            return payload
        # Management answers: a status object rather than rows or a faceted payload. Recognising
        # the shape keeps the lifecycle checks off the row path, which has nothing to read here.
        if isinstance(data, dict) and (
            "insertCount" in data
            or "has" in data
            or "compactionID" in data
            or "loadState" in data
        ):
            return payload
        return {}
