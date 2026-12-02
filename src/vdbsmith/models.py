"""Database-independent query representation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, ClassVar, Union


class QueryKind(str, Enum):
    """What a query asks the backend for.

    The first two are *searches*: they carry query vectors and are answered by the vector index
    (``FILTERED_VECTOR`` adds a scalar predicate that pre-filters the candidates). ``QUERY`` is a
    scalar-only *query*: no vector, no index, just a predicate evaluated over the collection --
    Milvus answers it on ``/v2/vdbe/entities/query`` rather than on the search endpoint, with its
    own bounds. The two families differ in more than the endpoint, which is why they are separate
    kinds rather than a flag.
    """

    VECTOR = "vector"
    FILTERED_VECTOR = "filtered_vector"
    QUERY = "query"
    HYBRID = "hybrid"
    # Faceted search: a search whose *response* is buckets over scalar fields rather than a page
    # of rows. It rides the search endpoint but is a separate family because every dependent
    # convention differs -- the top-k limit no longer bounds the answer, ``offset`` is refused,
    # there is no row list to check, and the bucketing parameters have their own bounds.
    SEARCH_AGG = "search_agg"
    # Direct facet counts: a scalar-only family that asks the backend to count values of one
    # indexed field. It is a separate kind because the answer is ``[{value,count}]`` rather than
    # rows or search-aggregation buckets, and because Qdrant exposes it on its own endpoint.
    FACET = "facet"
    # Full-text search: a BM25 query against a sparse field produced by an analysed text field.
    # It rides the ordinary search endpoint, but carries raw text instead of a dense vector and
    # scores by BM25, so its oracle reads a token index rather than a distance ordering.
    FTS = "fts"
    # Text analysis: a request to the analyzer endpoint, whose answer is token streams rather than
    # rows. It is not a search at all (the collection is optional), but it shares the payload
    # channel with the faceted family because its checks cannot be expressed over rows.
    ANALYZER = "analyzer"
    # Management-plane request: create/drop a collection, insert, flush, load, build an index.
    # It shares the request/executor/archive channel with the query kinds, but its answer is a
    # status rather than rows, so its checks are post-conditions and the row checks must skip it.
    LIFECYCLE = "lifecycle"


class OpKind(str, Enum):
    """The management operations a lifecycle request can carry.

    Each value names one endpoint in the backend's ``LifecycleSpec``; the payload is built from
    ``QuerySpec.op_args``. The set is deliberately small: it is the part of the management plane a
    run can drive and then clean up again.
    """

    CREATE_COLLECTION = "create_collection"
    DROP_COLLECTION = "drop_collection"
    DESCRIBE_COLLECTION = "describe_collection"
    HAS_COLLECTION = "has_collection"
    INSERT = "insert"
    FLUSH = "flush"
    LOAD = "load"
    RELEASE = "release"
    CREATE_INDEX = "create_index"
    LIST_INDEXES = "list_indexes"
    DROP_INDEX = "drop_index"
    COMPACT = "compact"
    CREATE_PARTITION = "create_partition"
    DROP_PARTITION = "drop_partition"
    UPSERT = "upsert"
    DELETE = "delete"
    CREATE_ALIAS = "create_alias"
    DROP_ALIAS = "drop_alias"
    LIST_ALIASES = "list_aliases"
    CREATE_DATABASE = "create_database"
    DROP_DATABASE = "drop_database"
    TRUNCATE = "truncate"
    LIST_COLLECTIONS = "list_collections"
    RENAME_COLLECTION = "rename_collection"
    ALTER_COLLECTION_PROPERTIES = "alter_collection_properties"
    GET_LOAD_STATE = "get_load_state"
    REFRESH_LOAD = "refresh_load"
    DESCRIBE_INDEX = "describe_index"
    LIST_PARTITIONS = "list_partitions"
    LIST_DATABASES = "list_databases"
    DESCRIBE_DATABASE = "describe_database"
    ALTER_DATABASE = "alter_database"
    GET_COMPACTION_STATE = "get_compaction_state"
    ADD_COLLECTION_FIELD = "add_collection_field"
    LOAD_PARTITION = "load_partition"
    RELEASE_PARTITION = "release_partition"
    COLLECTION_STATISTICS = "collection_statistics"


class Phase(str, Enum):
    VALID = "valid"
    BOUNDARY = "boundary"
    INVALID = "invalid"
    # Fully random queries with per-query random parameters; see vdbsmith.randomgen. Unlike
    # the other phases this one is not a value domain the axes own -- it draws its own values
    # so it cannot disturb the deterministic draw order.
    RANDOM = "random"


@dataclass(frozen=True)
class Filter:
    """One comparison of a scalar field against a literal."""

    field: str
    operator: str
    value: Any


@dataclass(frozen=True)
class InSet:
    """``field in [..]``, or ``field not in [..]`` when ``negated``."""

    field: str
    values: tuple[Any, ...]
    negated: bool = False


@dataclass(frozen=True)
class Like:
    """``field like "pattern"``, with ``%`` and ``_`` as the wildcards Milvus uses."""

    field: str
    pattern: str


@dataclass(frozen=True)
class IsNull:
    """``field is null``, or ``field is not null`` when ``negated``."""

    field: str
    negated: bool = False


@dataclass(frozen=True)
class Not:
    operand: "FilterExpression"


@dataclass(frozen=True)
class And:
    operands: tuple["FilterExpression", ...]


@dataclass(frozen=True)
class Or:
    operands: tuple["FilterExpression", ...]


@dataclass(frozen=True)
class RawFilter:
    """A backend expression kept verbatim, for JSON/Array predicates the scalar model cannot express."""

    expression: str


# Every filter shape a query may carry: comparisons as leaves, everything else composing them.
# The tree is the canonical form; each adapter owns how (or whether) it can be rendered, and
# ``vdbsmith.expressions`` owns evaluation and the black-box feature signature.
FilterExpression = Union[Filter, InSet, Like, IsNull, Not, And, Or, RawFilter]


@dataclass(frozen=True)
class OrderByField:
    """One group-ordering key: a scalar field and the direction groups should run in."""

    field: str
    direction: str  # "asc" | "desc"


@dataclass(frozen=True)
class TemplateSlot:
    """One leaf of a filter that is sent as a named value instead of an inline literal.

    ``leaf_index`` counts the tree's leaves in traversal order (see
    :func:`vdbsmith.expressions.iter_leaves`), and ``name`` is the placeholder the expression
    uses (``{name}`` on Milvus). Which leaves may be templated is the backend's declaration
    (:class:`vdbsmith.adapters.base.FilterTemplateSpec`); the value itself is derived from the
    leaf, so it is never duplicated here.
    """

    leaf_index: int
    name: str


@dataclass(frozen=True)
class FilterTemplate:
    """How a filter is rendered with expression placeholders instead of inline literals.

    The filter tree stays the canonical, evaluable form -- the oracle keeps checking it -- while
    this record says which leaves the adapter should send as ``exprParams`` values. Keeping the
    plan separate from the tree is what lets a generic generator choose slots without knowing a
    backend's expression language, and lets the adapter derive the parameter values itself.
    """

    slots: tuple[TemplateSlot, ...]


@dataclass(frozen=True)
class HybridSubRequest:
    """One ANN sub-search of a hybrid request, against one vector field.

    ``data`` is either a dense vector (``list[float]``) or raw text for a backend that
    ranks text against a BM25 function field (Milvus: the field's data type decides which
    form is legal, and a text query must be a string -- both measured).
    """

    anns_field: str
    data: list[float] | str
    limit: int
    filter: FilterExpression | None = None
    search_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RerankSpec:
    """How a hybrid response merges its sub-results into one ranking."""

    strategy: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AggregationMetric:
    """One named aggregate computed per bucket (``{"op": "avg", "fieldName": "price"}``)."""

    alias: str
    op: str
    field: str


@dataclass(frozen=True)
class AggregationOrder:
    """One bucket-ordering key.

    Measured on Milvus 3.0.3: a key is either the reserved bucket-key alias (``_key``) or a
    metric alias. Field names and ``count`` are refused -- the error names both halves of the
    domain: "order key ... is neither reserved key nor metric alias".
    """

    key: str
    direction: str  # "asc" | "desc"


@dataclass(frozen=True)
class AggregationSort:
    """One per-bucket hit-ordering key."""

    field: str
    direction: str


@dataclass(frozen=True)
class AggregationTopHits:
    """How many entities a bucket aggregates and returns.

    ``size`` is *per bucket* and it doubles as the aggregation window: a bucket's ``count`` is the
    number of entities aggregated into it, capped by this value (measured: a group of 264 reports
    200 with ``size = 200`` and 264 with ``size = 300``). Leaving the whole block out aggregates
    exactly one entity per bucket and returns no hits at all.
    """

    size: int
    sort: tuple[AggregationSort, ...] = ()


@dataclass(frozen=True)
class SearchAggregation:
    """A faceted-search request: buckets over scalar keys, with metrics, hits and sub-buckets.
    Every bound here was measured on Milvus 3.0.3 (``scripts/probe_milvus_search_agg*.py``):
    ``size`` counts buckets and may exceed the number of distinct values, ``search_size`` is a
    resource hint whose unset value is ``0``, ``top_hits.size`` is the per-bucket window, ``order``
    takes ``_key`` or a metric alias, and ``size * top_hits.size`` has to stay inside the
    endpoint's entry budget.
    """

    fields: tuple[str, ...]
    size: int
    search_size: int = 0
    metrics: tuple[AggregationMetric, ...] = ()
    order: tuple[AggregationOrder, ...] = ()
    top_hits: AggregationTopHits | None = None
    sub: "SearchAggregation | None" = None

    def aliases(self) -> tuple[str, ...]:
        """The metric aliases defined at this level, in request order."""
        return tuple(metric.alias for metric in self.metrics)

    def hit_limit(self) -> int:
        """How many entities this level aggregates per bucket.

        Unset ``top_hits`` means one entity per bucket (measured), which is why the budget and the
        "at most this many hits" bound both still have a number to work with.
        """
        return 1 if self.top_hits is None else self.top_hits.size

    def entry_count(self) -> int:
        """The entries this level asks the endpoint to materialise: ``size`` x hits per bucket."""
        return self.size * self.hit_limit()

    def entries(self, nq: int = 1) -> int:
        """The entries this plan makes the endpoint materialise, measured on Milvus 3.0.3.

        The endpoint enforces one entry budget over the *whole request*, and the number it counts
        is not the naive ``size * topHits``:

        * ``nq`` multiplies it -- ``size=3, topHits=2000`` is accepted for one query vector and
          refused for two (measured);
        * a level with a sub-aggregation is scaled by the sub-level's bucket count --
          ``size=33, topHits=264`` is accepted without a sub-level, refused with ``sub.size=2``,
          and accepted again with ``sub.size=1`` (measured);
        * the nested level has its own bound, scaled by its parent's bucket count --
          ``sub.size * sub.topHits`` alone is not what the server checks (measured).

        So each level counts ``nq * parent_size * size * hit window``, multiplied at the root by
        the sub-level's bucket count.
        """
        total = 0
        level: SearchAggregation | None = self
        parent_size = 1
        while level is not None:
            multiplier = level.sub.size if level.sub is not None else 1
            total = max(total, nq * parent_size * level.size * level.hit_limit() * multiplier)
            parent_size = level.size
            level = level.sub
        return total

    def walk(self) -> tuple["SearchAggregation", ...]:
        """This level followed by every nested sub-aggregation, outermost first."""
        levels: list[SearchAggregation] = [self]
        current = self.sub
        while current is not None:
            levels.append(current)
            current = current.sub
        return tuple(levels)


@dataclass(frozen=True)
class FacetRequest:
    """One direct facet request: count values of a single indexed scalar field.

    ``limit`` lives on ``QuerySpec`` because it is the request's top-k axis; ``exact`` asks the
    backend for an exact count instead of an approximate one. The Qdrant endpoint returns
    ``result.hits`` as ``{value, count}`` pairs, which the facet oracle compares with the profiled
    column counts.
    """

    field: str
    exact: bool = True
    #: Whether the request omits ``limit`` and relies on the backend's default. ``QuerySpec.limit``
    #: still holds that default so the oracle can bound the bucket list without a special shape.
    use_default_limit: bool = False


@dataclass(frozen=True)
class TextPredicate:
    """A ``TEXT_MATCH`` or ``PHRASE_MATCH`` predicate kept beside the scalar filter.

    Keeping it out of the scalar filter tree is deliberate: that tree's evaluator is scalar-only,
    while the text predicate's expected set comes from the profiled token index. The adapter joins
    the two on the wire with ``&&``; the oracle checks them separately.
    """

    field: str
    text: str
    slop: int | None = None

    @property
    def is_phrase(self) -> bool:
        return self.slop is not None


@dataclass(frozen=True)
class QuerySpec:
    """Canonical query intent; adapters own backend-specific wire formats."""

    query_id: str
    kind: QueryKind
    phase: Phase
    collection: str
    vector_field: str
    vector: list[float]
    limit: int
    metric: str
    filter: FilterExpression | None = None
    #: A semantics-preserving rewrite of ``filter`` for the expression-equivalence companion.
    equivalent_filter: FilterExpression | None = None
    #: Whether this query used the opt-in adversarial literal corpus.
    literal_chaos: bool = False
    #: Whether this query used the opt-in vector/nq/search-parameter chaos corpus.
    search_chaos: bool = False
    #: Whether ``filter`` is a backend JSON/Array expression kept verbatim.
    json_array_filter: bool = False
    text: str | None = None
    search_params: dict[str, Any] = field(default_factory=dict)
    output_fields: tuple[str, ...] = ()
    #: Restrict the request to these partitions. Empty means every partition, which is
    #: what an unscoped request does.
    partition_names: tuple[str, ...] = ()
    parent_id: str | None = None
    # Request-level axes beyond top-k. ``offset`` skips the first N matches of the same query;
    # ``extra_vectors`` carries additional query vectors in one request (nq > 1). Both are
    # optional, and both make the request's expected shape checkable by an oracle.
    offset: int | None = None
    extra_vectors: tuple[list[float], ...] = ()
    # Grouping search: ``group_by`` names the scalar field; ``group_size`` the rows per group
    # (Milvus default 1); ``strict_group_size`` whether the group size is enforced exactly; and
    # ``order_by`` sorts the *groups* by each group's top entity. All optional: unset means the
    # request is an ordinary search. The oracle reads them to check the group shape.
    group_by: str | None = None
    group_size: int | None = None
    strict_group_size: bool | None = None
    order_by: tuple[OrderByField, ...] = ()
    # Query-side grouping and aggregation, the scalar-query endpoint's own family: distinct from
    # ``group_by`` above, which is *search* grouping on the vector index. ``group_by_fields`` names
    # the scalar keys, ``aggregations`` holds the expressions (``count(*)``, ``sum(price)``, ...)
    # whose values replace the projection, and on this family ``order_by`` sorts the resulting rows
    # (or groups) rather than search groups. All three are optional; unset means an ordinary query.
    group_by_fields: tuple[str, ...] = ()
    aggregations: tuple[str, ...] = ()
    # Filter templates: when set, the adapter sends these leaves as typed ``exprParams`` values
    # instead of inline literals. ``filter`` remains the canonical tree the oracle evaluates.
    filter_template: FilterTemplate | None = None
    # Hybrid search: the sub-requests plus the reranker that merges them. Only meaningful when
    # ``kind`` is ``HYBRID``; the top-level ``limit`` is the post-rerank page size.
    sub_requests: tuple[HybridSubRequest, ...] = ()
    rerank: RerankSpec | None = None
    # Faceted search: the bucket plan. Only meaningful when ``kind`` is ``SEARCH_AGG``; the
    # response is buckets rather than rows, so the row-level checks stay silent and the
    # aggregation checks take over.
    search_aggregation: SearchAggregation | None = None
    # Direct facet counts: only meaningful when ``kind`` is ``FACET``. ``limit`` is the maximum
    # number of value/count pairs, and the adapter owns the endpoint-specific body keys.
    facet: FacetRequest | None = None
    # Text analysis: the strings to analyse and which analyzer to use. Exactly one of
    # ``analyzer_field`` (use the field's configured analyzer) and ``analyzer_params`` (an inline
    # JSON analyzer config) is usually set; both unset means the backend's default analyzer.
    # ``with_detail``/``with_hash`` ask for offsets/positions and token hashes respectively.
    analyzer_texts: tuple[str, ...] = ()
    analyzer_field: str | None = None
    analyzer_params: str | None = None
    with_detail: bool = False
    with_hash: bool = False
    # Full-text search: the analysed source field whose BM25 function produced ``vector_field``.
    # The oracle uses it to look up the profiled token index (the sparse field itself is opaque).
    text_field: str | None = None
    # TEXT_MATCH / PHRASE_MATCH: a text predicate joined to the scalar filter with ``&&``.
    text_predicate: TextPredicate | None = None
    # Negative probes: the tag of the single invalid mutation applied to a valid query, and the
    # response codes that are a legitimate refusal of that shape. Both are empty for a normal query
    # and are part of the identity only when set (so existing ids do not move).
    negative: str | None = None
    expected_codes: tuple[int, ...] = ()
    #: HTTP statuses that are a legitimate refusal when the backend reports errors through HTTP
    #: rather than a body code (Qdrant: 400/404/422). Empty keeps the Milvus code-only rule.
    expected_status: tuple[int, ...] = ()
    #: A substring that a legitimate refusal's message must contain, when the backend's error
    #: code is too coarse to distinguish the case. Empty means "any message".
    expected_message: str | None = None
    # Selectivity probe: the band whose predicate replaced the normal filter (``zero``, ``one``,
    # ``small``, ``half``, ``all``). Part of the identity only when set.
    selectivity: str | None = None
    # Lifecycle request: which management operation to issue, and the payload it carries.
    # ``op_args`` is a tuple of pairs rather than a dict so the query stays hashable and its
    # identity is stable for the same key order.
    op: str | None = None
    op_args: tuple[tuple[str, Any], ...] = ()

    # Optional axes left out of the id payload while they hold their default, so growing the
    # model does not renumber every query that does not use the new axis.
    _OPTIONAL_IDENTITY: ClassVar[tuple[tuple[str, Any], ...]] = (
        ("offset", None),
        ("extra_vectors", ()),
        ("group_by", None),
        ("group_size", None),
        ("strict_group_size", None),
        ("order_by", ()),
        ("group_by_fields", ()),
        ("aggregations", ()),
        ("filter_template", None),
        ("equivalent_filter", None),
        ("literal_chaos", False),
        ("search_chaos", False),
        ("json_array_filter", False),
        ("sub_requests", ()),
        ("rerank", None),
        ("search_aggregation", None),
        ("facet", None),
        ("analyzer_texts", ()),
        ("analyzer_field", None),
        ("analyzer_params", None),
        ("with_detail", False),
        ("partition_names", ()),
        ("with_hash", False),
        ("text_field", None),
        ("text_predicate", None),
        ("negative", None),
        ("expected_codes", ()),
        ("expected_status", ()),
        ("expected_message", None),
        ("selectivity", None),
        ("op", None),
        ("op_args", ()),
    )

    def nq(self) -> int:
        """How many query vectors this request carries."""
        return 1 + len(self.extra_vectors)

    def vectors(self) -> tuple[list[float], ...]:
        """The primary query vector followed by any additional ones, in request order."""
        return (self.vector, *self.extra_vectors)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["kind"] = self.kind.value
        result["phase"] = self.phase.value
        # New optional companion-only axes stay out of the archive when unset, so adding them
        # does not renumber/digest every existing query.
        if result.get("equivalent_filter") is None:
            result.pop("equivalent_filter", None)
        if not result.get("literal_chaos"):
            result.pop("literal_chaos", None)
        if not result.get("search_chaos"):
            result.pop("search_chaos", None)
        if not result.get("json_array_filter"):
            result.pop("json_array_filter", None)
        if result.get("facet") is None:
            result.pop("facet", None)
        return result

    def identity(self) -> dict[str, Any]:
        """Content that names the query in ``query_id``.

        Provenance (``query_id``/``parent_id``) and optional request axes that were never set are
        excluded: the same generated query keeps the same id across model growth, which is what
        coverage attribution and crash reproduction rely on. ``phase`` is kept because ids have
        always been phase-dependent, and renumbering every query would invalidate stored
        coverage records for no gain.
        """
        payload = self.to_dict()
        for key in ("query_id", "parent_id"):
            payload.pop(key, None)
        for key, default in self._OPTIONAL_IDENTITY:
            if payload.get(key) == default:
                payload.pop(key, None)
        return payload


@dataclass(frozen=True)
class Request:
    method: str
    path: str
    headers: dict[str, str]
    body: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
