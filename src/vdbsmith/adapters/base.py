"""The backend extension point: a generic adapter contract, a registry, and a vocabulary.

Nothing in this module knows a backend by name. A backend plugs in by subclassing
:class:`Adapter`, declaring a :class:`Vocabulary` that describes its query surface, and
registering itself:

```python
@register_adapter("milvus")
class MilvusAdapter(Adapter):
    vocabulary = MILVUS_VOCABULARY

    def serialize(self, query): ...
    def rows(self, result): ...
```

Why a vocabulary instead of capability flags: the generic modules (generator, random phase,
oracle, scheduler) previously hard-coded one backend's knowledge -- top-k bound, parameter names,
score field, which metrics sort by similarity, which filter nodes exist. Every one of those is a
property of the *backend's query surface*, so they live in one object the backend owns and the
generic code reads. Adding a backend then means writing one module, not editing six.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..errors import AdapterError
from ..executor import ExecutionResult
from ..expressions import ALL_FILTER_FEATURES, FILTER_COMPARISON, FILTER_IN, FILTER_LIKE
from ..models import QueryKind, QuerySpec, Request

__all__ = [
    "Adapter",
    "AdapterError",
    "AnalyzerSpec",
    "FilterTemplateSpec",
    "FullTextSearchSpec",
    "GroupBySpec",
    "HybridSearchSpec",
    "LifecycleSpec",
    "NEUTRAL_VOCABULARY",
    "QueryAggregationSpec",
    "RangeSearchSpec",
    "ScalarQuerySpec",
    "SearchAggregationSpec",
    "Vocabulary",
    "available_adapters",
    "bound_search_params",
    "register_adapter",
    "resolve_adapter",
]


@dataclass(frozen=True)
class RangeSearchSpec:
    """The two search parameters that bound a score, and the order the metric requires.

    Milvus names them ``radius`` (the lower bound on the score for similarity metrics) and
    ``range_filter`` (the upper bound), and *requires* ``range_filter > radius`` for IP/COSINE --
    the reverse of what it requires for L2. Naming the relation here is what lets the random phase
    derive a satisfying pair for any backend instead of encoding Milvus' rule.
    """

    lower: str
    upper: str
    #: Whether a similarity metric needs the upper parameter to be numerically above the lower one.
    similarity_upper_above_lower: bool = True

    def lower_below_upper(self, similarity: bool) -> bool:
        """Whether ``lower`` has to be numerically below ``upper`` for this metric.

        For Milvus, similarity metrics need ``radius < range_filter`` while distance metrics need
        ``radius > range_filter``, so the answer flips with the metric family.
        """
        if similarity:
            return self.similarity_upper_above_lower
        return not self.similarity_upper_above_lower

    def accepts(self, upper_value: float, lower_value: float, similarity: bool) -> bool:
        """Whether the pair is one the backend will search with instead of rejecting."""
        return (lower_value < upper_value) == self.lower_below_upper(similarity)


@dataclass(frozen=True)
class ScalarQuerySpec:
    """A backend's scalar-only query: where it goes, and what its window/limit conventions are.

    A scalar query is a different family from a search -- no vectors, no index, and in Milvus' case
    a different endpoint, a different bound *and* a different meaning for ``limit = 0`` (it returns
    every row instead of failing). Declaring that here is what lets the generator draw for the
    family without knowing the backend, and lets every dependent behaviour stop when a backend has
    no such endpoint.
    """

    endpoint: str
    #: Bound on ``offset + limit`` where the backend has one.
    window_limit: int | None = None
    #: Whether ``limit = 0`` removes the page limit instead of being invalid (Milvus: yes, but only
    #: together with a non-empty predicate, and an empty one is rejected outright -- both measured).
    limit_zero_means_all: bool = False
    #: Whether a query must carry a predicate; a backend without one would scan everything.
    requires_filter: bool = True
    #: Rows a single request may return when ``limit = 0`` is used as "everything matching".
    #: Milvus answers every row in one page, so it leaves this ``None``. A backend whose query
    #: API has no unbounded form (Qdrant) declares a cap; the adapter sends that many rows and
    #: the cross-endpoint checks stay silent once the collection is larger than the cap.
    all_rows_cap: int | None = None

    def effective_limit_cap(self, topk_max: int | None) -> int | None:
        """The largest limit either bound allows, or ``None`` when neither is known."""
        bounds = [bound for bound in (topk_max, self.window_limit) if bound is not None]
        return min(bounds) if bounds else None


@dataclass(frozen=True)
class GroupBySpec:
    """A backend's grouping search: the body keys and the measured group-size bound.

    All facts measured on Milvus 3.0.3 (``scripts/probe_milvus_grouping.py``): the REST key is
    ``groupingField`` -- ``groupByField`` and ``group_by_field`` are silently ignored -- ``limit``
    counts *groups* rather than rows, ``offset`` skips groups, ``orderByFields`` orders groups by
    each group's top entity while rows inside a group stay score-ordered, and ``groupSize`` must
    be a positive integer up to the server's configured max (measured 10).
    ``group_size_max=None`` means "no measured bound", which stops the group-size draw rather
    than guessing one.
    """

    #: The body key that carries the grouping field.
    field_key: str = "groupingField"
    size_key: str = "groupSize"
    strict_key: str = "strictGroupSize"
    order_by_key: str = "orderByFields"
    #: Largest accepted group size (Milvus: server-configured max group size, measured 10).
    group_size_max: int | None = None
    #: Client-side draw budget when the server publishes no group-size bound. Kept separate from
    #: ``group_size_max`` because an unbounded backend must not be sent ``max + 1`` as a negative
    #: probe, while the generator still needs a range to draw from.
    group_size_probe_max: int | None = None
    #: Whether the backend enforces an exact group size. Qdrant's ``group_size`` is best-effort,
    #: so the strict-size checks and the strict batch shape must stay silent there.
    supports_strict: bool = True
    #: Whether the backend can order groups by a payload field (Milvus ``orderByFields``).
    supports_order_by: bool = True
    #: Whether the grouping endpoint accepts an offset (Qdrant's ``query/groups`` does not).
    supports_offset: bool = True
    #: Whether a grouped request supports nq>1 in one call. Qdrant's groups endpoint takes one
    #: query; the generator drops extra vectors instead of sending an ignored field.
    supports_batch: bool = True
    #: Whether the ungrouped companion relation is a contract. Qdrant forms groups from a deeper
    #: candidate pool than ``limit * group_size`` ungrouped rows, so the cross-response check must
    #: stay silent there until a deeper probe establishes the relation.
    cross_response_stable: bool = True
    #: Scalar field types this endpoint accepts as a group key. ``None`` means every declared type;
    #: Qdrant accepts string/number keys, not bool.
    field_types: frozenset[str] | None = None

    def allows_field(self, field_type: str) -> bool:
        """Whether a scalar field of this type can be used as the group key."""
        return self.field_types is None or field_type in self.field_types

    def draw_size_max(self) -> int | None:
        """The bound the random phase should draw ``group_size`` inside."""
        return self.group_size_probe_max if self.group_size_probe_max is not None else self.group_size_max


@dataclass(frozen=True)
class HybridSearchSpec:
    """A backend's hybrid search: the endpoint, the sub-request bound, and its rerankers.

    Measured on Milvus 3.0.3 (``scripts/probe_milvus_hybrid.py``): every sub-request must carry
    the same nq (the generator draws nq=1), sub limits obey the search top-k bound, the rerank
    block is required, ``rrf`` takes ``k`` in ``(0, 16384)`` exclusive with default 60, and
    ``weighted`` takes one weight per sub-request, each in ``[0, 1]``. The response distance *is*
    the rerank score: ``sum(1/(k+rank))`` per list for rrf, ``sum(w_i * s_i)`` for weighted --
    both verified row by row, which is what lets the oracle recompute the exact ranking.
    """

    endpoint: str
    #: Largest accepted sub-request limit (the same top-k bound the search endpoint applies).
    sub_limit_max: int | None = None
    #: Reranker name -> the parameter names that strategy understands. A name outside this map
    #: is never drawn; no entry means the backend has no reranker at all.
    rerankers: Mapping[str, frozenset[str]] = field(default_factory=dict)
    #: Smallest accepted sub-request limit. Qdrant requires a prefetch to cover the main page, so
    #: a backend that fuses after prefetching declares a floor instead of drawing 1.
    sub_limit_min: int = 1
    #: ``k`` values worth drawing for reciprocal-rank fusion. The oracle recomputes the exact
    #: score from this value, so a backend that rejects a value must not list it.
    rrf_k_pool: tuple[float, ...] = (60, 100, 1000, 1, 16383)
    #: Where a rank starts in the backend's RRF formula: Milvus counts the first row as rank 1,
    #: Qdrant counts it as rank 0. The oracle's exact-score recompute reads this.
    rrf_rank_base: int = 1
    #: ``k`` the backend uses when the request leaves it out.
    rrf_default_k: float = 60.0
    #: Whether a fusion's prefetches must cover the main page (``limit + offset``). Qdrant requires
    #: this; Milvus lets every sub-request carry its own independent limit.
    prefetch_covers_page: bool = False
    #: Strategies whose score the oracle can recompute exactly. A strategy outside this set is
    #: still generated when declared, but its cross-response score check stays silent.
    exact_scoring: frozenset[str] = frozenset({"rrf", "weighted"})


@dataclass(frozen=True)
class QueryAggregationSpec:
    """A backend's query-side grouping/aggregation: body keys, function domain and its rules.

    This is the *scalar query* endpoint's own grouping, not search grouping: Milvus answers it on
    ``/entities/query`` with ``groupByFields``/``orderByFields`` and aggregation expressions placed
    in ``outputFields``. Every fact below was measured on Milvus 3.0.3
    (``scripts/probe_milvus_query_agg.py``): ``count``/``sum``/``avg``/``min``/``max`` are the
    accepted functions, ``limit`` counts *groups* while ``offset`` skips them, grouping projects
    only the grouping keys plus the aggregations, ``orderByFields`` needs an explicit positive
    limit, and a ``count(*)`` combined with another aggregate cannot be paginated (``limit`` must
    be ``0``).
    """

    #: The body key carrying the grouping keys.
    group_by_key: str = "groupByFields"
    #: The body key carrying the row/group ordering.
    order_by_key: str = "orderByFields"
    #: The count function's name; ``count(*)`` is spelled from it.
    count_function: str = "count"
    #: Aggregations the backend accepts over a numeric field.
    numeric_functions: tuple[str, ...] = ("sum", "avg", "min", "max")
    #: A ``count(*)`` combined with another aggregate cannot be paginated (Milvus: ``limit`` 0).
    count_with_others_requires_unbounded_limit: bool = True
    #: Ordering needs an explicit positive limit (Milvus: "ORDER BY requires explicit limit").
    order_requires_positive_limit: bool = True


@dataclass(frozen=True)
class SearchAggregationSpec:
    """A backend's faceted search: body keys, the metric domain and the entry budget.

    Measured on Milvus 3.0.3 (``scripts/probe_milvus_search_agg*.py``). The wire facts that matter
    to a generator are: ``size`` counts buckets and may exceed the distinct-value count,
    ``topHits.size`` is the per-bucket aggregation window (a bucket's ``count`` is capped by it),
    ``order`` accepts only the reserved bucket-key alias or a metric alias, ``sum``/``avg`` are
    refused over a non-numeric field while ``min``/``max`` are accepted over a string, and
    ``size * topHits.size`` (as well as ``searchSize``) must not exceed the entry budget -- the
    server answers ``number of search_aggregation result entries is too large`` (1100) otherwise.
    """

    #: The body key carrying the aggregation plan.
    body_key: str = "searchAggregation"
    fields_key: str = "fields"
    size_key: str = "size"
    search_size_key: str = "searchSize"
    metrics_key: str = "metrics"
    order_key: str = "order"
    top_hits_key: str = "topHits"
    sub_key: str = "subAggregation"
    #: Largest ``size * topHits.size`` (and largest ``searchSize``) the endpoint accepts.
    entry_budget: int = 10_000
    #: Aggregation operators the backend accepts.
    operators: frozenset[str] = frozenset({"avg", "sum", "min", "max", "count"})
    #: Operators that need a numeric field; the rest also accept a string field (measured).
    numeric_operators: frozenset[str] = frozenset({"avg", "sum"})
    #: The reserved order key naming the bucket key instead of a metric alias.
    key_alias: str = "_key"


@dataclass(frozen=True)
class FullTextSearchSpec:
    """A backend's BM25 full-text search: where it goes and which metric it requires.

    Measured on Milvus 3.0.3 (``scripts/probe_milvus_fts.py``): full-text search is the ordinary
    ``/entities/search`` endpoint with ``data`` holding raw strings, ``annsField`` naming the sparse
    field a BM25 function writes, and ``searchParams.metric_type`` equal to ``BM25``. The score is a
    BM25 similarity (larger is more relevant), multi-word queries are a union, and a document that
    contains both words scores the sum of the single-word scores.
    """

    endpoint: str
    metric: str = "BM25"
    #: Whether the query's ``text_field`` is itself the indexed payload field (Qdrant) rather
    #: than the source of a function-generated sparse field (Milvus).
    source_is_field: bool = False


@dataclass(frozen=True)
class LifecycleSpec:
    """A backend's management endpoints, one per lifecycle operation.

    The generator never invents an endpoint: it draws an operation from ``ops`` and the adapter
    renders it through ``endpoints``. ``async_ops`` names the operations whose effect is not
    visible when the call returns (load, flush, compaction), which is what tells the checker to
    poll a state probe instead of asserting immediately.
    """

    #: Operation name (``OpKind`` value) -> the path its request goes to.
    endpoints: Mapping[str, str]
    #: Operations this backend accepts; anything else is never drawn nor rendered.
    ops: frozenset[str]
    #: Operations whose completion has to be polled before the post-condition can be checked.
    async_ops: frozenset[str] = frozenset()
    #: Body keys the backend uses for the collection, database and partition names, so a backend
    #: with another spelling does not need its own serializer for the shared fields.
    collection_key: str = "collectionName"
    database_key: str = "dbName"
    partition_key: str = "partitionName"
    #: Capabilities the lifecycle state machine must respect. Milvus supports all of them; a
    #: backend without load/flush/partition/compaction/aliases/databases declares the missing
    #: ones false so the drawer never asks for an operation it does not advertise.
    supports_flush: bool = True
    supports_load: bool = True
    supports_index: bool = True
    supports_partitions: bool = True
    supports_compaction: bool = True
    supports_aliases: bool = True
    supports_databases: bool = True
    supports_release: bool = True
    #: Where the response body carries the operation result, and the keys its fields use. The
    #: defaults are the Milvus ``data`` object; a backend whose management answer is
    #: ``result``/``exists`` can declare that here without changing the oracle.
    response_key: str = "data"
    insert_count_key: str | None = "insertCount"
    has_key: str | None = "has"
    compaction_id_key: str | None = "compactionID"
    load_state_key: str | None = "loadState"
    describe_name_key: str | None = "collectionName"


@dataclass(frozen=True)
class AnalyzerSpec:
    """A backend's text-analysis endpoint: where it lives and which request forms it accepts.

    Measured on Milvus 3.0.3 (``scripts/probe_milvus_analyzer.py``): the endpoint is
    ``/v2/vectordb/common/run_analyzer``, ``text`` is a required array of strings, a field name
    selects that field's configured analyzer, an inline JSON ``analyzerParams`` string overrides it
    (sending both is refused), and ``withDetail``/``withHash`` add offsets/positions and hashes.
    ``analyzer_params`` below lists the inline configs the backend accepts, so the generator can
    draw a valid one without knowing its grammar.
    """

    endpoint: str
    #: Inline analyzer configs, as JSON strings (the wire form of ``analyzerParams``).
    analyzer_params: tuple[str, ...] = ()
    supports_field_name: bool = True
    supports_detail: bool = True
    supports_hash: bool = True


@dataclass(frozen=True)
class FilterTemplateSpec:
    """A backend's named-value filter template: body key, name syntax and templatable leaves.

    Measured on Milvus 3.0.3 (``scripts/probe_milvus_expr_params.py``): the body key is
    ``exprParams``, a placeholder is ``{name}`` with an identifier-shaped name, a value may stand
    where a literal may (the right side of a comparison, an ``in``/``not in`` list, a ``like``
    pattern) and nowhere else -- not as a field name, and not in ``is [not] null``. The
    templatable set is declared with the same ``FILTER_*`` capability names the filter
    vocabulary uses, so the generator picks slots without knowing a backend's expression language.
    """

    body_key: str = "exprParams"
    #: Names must match this; anything else does not lex inside ``{...}`` (measured).
    name_pattern: str = r"^[A-Za-z_][A-Za-z0-9_]*$"
    #: Leaves that may be replaced by a placeholder.
    templatable: frozenset[str] = frozenset({FILTER_COMPARISON, FILTER_IN, FILTER_LIKE})


@dataclass(frozen=True)
class FacetSpec:
    """A backend's direct facet-count endpoint.

    Measured on Qdrant 1.20.2 (``POST /collections/{c}/facet``): the response is
    ``result.hits[{value,count}]`` sorted by count descending, ``limit`` must be positive, and a
    field without a payload index is a 400 rather than an empty result. The declaration keeps those
    facts out of the adapter's request builder so the generator can choose only usable keys.
    """

    #: Path segment appended to ``/collections/{collection}``.
    endpoint: str = "facet"
    key_field: str = "key"
    exact_field: str = "exact"
    default_limit: int = 10
    #: Client-side draw budget when the server publishes no limit cap.
    limit_probe_max: int = 100
    supports_exact: bool = False
    #: Scalar types accepted as a facet key. ``None`` means every declared type.
    field_types: frozenset[str] | None = None

    def allows_field(self, field_type: str) -> bool:
        return self.field_types is None or field_type in self.field_types


@dataclass(frozen=True)
class Vocabulary:
    """What a backend's query surface looks like to the generator, oracle and scheduler.

    Every field is optional and conservative: an unknown bound is ``None`` rather than a guessed
    number, and a backend that has not declared its metric families leaves the direction unknown,
    which makes the checks that depend on direction stay silent instead of inventing a rule.
    """

    name: str
    supported_kinds: tuple[QueryKind, ...] = (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR)
    supports_filter: bool = True
    supports_batch: bool = False
    #: Whether the generator may render raw JSON/array predicates (``RawFilter``). A backend can
    #: store and facet those columns without having a query-predicate serializer for them.
    supports_json_array_filter: bool = True
    #: Whether the backend has a text-predicate filter (Milvus TEXT_MATCH/PHRASE_MATCH). Qdrant
    #: implements BM25 as a text query, not as a scalar filter predicate.
    supports_text_match: bool = True
    filter_features: frozenset[str] = ALL_FILTER_FEATURES
    #: Whether an empty ``in`` list is a legal match-nothing predicate. Milvus accepts it
    #: (measured: code 0, zero rows); a backend that has no measured form leaves this false so the
    #: selectivity probe skips its ``zero`` band instead of producing an unserializable filter.
    supports_empty_in: bool = True
    #: Largest accepted top-k, or ``None`` when the backend has no known bound.
    topk_max: int | None = None
    #: Top-k the random phase should *probe*, when the server publishes no hard ceiling. This is a
    #: client budget, not a validity bound: it drives the boundary/ceiling buckets without making
    #: ``topk_max + 1`` a promised rejection (Qdrant has no documented top-k cap).
    topk_probe_max: int | None = None
    #: Bound on ``offset + limit`` where the backend has one (Milvus: 16384).
    offset_limit: int | None = None
    #: Offset the random phase should probe when the backend publishes no hard bound. A client
    #: budget again: it never enables the offset-window oracle by itself.
    offset_probe_max: int | None = None
    #: Whether ``offset=k, limit=m`` is promised to equal the same window of the unpaginated
    #: order. False for approximate ANN backends (Qdrant's HNSW explicitly does not promise it).
    offset_window_stable: bool = True
    #: Whether the backend can generate the structure-aware negative probes in ``negatives.py``.
    #: Those cases carry Milvus's measured refusal codes and field names, so a backend whose
    #: validator accepts them would report false ``unexpected_acceptance`` findings.
    supports_negative_probes: bool = True
    #: Backend-specific negative cases. ``None`` keeps the Milvus table in ``negatives.py``; a
    #: backend with its own measured refusal forms (Qdrant's HTTP statuses) supplies its own tuple.
    negative_cases: tuple[Any, ...] | None = None
    #: Limits the deterministic ``invalid`` phase draws to exercise the validator.
    invalid_limits: tuple[int, ...] = (0, -1)
    #: Backend-specific search parameter names and candidate values.
    search_param_pool: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    #: Inclusive lower bounds a numeric search parameter needs on its own (Milvus: ``ef`` and
    #: ``refine_k`` are at least 1). A pool value below one is raised before the request is built.
    search_param_minimums: Mapping[str, float] = field(default_factory=dict)
    #: Parameters that must be at least the request's top-k, ``limit + offset`` (HNSW ``ef`` must
    #: cover the page, not just the limit). Raising them keeps a drawn value valid for the page.
    search_param_min_k: frozenset[str] = frozenset()
    #: Whether a smaller top-k is guaranteed to be a prefix of a larger one. False for a backend
    #: whose default index is approximate (Milvus AUTOINDEX/HNSW): the two searches may explore
    #: differently, so the relation is not a contract and the prefix check stays silent.
    topk_prefix_stable: bool = True
    #: The score-bounding parameter pair, when the backend has a range search.
    range_search: RangeSearchSpec | None = None
    #: The scalar-only query endpoint, when the backend has one (and the random phase may draw it).
    scalar_query: ScalarQuerySpec | None = None
    #: Grouping search, when the backend can group results by a scalar field.
    group_by: GroupBySpec | None = None
    #: Query-side grouping/aggregation, when the scalar-query endpoint has one.
    query_aggregation: QueryAggregationSpec | None = None
    #: Named-value filter templates, when the backend accepts placeholders plus a parameter map.
    filter_template: FilterTemplateSpec | None = None
    #: Hybrid search, when the backend can merge several ANN sub-requests with a reranker.
    hybrid_search: HybridSearchSpec | None = None
    #: Faceted search, when the search endpoint can answer buckets instead of a page.
    search_aggregation: SearchAggregationSpec | None = None
    #: Direct facet counts over one indexed scalar field, when the backend has a separate endpoint.
    facet: FacetSpec | None = None
    #: Text analysis, when the backend exposes an analyzer endpoint.
    analyzer: AnalyzerSpec | None = None
    #: BM25 full-text search, when the search endpoint can take raw text against a sparse field.
    full_text_search: FullTextSearchSpec | None = None
    #: Management operations, when the backend exposes a collection lifecycle over the same API.
    lifecycle: LifecycleSpec | None = None
    #: Metrics that sort by similarity rather than distance; ``None`` means "not declared".
    similarity_metrics: frozenset[str] | None = None
    #: Row keys a response uses for the score and the primary key.
    score_field: str = "distance"
    id_field: str = "id"

    def similarity(self, metric: str) -> bool | None:
        """Whether ``metric`` sorts by similarity, or ``None`` when this backend has not said."""
        if self.similarity_metrics is None:
            return None
        return metric.upper() in {name.upper() for name in self.similarity_metrics}

    def limit_ceiling(self) -> int | None:
        """The largest top-k the random phase should probe, or ``None`` when unbounded.

        A backend with a hard server bound uses it. One without a documented bound can still
        declare a client budget (``topk_probe_max``) so the boundary phase has a ceiling bucket;
        that budget is deliberately *not* used by :meth:`over_bound_limit`.
        """
        return self.topk_probe_max if self.topk_probe_max is not None else self.topk_max

    def offset_budget(self) -> int | None:
        """The largest ``offset + limit`` the random phase may draw, or ``None``.

        This is the generation budget. ``offset_limit`` remains the server-validity bound the
        oracle uses to decide whether a widened companion is expressible, so a budget does not
        turn the approximate-backend window check on.
        """
        return self.offset_probe_max if self.offset_probe_max is not None else self.offset_limit

    def over_bound_limit(self) -> int | None:
        """One past the accepted top-k, for the phase that deliberately trips the validator."""
        return None if self.topk_max is None else self.topk_max + 1


#: The vocabulary used when no backend has been chosen: no bounds, no metric families, no
#: backend-specific parameters. Generic code can run against it, and every check that needs a
#: backend fact reports nothing rather than assuming one.
NEUTRAL_VOCABULARY = Vocabulary(name="neutral", similarity_metrics=None, topk_max=None)


def bound_search_params(
    vocabulary: Vocabulary, params: Mapping[str, Any], top_k: int
) -> dict[str, Any]:
    """Raise search parameters to the values the backend accepts for this request.

    A pool can hold values that are legal on their own but not for every page: Milvus's HNSW
    ``ef`` must be at least ``limit + offset``, and both ``ef`` and ``refine_k`` have inclusive
    lower bounds. The generator and the serializer both call this, so a drawn, mutated or
    configured parameter cannot turn a query into one the server rejects, and the archived
    query and the wire request agree on the value. Values that are absent or not numeric are
    left alone; a backend that declares no bounds gets its mapping back unchanged.
    """
    bounded = dict(params)
    names = set(vocabulary.search_param_minimums) | set(vocabulary.search_param_min_k)
    for name in names:
        value = bounded.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        floor = vocabulary.search_param_minimums.get(name)
        minimum = value if floor is None else type(value)(floor)
        if name in vocabulary.search_param_min_k:
            minimum = max(minimum, type(value)(top_k))
        bounded[name] = max(value, minimum)
    return bounded


class Adapter(ABC):
    """One backend's wire format for the canonical query model."""

    #: The query surface this backend exposes; see :class:`Vocabulary`.
    vocabulary: Vocabulary = NEUTRAL_VOCABULARY

    @abstractmethod
    def serialize(self, query: QuerySpec) -> Request:
        """Convert canonical intent to one backend HTTP request."""

    def configure(self, config: Any) -> None:
        """Apply backend-specific run settings before serialization, when a config was given.

        The adapter stays a pure function of the query plus its vocabulary; this hook is for facts
        that belong to a *collection* rather than to the backend, such as Qdrant's named-vs-unnamed
        vector schema. The default is a no-op, so an adapter that needs no run configuration does
        not have to implement anything.
        """
        return None

    def rows(self, result: ExecutionResult) -> list[dict[str, Any]]:
        """Result rows of a response, in request order, or ``[]`` when the shape is unknown.

        Used by the oracle checks, which compare one response against another and therefore need
        the rows rather than just the status. An adapter that cannot describe its response shape
        returns nothing, and the checks that need rows simply do not run for it.
        """
        return []

    def grouped_rows(self, result: ExecutionResult, group_field: str) -> list[dict[str, Any]]:
        """Rows of a grouped response with the group key projected into each row.

        A backend whose grouping response is nested (Qdrant: ``result.groups[].hits``) flattens it
        here and writes the group id into ``group_field``; a backend whose response is already a
        flat list of rows keeps the default. The oracle then sees the same "consecutive runs of
        equal group values" shape for every backend.
        """
        return self.rows(result)

    def payload(self, result: ExecutionResult) -> dict[str, Any]:
        """The raw response body, for a family whose answer is not a list of rows.

        Bucket aggregations and analyzer output have no row shape, so the row-oriented checks have
        nothing to read. An adapter that can describe such a response returns it here, and the
        family's own checks take over; returning ``{}`` (the default) keeps every other family on
        the row path only.
        """
        return {}

    def facet_payload(self, result: ExecutionResult) -> dict[str, Any]:
        """The direct-facet response body, when this adapter emitted a facet request.

        Kept separate from :meth:`payload`: a facet answer has no rows, and mixing it into the
        generic payload channel would make empty search responses look non-empty. The default is
        ``{}``; an adapter that implements ``Vocabulary.facet`` returns the parsed body here.
        """
        return {}

    def lifecycle_payload(self, result: ExecutionResult) -> dict[str, Any]:
        """The management-response body, when this adapter emitted a lifecycle request."""
        return self.payload(result)

    def facet_count_request(self, query: QuerySpec) -> Request | None:
        """An independent count request for a filtered facet, or ``None`` when unsupported.

        A facet over a filter that reads other fields cannot be recomputed from the facet field's
        profile alone. A backend that can count the filtered population exposes that request here;
        the engine compares the sum of the returned buckets with it when every bucket is visible.
        """
        return None

    def facet_count(self, result: ExecutionResult) -> int | None:
        """The count carried by :meth:`facet_count_request`'s response, or ``None``."""
        return None

    def facet_bucket_count_request(
        self, query: QuerySpec, value: Any
    ) -> Request | None:
        """An independent count for one filtered facet bucket, or ``None``.

        The engine compares each returned bucket's count with a filter that adds
        ``field == value`` to the original predicate. A backend that cannot express that
        conjunction keeps the bucket check silent.
        """
        return None

    def blocks(self, result: ExecutionResult) -> list[list[dict[str, Any]]] | None:
        """The response split into one block per query vector, when the wire format says so.

        A backend whose batch endpoint returns a nested list (Qdrant) can describe the blocks
        exactly; a backend whose batch answer is one flat list leaves this ``None`` and the
        oracle keeps deriving the split from the request's ``nq``. Returning ``None`` is always
        safe: it only means "use the flat-list convention".
        """
        return None


# -- registry ----------------------------------------------------------------------------------

_REGISTRY: dict[str, type[Adapter]] = {}


def register_adapter(name: str) -> Any:
    """Class decorator: make ``Adapter`` subclass available under ``name``.

    Registering the same name twice is an error: a silent overwrite would make a run's behaviour
    depend on import order.
    """

    def decorate(adapter: type[Adapter]) -> type[Adapter]:
        if not name or not isinstance(name, str):
            raise ValueError(f"adapter name must be a non-empty string, got {name!r}")
        existing = _REGISTRY.get(name)
        if existing is not None and existing is not adapter:
            raise ValueError(f"adapter {name!r} is already registered to {existing.__name__}")
        if not issubclass(adapter, Adapter):
            raise TypeError(f"{adapter.__name__} must subclass Adapter")
        _REGISTRY[name] = adapter
        return adapter

    return decorate


def available_adapters() -> dict[str, type[Adapter]]:
    """The registered backends, by name."""
    return dict(_REGISTRY)


def resolve_adapter(spec: str) -> type[Adapter]:
    """Resolve a backend name, or an import path for a backend that is not shipped here.

    ``"milvus"`` returns the registered adapter; ``"my_package.backend:MyAdapter"`` imports it.
    The import form is what makes the framework extensible without editing it: a backend can live
    in its own package and still be driven by this CLI.
    """
    if spec in _REGISTRY:
        return _REGISTRY[spec]
    if ":" not in spec:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise AdapterError(f"unknown backend {spec!r}; registered: {known}. Use 'module:Class' for an external adapter")
    module_name, _, attribute = spec.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise AdapterError(f"cannot import backend module {module_name!r}: {error}") from error
    try:
        adapter = getattr(module, attribute)
    except AttributeError as error:
        raise AdapterError(f"{module_name!r} has no attribute {attribute!r}") from error
    if not (isinstance(adapter, type) and issubclass(adapter, Adapter)):
        raise AdapterError(f"{spec!r} is not an Adapter subclass")
    return adapter
