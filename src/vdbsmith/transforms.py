"""Pure query transformations derived from the old companion requests.

The oracle used to build a *companion* query for almost every family -- the same request with one
axis changed -- and compare the two answers.  The transformations themselves are independent of any
check: they take a query that the target can already answer and return another query the same
backend can express.  This module keeps exactly those deltas so the fuzzer can reuse them as
mutation rules after the oracle checks are gone.

Two rules of thumb separate a mutation from an oracle companion:

* **Keep the wire-validity guards, drop the comparison guards.**  For example, a grouped companion
  was skipped when the backend's group order was not stable across requests; that guard exists so
  the *comparison* is sound, not because the ungrouped request is invalid.  A mutation keeps the
  request shape but not the comparison-only restriction.
* **Return ``None`` rather than an unexpressible query.**  Every function is a guard: the mutation
  registry may call it on any query from the sent-query queue, and a ``None`` simply means "this
  rule does not apply".

The functions deliberately do not touch ``query_id`` or ``parent_id``; the engine normalises a
mutated query through :meth:`vdbsmith.generator.QueryGenerator.finalize` after the rule returns.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .adapters.base import NEUTRAL_VOCABULARY, Vocabulary
from .expressions import constant_truth
from .models import FilterExpression, QueryKind, QuerySpec, RawFilter, TextPredicate

#: ``name(argument)`` -- the shape every aggregation expression has on the scalar-query family.
_AGGREGATION = re.compile(
    r"^\s*(?P<function>[A-Za-z_][A-Za-z0-9_]*)\s*\(\s*(?P<argument>[^()]*?)\s*\)\s*$"
)


def parse_aggregation(expression: str) -> tuple[str, str] | None:
    """``"sum(price)"`` -> ``("sum", "price")``; ``None`` when it is not an aggregation."""
    match = _AGGREGATION.match(expression)
    if match is None:
        return None
    return match.group("function").lower(), match.group("argument")


def exact_search(query: QuerySpec) -> bool:
    """Whether this request asked for an exact search.

    Qdrant's HNSW is approximate, but ``params.exact=true`` makes a page deterministic for a fixed
    data set.  The flag lives in ``search_params`` because it is a request property, not a
    backend-wide one.
    """
    return query.search_params.get("exact") is True


def window_bound(vocabulary: Vocabulary, query: QuerySpec) -> int | None:
    """The bound on ``offset + limit`` for the family this query belongs to."""
    if query.kind is QueryKind.QUERY and vocabulary.scalar_query is not None:
        return vocabulary.scalar_query.window_limit
    return vocabulary.offset_limit


def all_rows_expressible(vocabulary: Vocabulary) -> bool:
    """Whether a ``limit = 0`` request can return the whole matching set on this backend.

    A backend without the Milvus ``limit = 0`` convention needs a cap in its scalar-query spec;
    without one there is no request that returns every match, so the transformation that turns a
    search into a scalar query has to decline.
    """
    scalar = vocabulary.scalar_query
    if scalar is None or scalar.limit_zero_means_all:
        return True
    return scalar.all_rows_cap is not None


def _window(query: QuerySpec, vocabulary: Vocabulary) -> int | None:
    """The widened ``offset + limit`` window, or ``None`` when it cannot be expressed."""
    if query.offset is None or query.limit <= 0:
        return None
    window = query.offset + query.limit
    bound = window_bound(vocabulary, query)
    if bound is None and exact_search(query):
        # An exact search has no ordering ambiguity, so the probe budget is a safe window bound
        # even when the backend publishes no server-side offset limit (Qdrant).
        bound = vocabulary.offset_budget()
    if bound is None or window > bound:
        return None
    return window


def literalize_template(query: QuerySpec) -> QuerySpec | None:
    """Send the same filter as inline literals instead of ``exprParams`` values."""
    if query.filter_template is None:
        return None
    return replace(query, filter_template=None)


def limit_decrement(query: QuerySpec) -> QuerySpec | None:
    """The same unpaged request asking for one row less.

    This is the old ``prefix`` companion.  It only applies to a plain row-returning query: a
    grouped query's limit counts groups, an aggregate query's limit counts rows/groups with its own
    rules, and a faceted/analyzer/lifecycle request has no row page to shrink.
    """
    if query.limit < 2 or query.offset is not None:
        return None
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR, QueryKind.QUERY):
        return None
    if query.group_by is not None or query.group_by_fields or query.aggregations or query.order_by:
        return None
    return replace(query, limit=query.limit - 1)


def unpaginate(query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY) -> QuerySpec | None:
    """The same request with the page widened to include the current window from row zero.

    This is the old ``offset_window`` companion.  The request remains a legal page; only the
    starting offset is removed and the limit widened to cover the old window.
    """
    window = _window(query, vocabulary)
    if window is None:
        return None
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR, QueryKind.QUERY):
        return None
    if query.group_by is not None or query.group_by_fields or query.aggregations or query.order_by:
        return None
    return replace(query, offset=None, limit=window)


def group_unpaginate(
    query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY
) -> QuerySpec | None:
    """A paginated grouped search with the offset removed and the group window widened."""
    if query.group_by is None:
        return None
    window = _window(query, vocabulary)
    if window is None:
        return None
    return replace(query, offset=None, limit=window)


def ungroup(query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY) -> QuerySpec | None:
    """The same search without grouping, with enough rows for the group members to appear.

    This is the old ungrouped companion.  ``limit`` counts groups on the grouped request and rows
    on the ungrouped one, so it is widened by ``group_size``; the backend's top-k bound still has
    to accept the result.
    """
    if query.group_by is None or query.offset is not None:
        return None
    rows = query.limit * (query.group_size if query.group_size is not None else 1)
    bound = vocabulary.topk_max
    if bound is not None and rows > bound:
        return None
    return replace(
        query,
        group_by=None,
        group_size=None,
        strict_group_size=None,
        order_by=(),
        limit=rows,
    )


def query_group_unpaginate(
    query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY
) -> QuerySpec | None:
    """A paged grouped scalar query with the offset removed and the group window widened.

    The old companion additionally required ``order_by`` because the comparison assumed a stable
    group order.  The request itself is legal without one, so the mutation does not inherit that
    comparison-only restriction.
    """
    if query.kind is not QueryKind.QUERY or not query.group_by_fields:
        return None
    window = _window(query, vocabulary)
    if window is None:
        return None
    return replace(query, offset=None, limit=window)


def _filter_expressible(query: QuerySpec) -> bool:
    """Whether a filter is a real predicate this backend can evaluate."""
    if query.filter is None or isinstance(query.filter, RawFilter):
        return False
    if query.negative is not None:
        return False
    return constant_truth(query.filter) is None


def search_to_query(
    query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY
) -> QuerySpec | None:
    """The scalar-query twin of a filtered vector search.

    The search may return fewer rows than the predicate selects; the scalar query asks for every
    matching primary key with ``limit = 0``.  Keeping only the filter makes this a legal request
    on the query endpoint rather than a search with search-only fields.
    """
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return None
    if not _filter_expressible(query):
        return None
    if not all_rows_expressible(vocabulary):
        return None
    return replace(
        query,
        kind=QueryKind.QUERY,
        vector_field="",
        vector=[],
        extra_vectors=(),
        limit=0,
        offset=None,
        group_by=None,
        group_size=None,
        strict_group_size=None,
        order_by=(),
        group_by_fields=(),
        aggregations=(),
        filter_template=None,
        sub_requests=(),
        rerank=None,
        search_aggregation=None,
        facet=None,
        text=None,
        text_field=None,
        search_params={},
        output_fields=(vocabulary.id_field,),
    )


def hybrid_sub_to_search(
    query: QuerySpec,
    index: int,
    metrics: dict[str, str] | None = None,
) -> QuerySpec | None:
    """Replay one dense sub-request of a hybrid query as a plain vector search.

    A text sub-request is not a plain search (it is a BM25 query against a sparse field), so it is
    skipped here; the hybrid family still has its own rule for dense subs.  ``index`` selects the
    sub-request, which lets the mutation rule choose one without consuming the registry's RNG
    inside this pure function.
    """
    if query.kind is not QueryKind.HYBRID:
        return None
    if index < 0 or index >= len(query.sub_requests):
        return None
    sub = query.sub_requests[index]
    if not isinstance(sub.data, list):
        return None
    metrics = metrics or {}
    filter_value = sub.filter
    kind = QueryKind.FILTERED_VECTOR if filter_value is not None else QueryKind.VECTOR
    return replace(
        query,
        kind=kind,
        vector_field=sub.anns_field,
        vector=list(sub.data),
        limit=sub.limit,
        metric=metrics.get(sub.anns_field, query.metric),
        filter=filter_value,
        text=None,
        text_field=None,
        text_predicate=None,
        search_params=dict(sub.search_params),
        offset=None,
        extra_vectors=(),
        group_by=None,
        group_size=None,
        strict_group_size=None,
        order_by=(),
        group_by_fields=(),
        aggregations=(),
        filter_template=None,
        sub_requests=(),
        rerank=None,
        search_aggregation=None,
        facet=None,
    )


def search_agg_to_query_agg(
    query: QuerySpec,
    vocabulary: Vocabulary = NEUTRAL_VOCABULARY,
    field_types: dict[str, str] | None = None,
) -> QuerySpec | None:
    """The scalar-query grouping that recomputes a faceted search's buckets.

    The old companion required a ``topHits`` window because it compared every bucket entity for
    entity; the mutation only needs the same grouping, which is legal without ``topHits``.  A
    nested bucket level is not representable by the query endpoint's flat grouping, so it is
    skipped.
    """
    plan = query.search_aggregation
    if query.kind is not QueryKind.SEARCH_AGG or plan is None:
        return None
    if vocabulary.scalar_query is None or vocabulary.query_aggregation is None:
        return None
    if len(plan.fields) != 1 or plan.sub is not None:
        return None
    spec = vocabulary.query_aggregation
    expressions: list[str] = [f"{spec.count_function}(*)"]
    types = field_types or {}
    for metric in plan.metrics:
        # The query endpoint refuses ``sum``/``avg`` over a non-numeric field; only the metrics
        # whose field is declared numeric are replayed.
        if types.get(metric.field) not in ("int", "float"):
            continue
        expression = f"{metric.op}({metric.field})"
        if expression not in expressions:
            expressions.append(expression)
    return replace(
        query,
        kind=QueryKind.QUERY,
        vector_field="",
        vector=[],
        extra_vectors=(),
        limit=0,
        offset=None,
        metric="",
        filter_template=None,
        sub_requests=(),
        rerank=None,
        search_aggregation=None,
        facet=None,
        text=None,
        text_field=None,
        text_predicate=None,
        group_by=None,
        group_size=None,
        strict_group_size=None,
        order_by=(),
        group_by_fields=plan.fields,
        aggregations=tuple(expressions),
        search_params={},
    )


def toggle_analyzer_flag(query: QuerySpec, field: str) -> QuerySpec | None:
    """Toggle one analyzer output flag without changing the analysed text."""
    if query.kind is not QueryKind.ANALYZER:
        return None
    if field == "detail":
        return replace(query, with_detail=not query.with_detail)
    if field == "hash":
        return replace(query, with_hash=not query.with_hash)
    return None


def fts_unpaginate(query: QuerySpec) -> QuerySpec | None:
    """The same BM25 request without its page offset."""
    if query.kind is not QueryKind.FTS or query.offset is None:
        return None
    return replace(query, offset=None)


def fts_to_text_match(
    query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY
) -> QuerySpec | None:
    """A BM25 request rewritten as a TEXT_MATCH scalar query over the same text.

    This is the old cross-endpoint bridge.  The query endpoint's flat predicate can express the
    same text match, and ``limit = 0`` asks for every matching id.
    """
    if query.kind is not QueryKind.FTS or query.offset is not None:
        return None
    if not vocabulary.supports_text_match:
        return None
    if query.text_predicate is not None or not query.text or not query.text_field:
        return None
    if not isinstance(query.text, str):
        return None
    return replace(
        query,
        kind=QueryKind.QUERY,
        vector_field="",
        vector=[],
        extra_vectors=(),
        limit=0,
        offset=None,
        group_by=None,
        group_size=None,
        strict_group_size=None,
        order_by=(),
        group_by_fields=(),
        aggregations=(),
        filter_template=None,
        sub_requests=(),
        rerank=None,
        search_aggregation=None,
        facet=None,
        output_fields=(vocabulary.id_field,),
        search_params={},
        text=None,
        text_field=None,
        text_predicate=TextPredicate(query.text_field, query.text),
    )


def replace_filter(query: QuerySpec, expression: FilterExpression) -> QuerySpec:
    """Replace a query's filter with a variant, dropping a template drawn for the old tree.

    ``filter_template`` stores slot positions into the old leaf order; leaving it attached to a
    different tree would render placeholder names against the wrong leaves, so it is dropped.
    """
    return replace(query, filter=expression, filter_template=None)
