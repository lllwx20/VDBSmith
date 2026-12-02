"""Self-consistency checks: what a correct answer must look like, without a reference database.

Every check compares the backend against *itself* -- one response against the query that produced
it, or two responses that differ in exactly one axis -- so no expected-result fixtures are needed
and the checks work on any collection. That is what turns a rejected-or-accepted outcome into a
verdict: a run that only counts ``vdb_code`` cannot notice a response that is wrong but confident.

Rules the checks follow, because a checker that cries wolf is worse than no checker:

* **Skip rather than guess.** An adapter that does not expose rows, a filter whose fields the
  projection left out, a metric whose bounds have not been measured -- each makes the relevant
  check report nothing. Silence is the honest answer when the checker cannot reason.
* **One violation, one reason.** A violated invariant names itself (``ordering``, ``prefix``, ...)
  so a run can be summarised by kind instead of by message.
* **Only measured facts.** The bounds and relations here were verified against Milvus 3.0.1 (see
  ``scripts/probe_milvus_invariants.py``); anything unverified is left out instead of being
  asserted.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any

from .adapters.base import NEUTRAL_VOCABULARY, ScalarQuerySpec, Vocabulary
from .expressions import constant_truth, evaluate, referenced_fields
from .models import FilterExpression, OpKind, QueryKind, QuerySpec, RawFilter, TextPredicate
from .state import ColumnProfile, TextProfile

#: Every invariant name a violation can carry.
CHECK_ORDERING = "ordering"
#: Management-plane post-conditions: the answer must honour what the request promised.
CHECK_LIFECYCLE_INSERT_COUNT = "lifecycle_insert_count"
CHECK_LIFECYCLE_HAS = "lifecycle_has_shape"
CHECK_LIFECYCLE_COMPACTION_ID = "lifecycle_compaction_id"
CHECK_LIFECYCLE_DESCRIBE = "lifecycle_describe_target"
CHECK_LIFECYCLE_LOAD_STATE = "lifecycle_load_state_shape"
CHECK_ROW_COUNT = "row_count"
CHECK_FILTER = "filter_not_satisfied"
CHECK_RANGE = "range_bounds"
CHECK_BATCH = "batch_grouping"
CHECK_PREFIX = "prefix"
CHECK_OFFSET = "offset_window"
CHECK_SEARCH_QUERY = "search_query_subset"
CHECK_FILTER_RECALL = "filter_recall"
CHECK_GROUP_COUNT = "group_count"
CHECK_GROUP_SIZE = "group_size_bound"
CHECK_GROUP_ORDER = "group_ordering"
CHECK_ORDER_BY_GROUPS = "order_by_groups"
CHECK_GROUP_CONSISTENCY = "group_consistency"
CHECK_GROUP_WINDOW = "group_offset_window"
CHECK_HYBRID_COUNT = "hybrid_row_count"
CHECK_HYBRID_SUBSET = "hybrid_subset"
CHECK_HYBRID_SCORE = "hybrid_score_exact"
CHECK_HYBRID_ORDER = "hybrid_ordering"
CHECK_QUERY_GROUP_UNIQUE = "query_group_unique"
CHECK_QUERY_AGGREGATE = "query_aggregate_value"
CHECK_QUERY_ORDER = "query_ordering"
CHECK_QUERY_WINDOW = "query_offset_window"
CHECK_TEMPLATE = "template_equivalence"
CHECK_FILTER_EQUIVALENCE = "filter_equivalence"
CHECK_AGG_SHAPE = "search_agg_shape"
CHECK_AGG_BUCKET_BOUND = "search_agg_bucket_bound"
CHECK_AGG_KEY_UNIQUE = "search_agg_key_unique"
CHECK_AGG_COUNT_BOUND = "search_agg_count_bound"
CHECK_AGG_METRIC = "search_agg_metric"
CHECK_AGG_HITS = "search_agg_hits"
CHECK_AGG_ORDER = "search_agg_order"
CHECK_AGG_MATCHES_QUERY = "search_agg_matches_query"
CHECK_FACET_SHAPE = "facet_shape"
CHECK_FACET_LIMIT = "facet_limit"
CHECK_FACET_ORDER = "facet_ordering"
CHECK_FACET_COUNT = "facet_count_exact"
CHECK_FACET_REPEAT = "facet_repeatability"
CHECK_FACET_TOTAL = "facet_total_count"
CHECK_FACET_BUCKET = "facet_bucket_count"
CHECK_ANALYZER_SHAPE = "analyzer_shape"
CHECK_ANALYZER_OFFSETS = "analyzer_offsets"
CHECK_ANALYZER_DETAIL = "analyzer_detail_equivalence"
CHECK_ANALYZER_HASH = "analyzer_hash_equivalence"
CHECK_ANALYZER_REPEAT = "analyzer_repeatability"
CHECK_FTS_CONTAINMENT = "fts_containment"
CHECK_FTS_COUNT = "fts_row_count"
CHECK_FTS_SET = "fts_set_equality"
CHECK_FTS_WINDOW = "fts_offset_window"
CHECK_TEXT_MATCH = "text_match_containment"
CHECK_TEXT_MATCH_COUNT = "text_match_set_equality"
CHECK_PHRASE_MATCH = "phrase_match_containment"
CHECK_PHRASE_MATCH_COUNT = "phrase_match_set_equality"
CHECK_FTS_TEXT_MATCH = "fts_text_match_equivalence"
CHECK_NAMES: tuple[str, ...] = (
    CHECK_ORDERING,
    CHECK_ROW_COUNT,
    CHECK_FILTER,
    CHECK_RANGE,
    CHECK_BATCH,
    CHECK_PREFIX,
    CHECK_OFFSET,
    CHECK_SEARCH_QUERY,
    CHECK_FILTER_RECALL,
    CHECK_GROUP_COUNT,
    CHECK_GROUP_SIZE,
    CHECK_GROUP_ORDER,
    CHECK_ORDER_BY_GROUPS,
    CHECK_GROUP_CONSISTENCY,
    CHECK_GROUP_WINDOW,
    CHECK_HYBRID_COUNT,
    CHECK_HYBRID_SUBSET,
    CHECK_HYBRID_SCORE,
    CHECK_HYBRID_ORDER,
    CHECK_QUERY_GROUP_UNIQUE,
    CHECK_QUERY_AGGREGATE,
    CHECK_QUERY_ORDER,
    CHECK_QUERY_WINDOW,
    CHECK_TEMPLATE,
    CHECK_FILTER_EQUIVALENCE,
    CHECK_AGG_SHAPE,
    CHECK_AGG_BUCKET_BOUND,
    CHECK_AGG_KEY_UNIQUE,
    CHECK_AGG_COUNT_BOUND,
    CHECK_AGG_METRIC,
    CHECK_AGG_HITS,
    CHECK_AGG_ORDER,
    CHECK_AGG_MATCHES_QUERY,
    CHECK_ANALYZER_SHAPE,
    CHECK_ANALYZER_OFFSETS,
    CHECK_ANALYZER_DETAIL,
    CHECK_ANALYZER_HASH,
    CHECK_ANALYZER_REPEAT,
    CHECK_FTS_CONTAINMENT,
    CHECK_FTS_COUNT,
    CHECK_FTS_SET,
    CHECK_FTS_WINDOW,
    CHECK_TEXT_MATCH,
    CHECK_TEXT_MATCH_COUNT,
    CHECK_PHRASE_MATCH,
    CHECK_PHRASE_MATCH_COUNT,
    CHECK_FTS_TEXT_MATCH,
)


@dataclass(frozen=True)
class Violation:
    kind: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "detail": self.detail}


@dataclass(frozen=True)
class Observation:
    """One response, with everything a check needs to reason about it.

    ``vocabulary`` is the backend's query surface: it names the row keys a response uses, says
    which metrics sort by similarity, and names the range parameters. Without it the checks that
    depend on those facts stay silent, which is why the default is the neutral vocabulary rather
    than a guess about some backend.
    """

    query: QuerySpec
    rows: list[dict[str, Any]] = field(default_factory=list)
    #: The collection's profiled size, when the run knows it; enables the strongest check.
    collection_rows: int | None = None
    vocabulary: Vocabulary = NEUTRAL_VOCABULARY
    #: Profiled column contents, when the run profiled them; the strict group-size check needs
    #: the per-group cardinalities (``ColumnProfile.counts``).
    columns: dict[str, ColumnProfile] = field(default_factory=dict)
    #: The raw response body for a family whose answer is not a row list (bucket aggregations).
    #: Empty for every row-shaped family, so the row checks keep behaving exactly as they did.
    payload: dict[str, Any] = field(default_factory=dict)
    #: Profiled token indexes per analysed text field, when the run profiled them. The FTS checks
    #: read the one named by ``query.text_field``; without it they stay silent.
    text_profiles: dict[str, TextProfile] = field(default_factory=dict)
    #: One block per query vector, when the adapter can describe the wire format exactly (Qdrant's
    #: batch endpoint returns a nested list). ``None`` means "use the flat-list convention", which
    #: is what every backend that returns one concatenated list does (Milvus).
    blocks: list[list[dict[str, Any]]] | None = None

    def ids(self) -> list[Any]:
        return [row.get(self.vocabulary.id_field) for row in self.rows]

    def scores(self) -> list[float]:
        field = self.vocabulary.score_field
        return [row[field] for row in self.rows if isinstance(row.get(field), int | float)]


def _ordered(scores: list[float], descending: bool) -> bool:
    """Whether the scores run in the direction the metric sorts by, allowing ties."""
    if descending:
        return all(left >= right for left, right in zip(scores, scores[1:]))
    return all(left <= right for left, right in zip(scores, scores[1:]))


def _exact(query: QuerySpec) -> bool:
    """Whether this request asked for an exact search.

    Qdrant's HNSW is approximate, but ``params.exact=true`` makes a page deterministic for a fixed
    data set. The prefix/offset relations therefore become checkable per query even when the
    backend's default vocabulary declares them unstable. The flag lives in ``search_params``
    because it is a request property, not a backend-wide one.
    """
    return query.search_params.get("exact") is True


def _range_search(obs: Observation) -> bool:
    """Whether the query narrows results by score, which makes per-query counts differ."""
    spec = obs.vocabulary.range_search
    if spec is None:
        return False
    return spec.lower in obs.query.search_params or spec.upper in obs.query.search_params


def _scalar_query(obs: Observation) -> ScalarQuerySpec | None:
    """The scalar-query spec when this response came from that family, else ``None``."""
    if obs.query.kind is not QueryKind.QUERY:
        return None
    return obs.vocabulary.scalar_query


def _all_rows_truncated(obs: Observation) -> bool:
    """Whether a ``limit = 0`` query was capped below the collection's size.

    Milvus answers every matching row for ``limit = 0``; Qdrant has no unbounded query form, so
    its adapter sends a configured cap. Once the collection is larger than that cap, the returned
    id set is a prefix rather than the whole set, and a cross-endpoint equality/subset verdict
    would be a truncation artefact. The check then stays silent.
    """
    scalar = obs.vocabulary.scalar_query
    if scalar is None or scalar.limit_zero_means_all:
        return False
    cap = scalar.all_rows_cap
    if cap is None:
        return True
    rows = obs.collection_rows
    return rows is not None and rows > cap


def _all_rows_expressible(vocabulary: Vocabulary) -> bool:
    """Whether a ``limit = 0`` companion can be built for this backend.

    A backend without the Milvus ``limit = 0`` convention needs a cap in its scalar-query spec.
    Without one there is no request that returns the whole matching set, so the companion builder
    returns ``None`` instead of sending a default page and comparing it as if it were complete.
    """
    scalar = vocabulary.scalar_query
    if scalar is None or scalar.limit_zero_means_all:
        return True
    return scalar.all_rows_cap is not None


def window_bound(vocabulary: Vocabulary, query: QuerySpec) -> int | None:
    """The bound on ``offset + limit`` for the family this query belongs to."""
    if query.kind is QueryKind.QUERY and vocabulary.scalar_query is not None:
        return vocabulary.scalar_query.window_limit
    return vocabulary.offset_limit


def _groups(obs: Observation) -> list[list[dict[str, Any]]] | None:
    """Split a response into one block per query vector, or ``None`` when that is impossible.

    A multi-vector response is one contiguous block per query vector, in request order (measured
    against Milvus 3.0.1: the batch response equals the concatenation of the same vectors sent
    one at a time). *Without* a range search every query vector sees the same candidate set, so
    each block has the same size and the flat response divides evenly.

    A range search breaks that: how many rows a query vector matches depends on the vector
    itself -- measured 2/3/4 rows for three vectors over the same range -- so the flat list no
    longer says where one block ends. Returning ``None`` there is deliberate: guessing a split
    would invent violations, which is exactly what an earlier version of this module did.
    """
    nq = obs.query.nq()
    if nq == 1:
        return [obs.rows]
    if obs.blocks is not None:
        # The adapter knows exactly where each query vector's block ends, even when the blocks
        # have different lengths. Returning them is strictly better than guessing a split.
        return obs.blocks if len(obs.blocks) == nq else None
    if _range_search(obs) or len(obs.rows) % nq:
        return None
    size = len(obs.rows) // nq
    return [obs.rows[index * size : (index + 1) * size] for index in range(nq)]


def check_ordering(obs: Observation) -> list[Violation]:
    """Results come back in metric order: similarity descending, distance ascending.

    Checked per query block, because a flat multi-vector response restarts at every block
    boundary -- an artefact of the wire format, not a wrong answer. A backend that has not
    declared its metric families leaves the direction unknown, and this check then says nothing
    rather than guessing one. A grouped response is not globally ordered (``order_by`` reorders
    the groups, and group tops are the only rows whose order is meaningful), and a hybrid
    response's distance is a rerank score, not a metric score -- both are checked by their own
    checks instead.
    """
    if obs.query.group_by is not None or obs.query.kind is QueryKind.HYBRID:
        return []
    descending = obs.vocabulary.similarity(obs.query.metric)
    if descending is None:
        return []
    groups = _groups(obs)
    if groups is None:
        return []
    score_field = obs.vocabulary.score_field
    for index, group in enumerate(groups):
        scores = [row[score_field] for row in group if isinstance(row.get(score_field), int | float)]
        if len(scores) < 2 or _ordered(scores, descending):
            continue
        label = f"group {index}" if len(groups) > 1 else "results"
        return [
            Violation(
                CHECK_ORDERING,
                f"{label} are not sorted {'descending' if descending else 'ascending'} for {obs.query.metric}: {scores[:8]}",
            )
        ]
    return []


def check_row_count(obs: Observation) -> list[Violation]:
    """A page cannot be longer than asked for, and some pages have a predictable length.

    Two families make a length predictable on a profiled collection: an unpaginated, unfiltered,
    un-ranged *search*, which returns ``min(row_count, limit)`` rows, and a scalar query with
    ``limit = 0``, which on Milvus returns every row the window allows instead of failing.
    """
    query = obs.query
    if (
        query.text_predicate is not None
        and query.group_by is None
        and query.kind not in (QueryKind.HYBRID, QueryKind.SEARCH_AGG)
    ):
        # The text predicate narrows the page independently of limit/row_count; the dedicated
        # text-predicate check owns containment/set equality for that shape.
        return []
    per_query = query.limit
    # A grouped page's length bound is ``limit * group_size`` per vector (measured: limit counts
    # groups), and a hybrid page's is the post-rerank limit -- neither is ``limit`` rows, so the
    # shared bound below would accuse a correct answer.
    if query.group_by is not None:
        return check_grouping_response(obs)
    if query.kind is QueryKind.HYBRID:
        return check_hybrid_response(obs)
    if query.kind is QueryKind.SEARCH_AGG:
        # The answer is buckets, not rows: its shape is checked by ``check_search_aggregation``
        # and the row-count rules below ("a page is at most ``limit`` rows") do not describe it.
        return []
    if query.kind is QueryKind.ANALYZER:
        # The answer is token streams, checked by ``check_analyzer_response``.
        return []
    if query.kind is QueryKind.FTS:
        # BM25 counts are predicted from the token index by ``check_fts_response``; the generic
        # row-count rule ("min(row_count, limit)") does not describe a text query.
        return []
    if per_query > 0 and len(obs.rows) > per_query * query.nq():
        return [
            Violation(
                CHECK_ROW_COUNT,
                f"{len(obs.rows)} rows for nq={query.nq()} limit={per_query}",
            )
        ]
    scalar = _scalar_query(obs)
    if scalar is not None and scalar.limit_zero_means_all and per_query == 0:
        # `limit = 0` removes the page limit for a *non-empty* predicate: the response is every
        # matching row, which is a number only the predicate knows. Measured on Milvus 3.0.1, the
        # same request pattern returned 1000, 81, 3 and 0 rows for four predicates, and an empty
        # predicate is rejected outright ("empty expression should be used with limit"), so there is
        # no case here whose length this checker can predict.
        return []
    predictable = (
        query.kind is not QueryKind.QUERY
        and obs.collection_rows is not None
        and obs.collection_rows > 0
        and query.filter is None
        and query.offset is None
        and query.nq() == 1
        # A query that narrows the population legitimately returns fewer rows than the page size:
        # a filter, a growing-segment exclusion, or a range search all do that.
        and not query.search_params.get("ignore_growing")
        and not _range_search(obs)
    )
    if predictable:
        expected = min(int(obs.collection_rows), per_query)
        if len(obs.rows) != expected:
            return [
                Violation(
                    CHECK_ROW_COUNT,
                    f"expected {expected} rows for limit={per_query} over {obs.collection_rows} rows, got {len(obs.rows)}",
                )
            ]
    return []


def check_filter(obs: Observation) -> list[Violation]:
    """Every returned row satisfies the filter that was asked for."""
    query = obs.query
    if query.filter is None or not obs.rows:
        return []
    if isinstance(query.filter, RawFilter):
        # JSON/Array expressions are backend-specific; query/search subset checks them instead.
        return []
    fields = referenced_fields(query.filter)
    if not all(field in row for row in obs.rows for field in fields):
        # The projection did not return a field the predicate reads, so the checker cannot
        # evaluate it; saying nothing beats accusing the backend of a mismatch it cannot show.
        return []
    offenders = [row for row in obs.rows if not evaluate(query.filter, row)]
    if not offenders:
        return []
    return [
        Violation(
            CHECK_FILTER,
            f"{len(offenders)} of {len(obs.rows)} rows do not satisfy the filter, first: {offenders[0]}",
        )
    ]


def check_range(obs: Observation) -> list[Violation]:
    """A range search returns only scores inside the range it asked for.

    Only checked for similarity metrics, where the bounds were measured on Milvus 3.0.1 for
    COSINE (``radius <= score <= range_filter``). A backend that has not declared its metric
    families, or one whose range parameters are unknown, makes this check stay silent.
    """
    spec = obs.vocabulary.range_search
    similarity = obs.vocabulary.similarity(obs.query.metric)
    if spec is None or not similarity:
        return []
    params = obs.query.search_params
    if spec.lower not in params:
        return []
    scores = obs.scores()
    if not scores:
        return []
    low = float(params[spec.lower])
    high = float(params[spec.upper]) if spec.upper in params else None
    outside = [
        score
        for score in scores
        if score < low or (high is not None and score > high)
    ]
    if not outside:
        return []
    return [
        Violation(
            CHECK_RANGE,
            f"{len(outside)} scores outside [{low}, {high if high is not None else 'inf'}], first: {outside[0]}",
        )
    ]


def check_batch(obs: Observation) -> list[Violation]:
    """A multi-vector request answers one contiguous, ordered block per query vector."""
    query = obs.query
    nq = query.nq()
    if nq < 2 or not obs.rows:
        return []
    if query.group_by is not None:
        # Grouped batch blocks have their own shape (measured: strict mode yields exactly
        # ``nq * limit * group_size`` rows); the flat runs are checked by check_grouping_response.
        return []
    if _range_search(obs):
        # The blocks have different sizes by design, so their boundaries are not in the response;
        # the length bound is still checked by check_row_count.
        return []
    descending = obs.vocabulary.similarity(query.metric)
    if obs.blocks is not None:
        # The adapter described the blocks exactly (Qdrant batch). They may differ in length, so
        # the flat-list divisibility rule below does not apply; only the per-block bound and order
        # are promised.
        if len(obs.blocks) != nq:
            return [
                Violation(
                    CHECK_BATCH,
                    f"{len(obs.blocks)} response blocks for nq={nq}",
                )
            ]
        score_field = obs.vocabulary.score_field
        for index, group in enumerate(obs.blocks):
            if len(group) > query.limit:
                return [
                    Violation(
                        CHECK_BATCH,
                        f"group {index} size {len(group)} exceeds limit {query.limit}",
                    )
                ]
            if descending is None:
                continue
            scores = [
                row[score_field]
                for row in group
                if isinstance(row.get(score_field), int | float)
            ]
            if len(scores) == len(group) and not _ordered(scores, descending):
                return [
                    Violation(
                        CHECK_BATCH,
                        f"group {index} is not sorted {'descending' if descending else 'ascending'}: {scores[:6]}",
                    )
                ]
        return []
    if len(obs.rows) % nq:
        return [Violation(CHECK_BATCH, f"{len(obs.rows)} rows cannot be split into {nq} query groups")]
    size = len(obs.rows) // nq
    if size > query.limit:
        return [Violation(CHECK_BATCH, f"group size {size} exceeds limit {query.limit}")]
    if descending is None:
        return []
    score_field = obs.vocabulary.score_field
    for index in range(nq):
        group = obs.rows[index * size : (index + 1) * size]
        scores = [row[score_field] for row in group if isinstance(row.get(score_field), int | float)]
        if len(scores) == len(group) and not _ordered(scores, descending):
            return [
                Violation(
                    CHECK_BATCH,
                    f"group {index} is not sorted {'descending' if descending else 'ascending'}: {scores[:6]}",
                )
            ]
    return []


def _group_runs(rows: list[dict[str, Any]], field: str) -> list[list[dict[str, Any]]] | None:
    """Split grouped rows into runs of consecutive equal group values.

    ``None`` means "cannot reason": no rows, or the group field was not projected, in which case
    the group values are invisible and every group check must stay silent (measured: grouping
    happens even without the projection, so silence is the honest answer, not an accusation).
    """
    if not rows or not all(field in row for row in rows):
        return None
    runs: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for row in rows:
        if current and current[-1].get(field) != row.get(field):
            runs.append(current)
            current = []
        current.append(row)
    if current:
        runs.append(current)
    return runs


def _grouped_blocks(obs: Observation) -> list[list[dict[str, Any]]] | None:
    """One block per query vector for a grouped response, or ``None`` when unsplittable.

    Measured on Milvus 3.0.3: a grouped batch response concatenates one block per query vector.
    Strict mode makes every block exactly ``limit * group_size`` rows, so the boundaries are
    derivable; non-strict mode's fill rule measured opaque, so its batch blocks cannot be split
    and the checks stay silent rather than accuse across a boundary.
    """
    query = obs.query
    if query.group_by is None:
        return None
    if query.nq() == 1:
        return [obs.rows]
    if not query.strict_group_size:
        return None
    size = query.limit * (query.group_size if query.group_size is not None else 1)
    if size <= 0 or len(obs.rows) != size * query.nq():
        return None
    return [obs.rows[index * size : (index + 1) * size] for index in range(query.nq())]


def check_grouping_response(obs: Observation) -> list[Violation]:
    """The group shape a grouped response must have, all measured on Milvus 3.0.3.

    Checked per query block: ``limit`` counts groups; a group never exceeds ``group_size`` rows;
    strict mode returns exactly ``min(group_size, group cardinality)`` rows per group when the
    profile knows the cardinality; rows inside a group stay in metric order; and ``order_by``
    orders the *groups* by each group's top entity while the group internals stay score-ordered
    (the last one measured for strict mode, so non-strict order_by says nothing).
    """
    query = obs.query
    if query.group_by is None:
        return []
    violations: list[Violation] = []
    blocks = _grouped_blocks(obs)
    if blocks is None:
        return violations
    group_size = query.group_size if query.group_size is not None else 1
    profile = obs.columns.get(query.group_by)
    counts = profile.counts if profile is not None else None
    score_field = obs.vocabulary.score_field
    descending = obs.vocabulary.similarity(query.metric)
    for block_index, block in enumerate(blocks):
        runs = _group_runs(block, query.group_by)
        if runs is None:
            continue
        prefix = f"block {block_index} " if len(blocks) > 1 else ""
        if len(runs) > query.limit:
            violations.append(
                Violation(
                    CHECK_GROUP_COUNT,
                    f"{prefix}{len(runs)} groups returned for limit={query.limit}",
                )
            )
        for index, run in enumerate(runs):
            label = f"{prefix}group {index}"
            if len(run) > group_size:
                violations.append(
                    Violation(
                        CHECK_GROUP_SIZE,
                        f"{label} has {len(run)} rows for group_size={group_size}",
                    )
                )
                continue
            if (
                query.strict_group_size
                and counts is not None
                and query.filter is None
                and query.text_predicate is None
                and run[0].get(query.group_by) in counts
            ):
                expected = min(group_size, counts[run[0].get(query.group_by)])
                if len(run) != expected:
                    violations.append(
                        Violation(
                            CHECK_GROUP_SIZE,
                            f"{label} has {len(run)} rows; strict mode over {counts[run[0].get(query.group_by)]} members expects {expected}",
                        )
                    )
            if descending is not None:
                scores = [row[score_field] for row in run if isinstance(row.get(score_field), int | float)]
                if len(scores) == len(run) and len(scores) >= 2 and not _ordered(scores, descending):
                    violations.append(
                        Violation(
                            CHECK_GROUP_ORDER,
                            f"{label} is not sorted {'descending' if descending else 'ascending'}: {scores[:6]}",
                        )
                    )
        if query.order_by and query.strict_group_size:
            for item in query.order_by:
                if not all(item.field in row for row in block):
                    continue
                values = [run[0].get(item.field) for run in runs]
                if any(value is None for value in values):
                    # NULL ordering is not defined for this path; skip rather than crash or
                    # accuse a legal NULL placement.
                    continue
                if not _ordered(values, descending=item.direction == "desc"):
                    violations.append(
                        Violation(
                            CHECK_ORDER_BY_GROUPS,
                            f"{prefix}groups are not ordered by {item.field} {item.direction}: {values[:8]}",
                        )
                    )
    return violations


# -- query-side grouping / aggregation ---------------------------------------------------------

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


def _complete_profile(
    obs: Observation, field: str, filter_on_field: bool = False
) -> ColumnProfile | None:
    """The profile of ``field`` when it describes every row the predicate admits.

    Aggregation arithmetic is only exactly recomputable when nothing narrowed the population and
    the sample saw the whole collection. A partial profile would make every bound a guess, so the
    checks that need it stay silent rather than accuse a correct answer.

    ``filter_on_field`` admits a predicate that reads *only* this field: such a predicate is
    constant inside every group of that field, so a grouped count can still be computed from the
    per-value cardinalities by evaluating the predicate on the group key.
    """
    if not obs.collection_rows or obs.collection_rows <= 0:
        return None
    profile = obs.columns.get(field)
    if profile is None or profile.sampled != obs.collection_rows:
        return None
    if not profile.array and sum(profile.counts.values()) + profile.nulls != obs.collection_rows:
        return None
    if obs.query.filter is not None:
        if not filter_on_field:
            return None
        if not referenced_fields(obs.query.filter) <= {field}:
            return None
    return profile


def _query_group_keys(obs: Observation) -> list[tuple[Any, ...]] | None:
    """One key tuple per returned row, or ``None`` when a key was not projected."""
    fields = obs.query.group_by_fields
    if not fields or not obs.rows:
        return None
    if not all(all(field in row for field in fields) for row in obs.rows):
        return None
    return [tuple(row[field] for field in fields) for row in obs.rows]


def _numbers_equal(actual: Any, expected: Any) -> bool:
    """Whether a returned number equals the recomputed one, exactly for integers."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return False
    if not isinstance(actual, int | float) or not isinstance(expected, int | float):
        return False
    if isinstance(actual, int) and isinstance(expected, int):
        return actual == expected
    return math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-6)


def _ungrouped_aggregate(obs: Observation, expression: str, function: str, profile: ColumnProfile) -> list[Violation]:
    """One aggregate over the whole predicate, recomputed exactly from the profile."""
    row = obs.rows[0]
    if expression not in row:
        return []
    total = sum(value * count for value, count in profile.counts.items())
    rows = sum(profile.counts.values())
    expected: Any
    if function == "sum":
        expected = total
    elif function == "avg":
        expected = total / rows if rows else None
    elif function == "min":
        expected = profile.minimum
    else:
        expected = profile.maximum
    if expected is None or _numbers_equal(row[expression], expected):
        return []
    return [
        Violation(
            CHECK_QUERY_AGGREGATE,
            f"{expression} is {row[expression]}, the profile recomputes {expected}",
        )
    ]


def _grouped_aggregate_bounds(obs: Observation, expression: str, function: str, profile: ColumnProfile) -> list[Violation]:
    """Sound bounds for a per-group aggregate that the profile cannot cross-tabulate.

    Per-column profiles know the column's global range and the grouping field's cardinalities, but
    not the sum of another column inside a group. What is still true of every group is asserted:
    ``avg``/``min``/``max`` lie inside the global range, and ``sum`` lies inside
    ``[n * min, n * max]`` where ``n`` is the group's ``count(*)`` from the same row. That is
    enough to catch the overflow class of bug (an average outside its own column's range) without
    pretending to know a number the profile does not contain.
    """
    low, high = profile.minimum, profile.maximum
    if low is None or high is None:
        return []
    count_expression = next(
        (
            candidate
            for candidate in obs.query.aggregations
            if parse_aggregation(candidate) == ("count", "*")
        ),
        None,
    )
    counts = [row.get(count_expression) for row in obs.rows] if count_expression else []
    for index, row in enumerate(obs.rows):
        actual = row.get(expression)
        if isinstance(actual, bool) or not isinstance(actual, int | float):
            continue
        if function == "sum":
            size = counts[index] if index < len(counts) else None
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                continue
            if all(isinstance(value, int) for value in (actual, size, low, high)):
                inside = size * low <= actual <= size * high
            else:
                inside = float(size) * float(low) <= float(actual) <= float(size) * float(high)
        else:
            inside = float(low) <= float(actual) <= float(high)
        if inside:
            continue
        return [
            Violation(
                CHECK_QUERY_AGGREGATE,
                f"row {index}: {expression} {actual} is outside the profile range [{low}, {high}]",
            )
        ]
    return []


def _check_aggregate_values(obs: Observation, keys: list[tuple[Any, ...]] | None) -> list[Violation]:
    query = obs.query
    grouped = bool(query.group_by_fields)
    if not grouped and len(obs.rows) != 1:
        return [
            Violation(
                CHECK_QUERY_AGGREGATE,
                f"an aggregate query without grouping returned {len(obs.rows)} rows, expected exactly 1",
            )
        ]
    violations: list[Violation] = []
    for expression in query.aggregations:
        parsed = parse_aggregation(expression)
        if parsed is None:
            continue
        function, argument = parsed
        if function == "count" and argument == "*":
            if grouped:
                if len(query.group_by_fields) != 1:
                    continue
                group_field = query.group_by_fields[0]
                profile = _complete_profile(obs, group_field, filter_on_field=True)
                if profile is None or keys is None:
                    continue
                for index, row in enumerate(obs.rows):
                    actual = row.get(expression)
                    key = keys[index][0]
                    if query.filter is not None and not evaluate(query.filter, {group_field: key}):
                        # The predicate reads only the group key, so a group it rejects must not
                        # be returned at all.
                        expected = 0
                    else:
                        expected = profile.counts.get(key)
                    if expected is None or _numbers_equal(actual, expected):
                        continue
                    violations.append(
                        Violation(
                            CHECK_QUERY_AGGREGATE,
                            f"group {key}: {expression} is {actual}, the profile holds {expected}",
                        )
                    )
                    break
            else:
                # Without grouping, count(*) counts the rows the predicate admits -- which is only
                # the collection size when there is no predicate. A filtered count is a number
                # only the predicate knows, so the check stays silent there.
                if query.filter is not None or not obs.collection_rows:
                    continue
                actual = obs.rows[0].get(expression)
                if not _numbers_equal(actual, obs.collection_rows):
                    violations.append(
                        Violation(
                            CHECK_QUERY_AGGREGATE,
                            f"{expression} is {actual}, the collection holds {obs.collection_rows} rows",
                        )
                    )
            continue
        if function not in {"sum", "avg", "min", "max"}:
            continue
        profile = _complete_profile(obs, argument)
        if profile is None or profile.minimum is None or profile.maximum is None:
            continue
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in profile.counts):
            continue
        if grouped:
            violations.extend(_grouped_aggregate_bounds(obs, expression, function, profile))
        else:
            violations.extend(_ungrouped_aggregate(obs, expression, function, profile))
    return violations


def _check_query_order(obs: Observation) -> list[Violation]:
    """The rows/groups come back in the order ``orderByFields`` asked for.

    Measured on 3.0.3: the sort happens before the page is cut, so a returned page -- which is
    what this sees -- must be internally ordered. Ties are allowed, and a field the projection
    left out makes the check silent.
    """
    if not obs.query.order_by or not obs.rows:
        return []
    for item in obs.query.order_by:
        if not all(item.field in row for row in obs.rows):
            continue
        values = [row[item.field] for row in obs.rows]
        if any(isinstance(value, bool) for value in values):
            continue
        descending = item.direction == "desc"
        try:
            ordered = all(
                (left >= right) if descending else (left <= right)
                for left, right in zip(values, values[1:])
            )
        except TypeError:
            continue
        if not ordered:
            return [
                Violation(
                    CHECK_QUERY_ORDER,
                    f"rows are not ordered by {item.field} {item.direction}: {values[:8]}",
                )
            ]
    return []


def check_query_aggregation(obs: Observation) -> list[Violation]:
    """The grouping/aggregation answer of the scalar-query endpoint (measured on 3.0.3).

    Four relations are asserted: one row per group key (no duplicates), an aggregate-only query
    returning exactly one row, ``count(*)`` equal to the group's cardinality (or the collection
    size without grouping), and ``orderByFields`` actually ordering the page. ``sum``/``avg``/
    ``min``/``max`` are recomputed exactly for the ungrouped case; over a grouped result only
    sound bounds are checked (see :func:`_grouped_aggregate_bounds`).
    """
    query = obs.query
    if query.kind is not QueryKind.QUERY:
        return []
    if query.text_predicate is not None:
        # The text predicate narrows the rows; the profile's group counts are collection-wide and
        # cannot be compared without per-document text membership.
        return []
    if not (query.aggregations or query.group_by_fields or query.order_by):
        return []
    violations: list[Violation] = []
    keys = _query_group_keys(obs) if query.group_by_fields else None
    duplicates = 0
    if keys is not None:
        duplicates = len(keys) - len(set(keys))
        if duplicates:
            violations.append(
                Violation(
                    CHECK_QUERY_GROUP_UNIQUE,
                    f"{duplicates} duplicate group keys in {len(keys)} rows",
                )
            )
    if query.aggregations and not duplicates:
        violations.extend(_check_aggregate_values(obs, keys))
    violations.extend(_check_query_order(obs))
    return violations


def check_hybrid_response(obs: Observation) -> list[Violation]:
    """The shape a hybrid response must have, measured on Milvus 3.0.3.

    The page is the post-rerank top-k (at most the top-level limit, or the deduplicated union
    when the limit was left out), and the response distances are the rerank scores, which the
    server emits sorted descending (measured on every probed response, rrf and weighted alike).
    """
    query = obs.query
    if query.kind is not QueryKind.HYBRID:
        return []
    violations: list[Violation] = []
    union = sum(sub.limit for sub in query.sub_requests)
    cap = query.limit if query.limit > 0 else union
    if len(obs.rows) > cap:
        violations.append(
            Violation(CHECK_HYBRID_COUNT, f"{len(obs.rows)} rows for a hybrid cap of {cap}")
        )
    scores = obs.scores()
    if len(scores) >= 2 and not _ordered(scores, descending=True):
        violations.append(
            Violation(CHECK_HYBRID_ORDER, f"hybrid distances are not descending: {scores[:8]}")
        )
    return violations


# -- text analysis -----------------------------------------------------------------------------


def _analyzer_results(obs: Observation) -> list[dict[str, Any]] | None:
    """One token list per input text, or ``None`` when this is not an analyzer response."""
    if obs.query.kind is not QueryKind.ANALYZER or not obs.payload:
        return None
    data = obs.payload.get("data")
    if not isinstance(data, dict):
        return None
    results = data.get("results")
    if not isinstance(results, list):
        return None
    return [result for result in results if isinstance(result, dict)]


def check_analyzer_response(obs: Observation) -> list[Violation]:
    """Shape and offset invariants of one ``run_analyzer`` response.

    Measured on Milvus 3.0.3 (``scripts/probe_milvus_analyzer.py``): ``results[i]`` corresponds to
    ``text[i]``; each result carries a ``tokens`` list; ``withDetail`` adds
    ``startOffset/endOffset/position/positionLength`` and ``withHash`` adds ``hash``. Offsets are
    **UTF-8 byte offsets**, not character indices (a two-character Chinese token has span 6), so the
    bound is the text's encoded length. Overlapping tokens are legal (the ``chinese`` analyzer emits
    both a word and its sub-words), so positions are not required to be monotone.
    """
    if obs.query.kind is not QueryKind.ANALYZER:
        return []
    results = _analyzer_results(obs)
    if results is None:
        return [Violation(CHECK_ANALYZER_SHAPE, "analyzer payload has no data.results list")]
    texts = tuple(obs.query.analyzer_texts)
    if len(results) != len(texts):
        return [
            Violation(
                CHECK_ANALYZER_SHAPE,
                f"{len(results)} results for {len(texts)} input texts",
            )
        ]
    violations: list[Violation] = []
    for index, (result, text) in enumerate(zip(results, texts)):
        tokens = result.get("tokens")
        if not isinstance(tokens, list):
            violations.append(Violation(CHECK_ANALYZER_SHAPE, f"result[{index}] has no tokens list"))
            continue
        if text == "" and tokens:
            violations.append(
                Violation(CHECK_ANALYZER_SHAPE, f"empty text produced {len(tokens)} tokens")
            )
        limit = len(text.encode("utf-8"))
        for position, token in enumerate(tokens):
            if not isinstance(token, dict) or not isinstance(token.get("token"), str):
                violations.append(
                    Violation(CHECK_ANALYZER_SHAPE, f"result[{index}].tokens[{position}] has no token")
                )
                continue
            if obs.query.with_detail:
                fields = ("startOffset", "endOffset", "position", "positionLength")
                if any(not isinstance(token.get(field), int) for field in fields):
                    violations.append(
                        Violation(
                            CHECK_ANALYZER_SHAPE,
                            f"result[{index}].tokens[{position}] misses a detail field",
                        )
                    )
                    continue
                start = token["startOffset"]
                end = token["endOffset"]
                if start < 0 or end < start or end > limit:
                    violations.append(
                        Violation(
                            CHECK_ANALYZER_OFFSETS,
                            f"result[{index}].tokens[{position}] span {start}..{end} "
                            f"outside 0..{limit}",
                        )
                    )
                if token["position"] < 0 or token["positionLength"] < 0:
                    violations.append(
                        Violation(
                            CHECK_ANALYZER_OFFSETS,
                            f"result[{index}].tokens[{position}] has a negative position",
                        )
                    )
            if obs.query.with_hash:
                if not isinstance(token.get("hash"), int) or token["hash"] < 0:
                    violations.append(
                        Violation(
                            CHECK_ANALYZER_SHAPE,
                            f"result[{index}].tokens[{position}] has no valid hash",
                        )
                    )
    return violations


def _analyzer_token_sequences(obs: Observation) -> tuple[tuple[tuple[str, Any], ...], ...] | None:
    """Each result's tokens as comparable key/value tuples, or ``None`` when malformed."""
    results = _analyzer_results(obs)
    if results is None:
        return None
    sequences: list[tuple[tuple[str, Any], ...]] = []
    for result in results:
        tokens = result.get("tokens")
        if not isinstance(tokens, list):
            return None
        sequence = []
        for token in tokens:
            if not isinstance(token, dict) or not isinstance(token.get("token"), str):
                return None
            if obs.query.with_detail:
                sequence.append((
                    "token", token["token"],
                    "start", token.get("startOffset"),
                    "end", token.get("endOffset"),
                    "position", token.get("position"),
                    "positionLength", token.get("positionLength"),
                ))
            elif obs.query.with_hash:
                sequence.append(("token", token["token"], "hash", token.get("hash")))
            else:
                sequence.append(("token", token["token"]))
        sequences.append(tuple(sequence))
    return tuple(sequences)


def check_analyzer_equivalence(
    primary: Observation,
    companion: Observation,
    check_name: str,
    *,
    exact: bool = False,
) -> list[Violation]:
    """Two analyzer requests that differ in exactly one flag must return the same tokens.

    ``exact`` compares the whole token objects (used for the identical-request repeatability
    check); otherwise only the token strings are compared, which is the right relation for a
    ``withDetail``/``withHash`` toggle: those flags add fields but must not change tokenisation.
    """
    left = _analyzer_token_sequences(primary)
    right = _analyzer_token_sequences(companion)
    if left is None or right is None:
        return []
    if len(left) != len(right):
        return [
            Violation(
                check_name,
                f"{len(left)} results vs {len(right)} on the companion request",
            )
        ]
    for index, (first, second) in enumerate(zip(left, right)):
        if exact:
            if first != second:
                return [Violation(check_name, f"result[{index}] differs on an identical request")]
        else:
            if tuple(item[1] for item in first) != tuple(item[1] for item in second):
                return [Violation(check_name, f"result[{index}] token sequence differs")]
    return []


def analyzer_companions_for(query: QuerySpec) -> tuple[tuple[str, QuerySpec], ...]:
    """The companion requests that turn the analyzer's flag invariants into checks.

    One toggles ``withDetail``, one toggles ``withHash``, and one is the identical request for
    repeatability. They cost three extra requests, so the engine only draws them under
    ``--oracle-rate``.
    """
    if query.kind is not QueryKind.ANALYZER:
        return ()
    return (
        (CHECK_ANALYZER_DETAIL, replace(query, with_detail=not query.with_detail)),
        (CHECK_ANALYZER_HASH, replace(query, with_hash=not query.with_hash)),
        (CHECK_ANALYZER_REPEAT, replace(query)),
    )


# -- full-text search --------------------------------------------------------------------------


def _fts_expected(obs: Observation) -> frozenset[int] | None:
    """The ids the profiled token index says the query matches, or ``None`` when unprofiled."""
    query = obs.query
    if query.kind is not QueryKind.FTS or not query.text_field or not obs.text_profiles:
        return None
    profile = obs.text_profiles.get(query.text_field)
    if profile is None or not profile.token_ids:
        return None
    if not isinstance(query.text, str) or not query.text.strip():
        return None
    tokens = tuple(part for part in query.text.split() if part)
    if not tokens:
        return None
    for token in tokens:
        if token not in profile.token_ids:
            return None
    return profile.union(tokens)


def check_fts_response(obs: Observation) -> list[Violation]:
    """Containment, count and set equality for a BM25 full-text response.

    Measured on Milvus 3.0.3 (``scripts/probe_milvus_fts.py``, ``output/m2_text_profile_probe.txt``):
    a multi-word query is the union of the per-token document sets, the result is ordered by BM25
    descending, and for a single token the returned ids equal the profiled set exactly at
    ``limit >= df``. The count and set-equality checks are gated on no filter, no offset and
    ``nq = 1``; containment survives a filter (a filtered answer is a subset of the union).
    """
    if obs.query.kind is not QueryKind.FTS:
        return []
    if obs.query.text_predicate is not None:
        # The text predicate further narrows the BM25 result; the dedicated text check owns the
        # containment relation for that shape.
        return []
    expected = _fts_expected(obs)
    if expected is None:
        return []
    violations: list[Violation] = []
    returned = {row.get(obs.vocabulary.id_field) for row in obs.rows}
    outside = [row_id for row_id in returned if row_id not in expected]
    if outside:
        violations.append(
            Violation(
                CHECK_FTS_CONTAINMENT,
                f"{len(outside)} ids outside the token-union set: {outside[:5]}",
            )
        )
    clean = (
        obs.query.filter is None
        and obs.query.offset is None
        and obs.query.nq() == 1
    )
    if clean:
        expected_count = min(obs.query.limit, len(expected))
        if len(obs.rows) != expected_count:
            violations.append(
                Violation(
                    CHECK_FTS_COUNT,
                    f"expected {expected_count} rows for limit={obs.query.limit} "
                    f"over df={len(expected)}, got {len(obs.rows)}",
                )
            )
        if obs.query.limit >= len(expected) and returned != set(expected):
            violations.append(
                Violation(
                    CHECK_FTS_SET,
                    f"set differs from the token index at limit={obs.query.limit} "
                    f"(df={len(expected)}, returned={len(returned)})",
                )
            )
    return violations


def fts_companion_for(query: QuerySpec) -> QuerySpec | None:
    """The unpaginated twin of a paged FTS query, or ``None`` when there is nothing to compare."""
    if query.kind is not QueryKind.FTS or query.offset is None:
        return None
    return replace(query, offset=None)


def fts_text_companion_for(
    query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY
) -> QuerySpec | None:
    """The scalar-query twin of a BM25 request: the same filter and TEXT_MATCH(text).

    The FTS answer and the query answer must cover the same matching ids when the page is at least
    as wide as the result set. This is the cross-endpoint bridge between the text predicate and
    BM25; it is skipped when the FTS query already carries a text predicate or a page offset.
    """
    if query.kind is not QueryKind.FTS or query.offset is not None:
        return None
    if query.text_predicate is not None or not query.text or not query.text_field:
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
        sub_requests=(),
        rerank=None,
        search_aggregation=None,
        output_fields=(vocabulary.id_field,),
        search_params={},
        text=None,
        text_field=None,
        text_predicate=TextPredicate(query.text_field, query.text),
    )


def check_fts_text_match(fts: Observation, query: Observation) -> list[Violation]:
    """BM25 ids must be a subset of the same filter's TEXT_MATCH ids, exact when unpageed."""
    if fts.query.kind is not QueryKind.FTS or query.query.kind is not QueryKind.QUERY:
        return []
    id_field = fts.vocabulary.id_field
    if not id_field:
        return []
    fts_ids = {row.get(id_field) for row in fts.rows if isinstance(row.get(id_field), int)}
    query_ids = {row.get(id_field) for row in query.rows if isinstance(row.get(id_field), int)}
    missing = sorted(fts_ids - query_ids)
    if missing:
        return [
            Violation(
                CHECK_FTS_TEXT_MATCH,
                f"{len(missing)} BM25 ids are not in the TEXT_MATCH set, first: {missing[0]}",
            )
        ]
    if (
        fts.query.filter is None
        and fts.query.offset is None
        and (fts.query.limit == 0 or fts.query.limit >= len(query_ids))
        and fts_ids != query_ids
    ):
        missing = sorted(query_ids - fts_ids)
        return [
            Violation(
                CHECK_FTS_TEXT_MATCH,
                f"BM25 set differs from TEXT_MATCH at limit={fts.query.limit} "
                f"(text_match={len(query_ids)}, bm25={len(fts_ids)}, first missing={missing[:1]})",
            )
        ]
    return []


def check_text_predicate(obs: Observation) -> list[Violation]:
    """TEXT_MATCH/PHRASE_MATCH results against the profiled token index.

    TEXT_MATCH is an OR over the analysed query tokens, so the returned ids must be a subset of
    their union. When there is no scalar filter, no offset and the page is wide enough, the set is
    exact. PHRASE_MATCH with slop 0 is exact against adjacent token pairs in ``id_tokens``;
    larger slop values still use the token union as the necessary condition.
    """
    predicate = obs.query.text_predicate
    if predicate is None:
        return []
    profile = obs.text_profiles.get(predicate.field)
    if profile is None:
        return []
    id_field = obs.vocabulary.id_field
    if not id_field:
        return []
    ids = [row.get(id_field) for row in obs.rows if isinstance(row.get(id_field), int)]
    if not ids:
        return []
    tokens = tuple(predicate.text.split())
    expected = profile.union(tokens)
    exact = None
    if predicate.is_phrase and predicate.slop == 0 and len(tokens) == 2:
        first, second = tokens
        exact = {
            document
            for document, sequence in profile.id_tokens.items()
            if any(a == first and b == second for a, b in zip(sequence, sequence[1:]))
        }
        expected = exact
    outside = [value for value in ids if value not in expected]
    if outside:
        return [
            Violation(
                CHECK_PHRASE_MATCH if predicate.is_phrase else CHECK_TEXT_MATCH,
                f"{len(outside)} ids are outside the {'adjacent-pair' if exact is not None else 'token'} index, first: {outside[0]}",
            )
        ]
    if predicate.is_phrase:
        if (
            exact is not None
            and obs.query.nq() == 1
            and obs.query.kind is QueryKind.QUERY
            and obs.query.filter is None
            and obs.query.offset is None
            and not _range_search(obs)
            and (obs.query.limit == 0 or obs.query.limit >= len(expected))
            and set(ids) != expected
        ):
            missing = sorted(expected - set(ids))
            return [
                Violation(
                    CHECK_PHRASE_MATCH_COUNT,
                    f"phrase set differs at limit={obs.query.limit} "
                    f"(df={len(expected)}, returned={len(ids)}, first missing={missing[:1]})",
                )
            ]
        return []
    if (
        obs.query.nq() == 1
        and obs.query.kind is QueryKind.QUERY
        and obs.query.filter is None
        and obs.query.offset is None
        and not _range_search(obs)
        and (obs.query.limit == 0 or obs.query.limit >= len(expected))
        and set(ids) != expected
    ):
        missing = sorted(expected - set(ids))
        return [
            Violation(
                CHECK_TEXT_MATCH_COUNT,
                f"set differs from the token index at limit={obs.query.limit} "
                f"(df={len(expected)}, returned={len(ids)}, first missing={missing[:1]})",
            )
        ]
    return []


def check_lifecycle_response(obs: Observation) -> list[Violation]:
    """Post-conditions of a management request, written against the response body.

    A lifecycle answer is a status, not rows, so nothing here compares answers against data. What
    it does check is what the request itself promised: an insert reports as many entities as it
    carried, a ``has`` answers with an actual boolean, a compaction returns the job id that the
    follow-up probe needs. A backend that answers ``code: 0`` while dropping the promise is what
    this catches.
    """
    query = obs.query
    if query.kind is not QueryKind.LIFECYCLE:
        return []
    spec = obs.vocabulary.lifecycle
    response_key = spec.response_key if spec is not None else "data"
    payload = obs.payload or {}
    data = payload.get(response_key)
    if not isinstance(data, dict):
        return []
    operation = query.op or ""

    if operation == OpKind.INSERT.value:
        key = spec.insert_count_key if spec is not None else "insertCount"
        if key is None:
            return []
        sent = dict(query.op_args).get("data") or []
        inserted = data.get(key)
        if isinstance(inserted, int) and inserted != len(sent):
            return [
                Violation(
                    CHECK_LIFECYCLE_INSERT_COUNT,
                    f"{key}={inserted} for a request that carried {len(sent)} rows",
                )
            ]
        return []

    if operation == OpKind.HAS_COLLECTION.value:
        key = spec.has_key if spec is not None else "has"
        if key is None:
            return []
        has = data.get(key)
        if not isinstance(has, bool):
            return [Violation(CHECK_LIFECYCLE_HAS, f"{key} is {has!r}, not a boolean")]
        return []

    if operation == OpKind.COMPACT.value:
        key = spec.compaction_id_key if spec is not None else "compactionID"
        if key is None:
            return []
        job = data.get(key)
        if job in (None, 0):
            return [
                Violation(
                    CHECK_LIFECYCLE_COMPACTION_ID,
                    f"compaction accepted without a job id ({job!r}); the state probe cannot follow it",
                )
            ]
        return []

    if operation == OpKind.GET_LOAD_STATE.value:
        key = spec.load_state_key if spec is not None else "loadState"
        if key is None:
            return []
        state = data.get(key)
        if not isinstance(state, str) or not state:
            return [
                Violation(
                    CHECK_LIFECYCLE_LOAD_STATE,
                    f"load state answered {state!r}; the read-back is what the stream relies on",
                )
            ]
        return []

    if operation == OpKind.DESCRIBE_COLLECTION.value:
        key = spec.describe_name_key if spec is not None else "collectionName"
        if key is None:
            return []
        name = data.get(key)
        if name is not None and name != query.collection:
            return [
                Violation(
                    CHECK_LIFECYCLE_DESCRIBE,
                    f"described {name!r} for a request about {query.collection!r}",
                )
            ]
    return []


def check_response(obs: Observation) -> list[Violation]:
    """Every invariant that a single response must satisfy on its own."""
    if obs.query.kind is QueryKind.FACET:
        return check_facet_response(obs)
    if obs.query.kind is QueryKind.LIFECYCLE:
        # A management answer is not a page of rows: only its own post-conditions apply.
        return check_lifecycle_response(obs)
    violations: list[Violation] = []
    for check in (
        check_row_count,
        check_ordering,
        check_batch,
        check_filter,
        check_range,
        check_query_aggregation,
        check_search_aggregation,
        check_analyzer_response,
        check_fts_response,
        check_text_predicate,
        check_lifecycle_response,
    ):
        violations.extend(check(obs))
    return violations


# -- faceted search ----------------------------------------------------------------------------


def _aggregation_plan(query: QuerySpec):
    """The bucket plan when this is a faceted search, else ``None``."""
    if query.kind is not QueryKind.SEARCH_AGG:
        return None
    return query.search_aggregation


def _agg_blocks(obs: Observation) -> list[list[dict[str, Any]]] | None:
    """One bucket list per query vector, or ``None`` when the payload is not an aggregation."""
    if _aggregation_plan(obs.query) is None or not obs.payload:
        return None
    data = obs.payload.get("data")
    if not isinstance(data, list):
        return None
    blocks: list[list[dict[str, Any]]] = []
    for block in data:
        if not isinstance(block, dict) or not isinstance(block.get("buckets"), list):
            return None
        blocks.append([bucket for bucket in block["buckets"] if isinstance(bucket, dict)])
    return blocks


def _bucket_key(bucket: dict[str, Any]) -> tuple[Any, ...] | None:
    """The bucket's key values in request order, or ``None`` when the key block is malformed."""
    entries = bucket.get("key")
    if not isinstance(entries, list) or not entries:
        return None
    values: list[Any] = []
    for entry in entries:
        if not isinstance(entry, dict) or "value" not in entry:
            return None
        values.append(entry["value"])
    return tuple(values)


def _as_number(value: Any) -> float | None:
    """``value`` as a float, or ``None`` when it is not a number (bools are not numbers here)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _numbers_close(left: float, right: float) -> bool:
    return abs(left - right) <= max(1e-6, 1e-6 * max(abs(left), abs(right)))


def _monotone(values: list[Any], descending: bool) -> bool | None:
    """Whether ``values`` run in the requested direction, or ``None`` when they are not comparable."""
    try:
        return all(
            (left >= right) if descending else (left <= right)
            for left, right in zip(values, values[1:])
        )
    except TypeError:
        return None


def _aggregation_key_names(plan: Any, buckets: list[dict[str, Any]]) -> list[str] | None:
    """The key field names the response reports, when every bucket names them.

    A server may answer with field ids only; the positional check then has nothing to compare and
    stays silent instead of inventing a name.
    """
    for bucket in buckets:
        entries = bucket.get("key")
        if not isinstance(entries, list) or len(entries) != len(plan.fields):
            return None
        names = [entry.get("fieldName") for entry in entries if isinstance(entry, dict)]
        if len(names) != len(plan.fields) or not all(isinstance(name, str) and name for name in names):
            return None
        return names
    return None


def _bucket_metric_values(bucket: dict[str, Any]) -> dict[str, Any]:
    metrics = bucket.get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _bucket_key_has_null(bucket: dict[str, Any]) -> bool:
    key = bucket.get("key")
    if not isinstance(key, list):
        return False
    return any(isinstance(item, dict) and item.get("value") is None for item in key)


def _hit_sort_ordered(hits: list[dict[str, Any]], sort: tuple[Any, ...]) -> bool:
    """Whether hits obey the requested lexicographic sort.

    A multi-key sort is lexicographic, so a later key only orders rows whose earlier keys are
    equal -- checking each key across the whole page would accuse a correctly sorted page whose
    second key is not globally monotone. Keys the hits do not carry (a projection that left the
    sort field out) are skipped, and the check stops at a pair it cannot compare.
    """
    usable = [
        item
        for item in sort
        if hits and all(item.field in hit for hit in hits)
    ]
    if not usable:
        return True
    for left, right in zip(hits, hits[1:]):
        for item in usable:
            first, second = left[item.field], right[item.field]
            if first is None or second is None or isinstance(first, bool) or isinstance(second, bool):
                continue
            try:
                if first == second:
                    continue
                ordered = (second < first) if item.direction == "desc" else (first < second)
            except TypeError:
                continue
            if not ordered:
                return False
            break
    return True


def _check_aggregation_location(
    obs: Observation,
    plan: Any,
    buckets: list[dict[str, Any]],
    label: str,
    key_alias: str,
) -> list[Violation]:
    """Every assertion one bucket level must satisfy, nested levels included."""
    violations: list[Violation] = []
    if len(buckets) > plan.size:
        violations.append(
            Violation(CHECK_AGG_BUCKET_BOUND, f"{label}{len(buckets)} buckets for size={plan.size}")
        )
    expected_names = _aggregation_key_names(plan, buckets)
    keys: list[tuple[Any, ...]] = []
    seen: set[tuple[Any, ...]] = set()
    id_field = obs.vocabulary.id_field
    for index, bucket in enumerate(buckets):
        key = _bucket_key(bucket)
        if key is None:
            violations.append(Violation(CHECK_AGG_SHAPE, f"{label}bucket {index} has no key block"))
            continue
        keys.append(key)
        if key in seen:
            violations.append(Violation(CHECK_AGG_KEY_UNIQUE, f"{label}duplicate bucket key {key!r}"))
        seen.add(key)
        if expected_names is not None:
            names = [entry.get("fieldName") for entry in bucket["key"]]
            if names != list(plan.fields):
                violations.append(
                    Violation(
                        CHECK_AGG_SHAPE,
                        f"{label}bucket {index} key names {names} do not match {list(plan.fields)}",
                    )
                )
        count = bucket.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            violations.append(
                Violation(CHECK_AGG_SHAPE, f"{label}bucket {key!r} has a non-positive count {count!r}")
            )
            count = None
        if count is not None:
            bound = _true_group_bound(obs, plan, key)
            if bound is not None and count > bound:
                violations.append(
                    Violation(
                        CHECK_AGG_COUNT_BOUND,
                        f"{label}bucket {key!r} counts {count} entities but only {bound} exist",
                    )
                )
        violations.extend(_check_bucket_metrics(plan, bucket, count, label))
        violations.extend(_check_bucket_hits(obs, plan, bucket, count, key, label, id_field))
        violations.extend(_check_bucket_subgroups(obs, plan, bucket, count, label, key_alias))
    if not violations:
        violations.extend(_check_bucket_order(plan, buckets, keys, label, key_alias))
    return violations


def _true_group_bound(obs: Observation, plan: Any, key: tuple[Any, ...]) -> int | None:
    """An upper bound on the bucket's cardinality from the profiled columns, if one is known.

    A bucket aggregates a subset of the rows that share its key, so its count can never exceed
    that key's cardinality in the whole collection. With several key fields the bound is the
    *smallest* of the individual group sizes, which is still sound for the joint group. A field
    without a profile, or a key the profile never saw, leaves the bound unknown.
    """
    bounds: list[int] = []
    for field, value in zip(plan.fields, key):
        profile = obs.columns.get(field)
        if profile is None or not profile.counts:
            return None
        try:
            count = profile.counts.get(value)
        except TypeError:
            return None
        if count is None:
            return None
        bounds.append(int(count))
    return min(bounds) if bounds else None


def _check_bucket_metrics(
    plan: Any, bucket: dict[str, Any], count: int | None, label: str
) -> list[Violation]:
    """The metric block of one bucket: presence, the count identity, and the arithmetic between them."""
    violations: list[Violation] = []
    metrics = _bucket_metric_values(bucket)
    numbers: dict[str, float] = {}
    for metric in plan.metrics:
        if metric.alias not in metrics:
            if _bucket_key_has_null(bucket):
                # Aggregating an all-null group has no meaningful numeric value; 3.0.3 emits an
                # empty metrics object for that bucket instead of a null alias. Do not demand the
                # alias there; a missing alias on a non-null key is still a violation.
                continue
            violations.append(
                Violation(CHECK_AGG_METRIC, f"{label}metric alias {metric.alias!r} is missing from the bucket")
            )
            continue
        value = metrics[metric.alias]
        if metric.op == "count":
            number = _as_number(value)
            if number is None:
                violations.append(
                    Violation(CHECK_AGG_METRIC, f"{label}count metric {metric.alias!r} is not a number: {value!r}")
                )
            elif count is not None and number != count:
                violations.append(
                    Violation(
                        CHECK_AGG_METRIC,
                        f"{label}metric {metric.alias!r} counts {number:g} but the bucket count is {count}",
                    )
                )
            continue
        number = _as_number(value)
        if number is not None:
            numbers[metric.alias] = number
        elif metric.op in ("avg", "sum") and value is not None:
            violations.append(
                Violation(
                    CHECK_AGG_METRIC,
                    f"{label}numeric metric {metric.alias!r} carries a non-number: {value!r}",
                )
            )
    # sum == avg * count, and min <= avg <= max, over the aliases this bucket carries. Both are
    # arithmetic identities, so a mismatch is a wrong answer rather than an approximation -- but
    # only over the *same field*: a sum over one column and an average over another are unrelated
    # numbers, and comparing them anyway was a false invariant (sum(price) vs avg(doc_id)).
    sums_by_field: dict[str, float] = {}
    averages_by_field: dict[str, float] = {}
    for metric in plan.metrics:
        if metric.alias not in numbers:
            continue
        if metric.op == "sum":
            sums_by_field.setdefault(metric.field, numbers[metric.alias])
        elif metric.op == "avg":
            averages_by_field.setdefault(metric.field, numbers[metric.alias])
    if count:
        for field, total in sums_by_field.items():
            average = averages_by_field.get(field)
            if average is None:
                continue
            if not _numbers_close(total, average * count):
                violations.append(
                    Violation(
                        CHECK_AGG_METRIC,
                        f"{label}sum({field}) {total:g} != avg({field}) {average:g} * count {count}",
                    )
                )
    for metric in plan.metrics:
        if metric.op != "avg" or metric.alias not in numbers:
            continue
        # The average of a set lies between its extremes, so when this bucket also carries a min
        # and a max over the same field the three numbers have to agree.
        extremes = [
            numbers[other.alias]
            for other in plan.metrics
            if other.field == metric.field
            and other.op in ("min", "max")
            and other.alias in numbers
        ]
        if len(extremes) < 2:
            continue
        low, high = min(extremes), max(extremes)
        if not low - 1e-9 <= numbers[metric.alias] <= high + 1e-9:
            violations.append(
                Violation(
                    CHECK_AGG_METRIC,
                    f"{label}avg {numbers[metric.alias]:g} is outside [{low:g}, {high:g}]",
                )
            )
    return violations


def _check_bucket_hits(
    obs: Observation,
    plan: Any,
    bucket: dict[str, Any],
    count: int | None,
    key: tuple[Any, ...],
    label: str,
    id_field: str,
) -> list[Violation]:
    """The hits block: its size, its key agreement, its primary keys and its order."""
    violations: list[Violation] = []
    hits = bucket.get("hits")
    if hits is None:
        hits = []
    if not isinstance(hits, list) or any(not isinstance(hit, dict) for hit in hits):
        return [Violation(CHECK_AGG_HITS, f"{label}bucket {key!r} has a malformed hits block")]
    if plan.top_hits is None:
        # Measured: without a topHits block the server aggregates one entity per bucket and
        # returns no hits at all.
        if hits:
            violations.append(
                Violation(CHECK_AGG_HITS, f"{label}bucket {key!r} returned {len(hits)} hits without topHits")
            )
        return violations
    window = plan.top_hits.size
    if len(hits) > window:
        violations.append(
            Violation(CHECK_AGG_HITS, f"{label}bucket {key!r} returned {len(hits)} hits for topHits={window}")
        )
    if count is not None and len(hits) != min(count, window):
        violations.append(
            Violation(
                CHECK_AGG_HITS,
                f"{label}bucket {key!r} returned {len(hits)} hits, expected min(count={count}, {window})",
            )
        )
    primary_keys = [hit.get(id_field) for hit in hits]
    if len(set(primary_keys)) != len(primary_keys):
        violations.append(Violation(CHECK_AGG_HITS, f"{label}bucket {key!r} repeats a primary key"))
    for hit in hits:
        for field, value in zip(plan.fields, key):
            if field in hit and hit[field] != value:
                violations.append(
                    Violation(
                        CHECK_AGG_HITS,
                        f"{label}hit {hit.get(id_field)!r} carries {field}={hit[field]!r} "
                        f"but its bucket key is {value!r}",
                    )
                )
                break
    if plan.top_hits.sort:
        if not _hit_sort_ordered(hits, plan.top_hits.sort):
            values = [hit.get(plan.top_hits.sort[0].field) for hit in hits]
            violations.append(
                Violation(CHECK_AGG_HITS, f"{label}hits are not ordered by the requested sort: {values[:8]}")
            )
    else:
        distances = [hit[obs.vocabulary.score_field] for hit in hits if obs.vocabulary.score_field in hit]
        descending = obs.vocabulary.similarity(obs.query.metric)
        order = _monotone(distances, bool(descending) if descending is not None else True)
        if order is False:
            violations.append(
                Violation(CHECK_AGG_HITS, f"{label}hits are not score-ordered: {distances[:8]}")
            )
    return violations


def _check_bucket_subgroups(
    obs: Observation,
    plan: Any,
    bucket: dict[str, Any],
    count: int | None,
    label: str,
    key_alias: str,
) -> list[Violation]:
    """The nested level: its presence, its share of the parent and its own assertions."""
    sub_buckets = bucket.get("subGroups")
    if plan.sub is None:
        if sub_buckets:
            return [
                Violation(
                    CHECK_AGG_SHAPE,
                    f"{label}subGroups present without a subAggregation: {len(sub_buckets)} entries",
                )
            ]
        return []
    if not isinstance(sub_buckets, list) or any(not isinstance(item, dict) for item in sub_buckets):
        return [Violation(CHECK_AGG_SHAPE, f"{label}subGroups is not a bucket list")]
    violations: list[Violation] = []
    if count is not None:
        sub_total = sum(
            item.get("count") for item in sub_buckets if isinstance(item.get("count"), int)
        )
        if sub_total > count:
            violations.append(
                Violation(
                    CHECK_AGG_SHAPE,
                    f"{label}sub-buckets hold {sub_total} entities but the parent holds {count}",
                )
            )
    violations.extend(
        _check_aggregation_location(obs, plan.sub, sub_buckets, f"{label}sub:", key_alias)
    )
    return violations


def _check_bucket_order(
    plan: Any, buckets: list[dict[str, Any]], keys: list[tuple[Any, ...]], label: str, key_alias: str
) -> list[Violation]:
    """The bucket sequence follows the requested ``order`` keys."""
    for item in plan.order:
        if item.key == key_alias:
            if len(plan.fields) == 1:
                values: list[Any] = [key[0] for key in keys]
            else:
                values = [key for key in keys]
        else:
            values = [_bucket_metric_values(bucket).get(item.key) for bucket in buckets]
            if any(value is None for value in values):
                continue
        ordered = _monotone(values, item.direction == "desc")
        if ordered is False:
            return [
                Violation(
                    CHECK_AGG_ORDER,
                    f"{label}buckets are not ordered by {item.key} {item.direction}: {values[:8]}",
                )
            ]
    return []


def check_search_aggregation(obs: Observation) -> list[Violation]:
    """The shape and the internal arithmetic of a faceted-search response (measured on 3.0.3).

    The response is one bucket block per query vector plus a top-level ``aggTopks`` list. The
    invariants asserted here need no second request: the two counts agree with each other and with
    the payload, a bucket's count never exceeds the cardinality the profile measured for its key,
    the metrics satisfy their own arithmetic (``sum == avg * count``, ``min <= avg <= max``, a
    ``count`` metric equal to the bucket count), the hits are a subset of the bucket's entities,
    are unique, belong to the bucket's key and follow the requested order, and a nested level
    holds no more entities than its parent. Any bug in the reduce or in the response builder shows
    up as a disagreement between two numbers that are supposed to be the same.
    """
    plan = _aggregation_plan(obs.query)
    if plan is None or not obs.payload:
        return []
    spec = obs.vocabulary.search_aggregation
    key_alias = spec.key_alias if spec is not None else "_key"
    payload = obs.payload
    nq = obs.query.nq()
    agg_topks = payload.get("aggTopks")
    if (
        not isinstance(agg_topks, list)
        or len(agg_topks) != nq
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in agg_topks)
    ):
        return [
            Violation(CHECK_AGG_SHAPE, f"aggTopks {agg_topks!r} is not {nq} non-negative integers")
        ]
    blocks = _agg_blocks(obs)
    if blocks is None:
        return [Violation(CHECK_AGG_SHAPE, "data is not one bucket block per query vector")]
    violations: list[Violation] = []
    if len(blocks) != nq:
        violations.append(Violation(CHECK_AGG_SHAPE, f"{len(blocks)} bucket blocks for nq={nq}"))
    sizes = [len(block) for block in blocks]
    if sum(agg_topks) != sum(sizes):
        violations.append(
            Violation(CHECK_AGG_SHAPE, f"aggTopks {agg_topks} does not match {sizes} buckets")
        )
    for index, block in enumerate(blocks):
        label = f"query {index}: " if len(blocks) > 1 else ""
        violations.extend(_check_aggregation_location(obs, plan, block, label, key_alias))
    return violations


def check_facet_response(obs: Observation) -> list[Violation]:
    """The shape and exact counts of a direct facet response.

    Qdrant returns ``result.hits[{value,count}]`` sorted by count descending. When the query asked
    for ``exact`` counts and the profiler saw the whole collection, the returned count for each
    value is recomputable: it is the profiled bucket cardinality. A request with a filter, an
    approximate request, or an incomplete profile falls back to structural checks only.
    """
    query = obs.query
    facet = query.facet
    if query.kind is not QueryKind.FACET or facet is None:
        return []
    payload = obs.payload
    result = payload.get("result") if isinstance(payload, dict) else None
    hits = result.get("hits") if isinstance(result, dict) else None
    if not isinstance(hits, list):
        return [Violation(CHECK_FACET_SHAPE, "result.hits is not a list")]
    if len(hits) > query.limit:
        return [
            Violation(
                CHECK_FACET_LIMIT,
                f"{len(hits)} facet buckets returned for limit={query.limit}",
            )
        ]

    violations: list[Violation] = []
    counts: list[int] = []
    seen: set[tuple[str, str]] = set()
    for index, hit in enumerate(hits):
        if not isinstance(hit, dict) or "value" not in hit or "count" not in hit:
            return [Violation(CHECK_FACET_SHAPE, f"bucket {index} is not a value/count object")]
        value = hit["value"]
        count = hit["count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return [
                Violation(
                    CHECK_FACET_SHAPE,
                    f"bucket {index} has a non-integer or negative count: {count!r}",
                )
            ]
        identity = (type(value).__name__, repr(value))
        if identity in seen:
            return [Violation(CHECK_FACET_SHAPE, f"bucket {index} repeats value {value!r}")]
        seen.add(identity)
        counts.append(count)

    if counts != sorted(counts, reverse=True):
        violations.append(
            Violation(CHECK_FACET_ORDER, f"facet counts are not descending: {counts[:8]}")
        )

    profile = (
        _complete_profile(
            obs,
            facet.field,
            filter_on_field=(
                query.filter is not None
                and referenced_fields(query.filter) <= {facet.field}
            ),
        )
        if facet.exact
        else None
    )
    if profile is None:
        return violations
    expected = profile.counts
    if query.filter is not None and referenced_fields(query.filter) <= {facet.field}:
        # The predicate is constant inside each facet bucket, so applying it to the bucket key
        # gives the exact filtered count without a second request.
        expected = {
            value: count
            for value, count in expected.items()
            if count > 0 and evaluate(query.filter, {facet.field: value})
        }
    try:
        returned_expected = [expected[hit["value"]] for hit in hits]
    except (KeyError, TypeError):
        return violations
    if returned_expected != counts:
        violations.append(
            Violation(
                CHECK_FACET_COUNT,
                f"facet counts {counts[:8]} disagree with profile {returned_expected[:8]}",
            )
        )

    expected_top = sorted(expected.values(), reverse=True)[: len(counts)]
    if counts != expected_top:
        violations.append(
            Violation(
                CHECK_FACET_COUNT,
                f"facet top counts {counts[:8]} differ from profile top counts {expected_top[:8]}",
            )
        )
    expected_length = min(query.limit, len(expected))
    if len(hits) != expected_length:
        violations.append(
            Violation(
                CHECK_FACET_COUNT,
                f"{len(hits)} facet buckets returned; expected {expected_length} "
                f"for limit={query.limit} over {len(expected)} values",
            )
        )
    return violations


def check_facet_repeatability(original: Observation, repeated: Observation) -> list[Violation]:
    """The same facet request on a stable collection must return the same value/count list."""
    if original.query.kind is not QueryKind.FACET:
        return []

    def buckets(observation: Observation) -> list[dict[str, Any]] | None:
        payload = observation.payload
        result = payload.get("result") if isinstance(payload, dict) else None
        hits = result.get("hits") if isinstance(result, dict) else None
        if not isinstance(hits, list):
            return None
        return [hit for hit in hits if isinstance(hit, dict)]

    left = buckets(original)
    right = buckets(repeated)
    if left is None or right is None or left == right:
        return []
    return [
        Violation(
            CHECK_FACET_REPEAT,
            f"repeated facet request changed: {left[:4]!r} vs {right[:4]!r}",
        )
    ]


def check_facet_total_count(obs: Observation, total: int) -> list[Violation]:
    """Bucket counts cannot exceed the filtered population; all buckets must sum to it.

    A filtered facet whose limit is larger than the distinct-value count returns every bucket, so
    its counts must add up to an independent ``points/count`` answer. When the limit truncates the
    answer only the upper bound is defensible.
    """
    query = obs.query
    if query.kind is not QueryKind.FACET or query.facet is None:
        return []
    profile = obs.columns.get(query.facet.field)
    if profile is not None and (profile.array or profile.nulls):
        # Array element counts sum above the row count and facet buckets exclude nulls; the
        # scalar "sum equals filtered population" relation does not hold.
        return []
    payload = obs.payload
    result = payload.get("result") if isinstance(payload, dict) else None
    hits = result.get("hits") if isinstance(result, dict) else None
    if not isinstance(hits, list):
        return []
    counts = [
        hit.get("count")
        for hit in hits
        if isinstance(hit, dict)
        and isinstance(hit.get("count"), int)
        and not isinstance(hit.get("count"), bool)
    ]
    if len(counts) != len(hits):
        return []
    total_buckets = sum(counts)
    if total_buckets > total:
        return [
            Violation(
                CHECK_FACET_TOTAL,
                f"facet buckets sum to {total_buckets}, filtered count is {total}",
            )
        ]
    if len(hits) < query.limit and total_buckets != total:
        return [
            Violation(
                CHECK_FACET_TOTAL,
                f"facet buckets sum to {total_buckets}, filtered count is {total} "
                f"with limit={query.limit}",
            )
        ]
    return []


def check_facet_bucket_counts(
    obs: Observation, counts: dict[Any, int]
) -> list[Violation]:
    """Compare each filtered facet bucket with an independent ``points/count`` answer.

    ``counts`` is built by the engine by adding ``facet.field == bucket-value`` to the original
    predicate. Missing entries (a failed companion) stay silent rather than accusing the facet.
    """
    if obs.query.kind is not QueryKind.FACET or obs.query.facet is None:
        return []
    payload = obs.payload
    result = payload.get("result") if isinstance(payload, dict) else None
    hits = result.get("hits") if isinstance(result, dict) else None
    if not isinstance(hits, list):
        return []
    violations: list[Violation] = []
    for hit in hits:
        if not isinstance(hit, dict) or "value" not in hit or "count" not in hit:
            continue
        value = hit["value"]
        try:
            expected = counts.get(value)
        except TypeError:
            continue
        if expected is None:
            continue
        actual = hit["count"]
        if not isinstance(actual, int) or isinstance(actual, bool):
            continue
        if actual != expected:
            violations.append(
                Violation(
                    CHECK_FACET_BUCKET,
                    f"bucket {value!r} count={actual}, points/count={expected}",
                )
            )
    return violations


def aggregation_companion_for(
    query: QuerySpec,
    vocabulary: Vocabulary = NEUTRAL_VOCABULARY,
    field_types: dict[str, str] | None = None,
) -> QuerySpec | None:
    """The scalar-query request that recomputes this aggregation's buckets, if one exists.

    Milvus answers the same grouping on ``/entities/query`` with ``groupByFields`` plus
    aggregation expressions, so the bucket plan can be *recomputed* exactly rather than bounded --
    provided the buckets are not truncated (a single key field, an explicit ``topHits`` window at
    least as large as the biggest group) and no nested level changes the parent's window. The
    comparison is gated on those facts by :func:`check_aggregation_matches_query`; this builder
    only refuses the shapes it knows cannot be replayed.
    """
    plan = query.search_aggregation
    if query.kind is not QueryKind.SEARCH_AGG or plan is None:
        return None
    if vocabulary.scalar_query is None or vocabulary.query_aggregation is None:
        return None
    if len(plan.fields) != 1 or plan.sub is not None or plan.top_hits is None:
        return None
    from dataclasses import replace

    spec = vocabulary.query_aggregation
    expressions: list[str] = [f"{spec.count_function}(*)"]
    types = field_types or {}
    for metric in plan.metrics:
        # ``sum``/``avg`` over a string field is refused by the query endpoint (measured 1100), so
        # only the metrics whose field is declared numeric are replayed. The rest still get the
        # internal-arithmetic checks from the response itself.
        if types.get(metric.field) not in ("int", "float"):
            continue
        expression = f"{metric.op}({metric.field})"
        if expression not in expressions:
            expressions.append(expression)
    return replace(
        query,
        kind=QueryKind.QUERY,
        vector=[],
        vector_field="",
        metric="",
        search_params={},
        search_aggregation=None,
        group_by_fields=plan.fields,
        aggregations=tuple(expressions),
        order_by=(),
        offset=None,
        limit=0,
        extra_vectors=(),
        text=None,
    )


def aggregation_replay_applies(obs: Observation) -> bool:
    """Whether this response's buckets are complete enough to recompute exactly.

    A bucket is only comparable when the aggregation covered its whole group: one key field (the
    query endpoint's ``groupByFields`` replay is built for one), no nested level (it changes the
    parent's window), no range pair (it narrows the candidate set), a profiled key column whose
    sample covers the collection, a page at least as wide as the key space, and a per-bucket
    window at least as large as the biggest group. Anything less and a bucket is legitimately
    truncated, so the comparison has to stay silent rather than accuse a correct answer.
    """
    plan = _aggregation_plan(obs.query)
    if plan is None:
        return False
    if len(plan.fields) != 1 or plan.sub is not None or plan.top_hits is None:
        return False
    if _range_search(obs):
        return False
    profile = obs.columns.get(plan.fields[0])
    if profile is None or not profile.counts or obs.collection_rows is None:
        return False
    if sum(profile.counts.values()) != obs.collection_rows:
        return False
    if len(profile.counts) > plan.size:
        return False
    return max(profile.counts.values()) <= plan.hit_limit()


def check_aggregation_matches_query(obs: Observation, companion: Observation) -> list[Violation]:
    """The bucket page equals the scalar-query endpoint's recomputation of the same grouping.

    Both endpoints group the same predicate over the same collection, so once every bucket holds
    its whole group the two answers must agree entity for entity: the bucket's ``count`` with
    ``count(*)`` and each metric with the matching aggregation expression. Whether the buckets are
    complete enough for that is decided by :func:`aggregation_replay_applies`.
    """
    plan = _aggregation_plan(obs.query)
    if plan is None or companion.query.kind is not QueryKind.QUERY:
        return []
    if not aggregation_replay_applies(obs):
        return []
    field = plan.fields[0]
    blocks = _agg_blocks(obs)
    if blocks is None:
        return []
    expressions = tuple(companion.query.aggregations)
    expected: dict[Any, dict[str, Any]] = {}
    for row in companion.rows:
        if field not in row:
            return []
        expected[row[field]] = row
    violations: list[Violation] = []
    for index, block in enumerate(blocks):
        label = f"query {index}: " if len(blocks) > 1 else ""
        for bucket in block:
            key = _bucket_key(bucket)
            if key is None or len(key) != 1:
                continue
            row = expected.get(key[0])
            if row is None:
                violations.append(
                    Violation(CHECK_AGG_MATCHES_QUERY, f"{label}bucket {key[0]!r} is absent from the query result")
                )
                continue
            count = bucket.get("count")
            if isinstance(count, int) and not isinstance(count, bool):
                if row.get(f"{_count_expression(companion)}") != count:
                    violations.append(
                        Violation(
                            CHECK_AGG_MATCHES_QUERY,
                            f"{label}bucket {key[0]!r} counts {count} but the query says "
                            f"{row.get(_count_expression(companion))!r}",
                        )
                    )
            metrics = _bucket_metric_values(bucket)
            for metric in plan.metrics:
                expression = f"{metric.op}({metric.field})"
                if expression not in expressions or metric.alias not in metrics:
                    continue
                actual = _as_number(metrics[metric.alias])
                wanted = _as_number(row.get(expression))
                if actual is None or wanted is None:
                    continue
                if not _numbers_close(actual, wanted):
                    violations.append(
                        Violation(
                            CHECK_AGG_MATCHES_QUERY,
                            f"{label}bucket {key[0]!r} {expression} is {actual:g}, query says {wanted:g}",
                        )
                    )
    return violations


def _count_expression(companion: Observation) -> str:
    """The ``count(*)`` expression name the companion used."""
    for expression in companion.query.aggregations:
        if expression.startswith("count(") and "*" in expression:
            return expression
    return "count(*)"


def _prefix_boundary_tie(
    large_group: list[dict], small_group: list[dict], score_field: str
) -> bool:
    """Whether the prefix mismatch can be explained by a tie at the cut.

    A ranking promise orders by score; it does not promise an order *within* equal scores. If the
    last row of the smaller page ties with the next row of the larger page, either row may be
    returned at that position. Qdrant demonstrates this with a zero query vector against COSINE:
    every score is 0 and ``limit=7`` and ``limit=8`` return different sixth/seventh ids.
    """
    if not small_group or len(small_group) >= len(large_group):
        return False
    large_scores = [row.get(score_field) for row in large_group]
    small_scores = [row.get(score_field) for row in small_group]
    if not all(isinstance(value, int | float) for value in (*large_scores, *small_scores)):
        return False
    if small_scores != large_scores[: len(small_scores)]:
        return False
    cut = len(small_scores) - 1
    return large_scores[cut] == large_scores[cut + 1]


def check_prefix(larger: Observation, smaller: Observation) -> list[Violation]:
    """A smaller top-k is a prefix of a larger one over the same query, block by block.

    The two requests must differ in ``limit`` alone, and a multi-vector pair is compared per query
    block: the flat responses are not prefix-compatible across block boundaries even when every
    block is.

    Only an exact ranking promises this. A backend whose vocabulary declares
    ``topk_prefix_stable=False`` (Milvus's default AUTOINDEX is approximate) may explore
    differently at a different k, so the check stays silent rather than reporting a recall
    difference as a violation. A tie at the page boundary is also exempt: the score order is
    promised, but the order within one score is not.
    """
    if not (
        (larger.vocabulary.topk_prefix_stable and smaller.vocabulary.topk_prefix_stable)
        or (_exact(larger.query) and _exact(smaller.query))
    ):
        return []
    if smaller.query.limit >= larger.query.limit or smaller.query.nq() != larger.query.nq():
        return []
    larger_groups = _groups(larger)
    smaller_groups = _groups(smaller)
    if larger_groups is None or smaller_groups is None:
        return []
    violations: list[Violation] = []
    id_field = larger.vocabulary.id_field
    score_field = larger.vocabulary.score_field
    for index, (large_group, small_group) in enumerate(zip(larger_groups, smaller_groups)):
        large_ids = [row.get(id_field) for row in large_group]
        small_ids = [row.get(id_field) for row in small_group]
        label = f"group {index}: " if len(larger_groups) > 1 else ""
        if len(small_ids) > len(large_ids):
            violations.append(
                Violation(
                    CHECK_PREFIX,
                    f"{label}limit={smaller.query.limit} returned {len(small_ids)} rows while limit={larger.query.limit} returned {len(large_ids)}",
                )
            )
        elif small_ids != large_ids[: len(small_ids)]:
            if _prefix_boundary_tie(large_group, small_group, score_field):
                continue
            violations.append(
                Violation(
                    CHECK_PREFIX,
                    f"{label}limit={smaller.query.limit} ids {small_ids[:6]} are not the prefix of limit={larger.query.limit} ids {large_ids[:6]}",
                )
            )
    return violations


def check_offset_window(paged: Observation, unpaged: Observation) -> list[Violation]:
    """A page equals the same window of the unpaginated order, block by block.

    Verified against Milvus 3.0.1 for one vector (``offset=k, limit=m`` equals rows ``k .. k+m``
    of ``limit=k+m``) and per block for several vectors. Between runs the ranking itself can move,
    so this is only meaningful when both responses came from the same run against the same data.
    """
    offset = paged.query.offset
    if offset is None or unpaged.query.offset is not None:
        return []
    if not (
        (paged.vocabulary.offset_window_stable and unpaged.vocabulary.offset_window_stable)
        or (_exact(paged.query) and _exact(unpaged.query))
    ):
        # An approximate ANN backend does not promise that paginating with offset returns the
        # same window of the unpaginated order: Qdrant's HNSW explicitly documents duplicate and
        # skipped points under offset pagination. Comparing the two would report a recall
        # difference as a violation, so the check stays silent unless the backend declares the
        # relation stable (or the run used an exact search, which the vocabulary would mirror).
        return []
    if unpaged.query.limit < offset + paged.query.limit:
        return []
    if paged.query.nq() != unpaged.query.nq():
        return []
    paged_groups = _groups(paged)
    unpaged_groups = _groups(unpaged)
    if paged_groups is None or unpaged_groups is None:
        return []
    violations: list[Violation] = []
    id_field = paged.vocabulary.id_field
    for index, (page, full) in enumerate(zip(paged_groups, unpaged_groups)):
        full_ids = [row.get(id_field) for row in full]
        expected = full_ids[offset : offset + len(page)]
        page_ids = [row.get(id_field) for row in page]
        if page_ids != expected:
            label = f"group {index}: " if len(paged_groups) > 1 else ""
            violations.append(
                Violation(
                    CHECK_OFFSET,
                    f"{label}offset={offset} limit={paged.query.limit} ids {page_ids[:6]} are not window {expected[:6]} of the unpaginated order",
                )
            )
    return violations


def check_grouping(obs: Observation, ungrouped: Observation) -> list[Violation]:
    """A grouped response against the same query ungrouped.

    Measured on Milvus 3.0.3 samples: grouped rows come from the ungrouped order, and within a
    group the relative order is preserved (the group's first row is the first occurrence of that
    group value in the ungrouped list). The check only reasons about rows the companion contains:
    a row beyond the companion's window is skipped rather than accused. A batch grouped response
    has block boundaries this check cannot reason about (see ``_grouped_blocks``), so it stays
    silent there.
    """
    query = obs.query
    if query.group_by is None or query.offset is not None or query.nq() > 1:
        return []
    blocks = _grouped_blocks(obs)
    if blocks is None:
        return []
    runs = _group_runs(blocks[0], query.group_by)
    if runs is None:
        return []
    violations: list[Violation] = []
    id_field = obs.vocabulary.id_field
    positions = {row.get(id_field): index for index, row in enumerate(ungrouped.rows)}
    for index, run in enumerate(runs):
        seen = [positions.get(row.get(id_field)) for row in run if row.get(id_field) in positions]
        if seen != sorted(seen):
            violations.append(
                Violation(
                    CHECK_GROUP_CONSISTENCY,
                    f"group {index} rows appear out of the ungrouped order: positions {seen}",
                )
            )
    return violations


def check_group_window(paged: Observation, unpaged: Observation) -> list[Violation]:
    """A grouped page equals the same group window of the unpaginated grouped order.

    Measured on Milvus 3.0.3: with grouping on, ``offset`` skips *groups*, so the paged group
    sequence must equal groups ``offset .. offset+limit`` of the unpaginated sequence. Batch
    responses stay silent, as in ``_grouped_blocks``.
    """
    query = paged.query
    if query.group_by is None or query.offset is None or unpaged.query.offset is not None:
        return []
    if query.nq() > 1:
        return []
    if unpaged.query.limit < query.offset + query.limit:
        return []
    paged_blocks = _grouped_blocks(paged)
    unpaged_blocks = _grouped_blocks(unpaged)
    if paged_blocks is None or unpaged_blocks is None:
        return []
    field = query.group_by
    paged_runs = _group_runs(paged_blocks[0], field)
    unpaged_runs = _group_runs(unpaged_blocks[0], field)
    if paged_runs is None or unpaged_runs is None:
        return []
    paged_values = [run[0].get(field) for run in paged_runs]
    unpaged_values = [run[0].get(field) for run in unpaged_runs]
    expected = unpaged_values[query.offset : query.offset + len(paged_values)]
    if paged_values != expected:
        return [
            Violation(
                CHECK_GROUP_WINDOW,
                f"offset={query.offset} groups {paged_values[:6]} are not window {expected[:6]} of the unpaginated order",
            )
        ]
    return []


def check_hybrid(obs: Observation, sub_observations: list[Observation]) -> list[Violation]:
    """A hybrid response against its sub-requests replayed one at a time.

    Measured on Milvus 3.0.3 (``scripts/probe_milvus_hybrid{,2}.py``): ids are deduplicated
    across sub-results, every returned id must be in some sub-result, and the response distance
    *is* the rerank score -- ``sum(1/(k+rank_i))`` per list for rrf, ``sum(w_i * s_i)`` for
    weighted (missing side contributes 0), both verified row by row. The exact recompute needs a
    companion for every sub-request; the engine only calls this when all of them could be
    replayed (a text sub cannot be replayed on the search endpoint, measured 1100).
    """
    query = obs.query
    if query.kind is not QueryKind.HYBRID:
        return []
    violations: list[Violation] = []
    id_field = obs.vocabulary.id_field
    score_field = obs.vocabulary.score_field
    ids = [row.get(id_field) for row in obs.rows]
    if len(set(ids)) != len(ids):
        violations.append(
            Violation(CHECK_HYBRID_SUBSET, f"{len(ids) - len(set(ids))} duplicate ids in the hybrid response")
        )
    union = set()
    for sub in sub_observations:
        union.update(row.get(id_field) for row in sub.rows)
    missing = [rid for rid in ids if rid not in union]
    if missing:
        violations.append(
            Violation(CHECK_HYBRID_SUBSET, f"{len(missing)} hybrid ids are in no sub-result, first: {missing[0]}")
        )
    rerank = query.rerank
    if rerank is None or len(sub_observations) != len(query.sub_requests) or not sub_observations:
        return violations
    spec = obs.vocabulary.hybrid_search
    if spec is None or rerank.strategy not in spec.exact_scoring:
        # The backend declared a fusion strategy whose score formula has not been measured, so the
        # subset check above stands but the exact recompute stays silent rather than guessing.
        return violations
    if rerank.strategy == "rrf":
        k = rerank.params.get("k", spec.rrf_default_k)
        if not isinstance(k, int | float):
            return violations
        k = float(k)
        # Milvus's first row is rank 1; Qdrant's RRF uses zero-based ranks. The vocabulary names
        # the base so the same formula is correct for both.
        base = spec.rrf_rank_base
        ranks = [
            {row.get(id_field): index + base for index, row in enumerate(sub.rows)}
            for sub in sub_observations
        ]
        for index, rid in enumerate(ids):
            expected = sum(1.0 / (k + ranks[i][rid]) for i in range(len(ranks)) if rid in ranks[i])
            actual = obs.rows[index].get(score_field)
            if isinstance(actual, int | float) and not math.isclose(
                float(actual), expected, rel_tol=1e-6, abs_tol=1e-9
            ):
                violations.append(
                    Violation(
                        CHECK_HYBRID_SCORE,
                        f"row {index} rrf score {actual} != expected {round(expected, 8)}",
                    )
                )
                break
    elif rerank.strategy == "weighted":
        weights = rerank.params.get("weights")
        if isinstance(weights, list) and len(weights) == len(sub_observations):
            sub_scores = [
                {row.get(id_field): row.get(score_field) for row in sub.rows if isinstance(row.get(score_field), int | float)}
                for sub in sub_observations
            ]
            for index, rid in enumerate(ids):
                expected = sum(
                    float(weights[i]) * float(sub_scores[i].get(rid, 0.0))
                    for i in range(len(weights))
                )
                actual = obs.rows[index].get(score_field)
                if isinstance(actual, int | float) and not math.isclose(
                    float(actual), expected, rel_tol=1e-6, abs_tol=1e-6
                ):
                    violations.append(
                        Violation(
                            CHECK_HYBRID_SCORE,
                            f"row {index} weighted score {actual} != expected {round(expected, 4)}",
                        )
                    )
                    break
    return violations


def grouped_companion_for(query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY) -> QuerySpec | None:
    """The second request that makes a grouped query checkable, if one is available.

    A paged grouped query is compared against the same grouping without the offset but with the
    window included (offset skips groups, measured); an unpaged one against the same query
    *ungrouped*, with ``limit`` widened to ``limit * group_size`` rows so the group members have
    somewhere to appear. Neither is sent on its own, so companions cost nothing to the budget.
    """
    from dataclasses import replace

    if query.group_by is None:
        return None
    spec = vocabulary.group_by
    if spec is not None and not spec.cross_response_stable:
        # The grouped response is formed from a deeper candidate pool than ``limit * group_size``
        # ungrouped rows on some backends (Qdrant), so comparing it with the ungrouped page would
        # be a relation the backend never promised.
        return None
    if query.offset is not None:
        window = query.offset + query.limit
        bound = window_bound(vocabulary, query)
        if bound is None and _exact(query):
            # An exact search has no ordering ambiguity, so the probe budget is a safe window
            # bound even when the backend publishes no server-side offset limit (Qdrant).
            bound = vocabulary.offset_budget()
        if bound is None or window > bound:
            return None
        return replace(query, offset=None, limit=window, query_id=query.query_id)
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
        query_id=query.query_id,
    )


def hybrid_companions_for(query: QuerySpec, metrics: dict[str, str] | None = None) -> tuple[QuerySpec, ...]:
    """Replay every sub-request of a hybrid query as a plain search, or ``()`` when impossible.

    A text sub-request cannot be replayed on the search endpoint (measured: 1100), so any text
    sub makes the whole tuple empty and the hybrid cross-checks stay silent. The metric comes
    from the caller's per-field map, since each sub is answered by its own index's metric.
    """
    from dataclasses import replace

    if query.kind is not QueryKind.HYBRID:
        return ()
    metrics = metrics or {}
    companions: list[QuerySpec] = []
    for sub_request in query.sub_requests:
        if not isinstance(sub_request.data, list):
            return ()
        companions.append(
            replace(
                query,
                kind=QueryKind.VECTOR,
                vector_field=sub_request.anns_field,
                vector=list(sub_request.data),
                limit=sub_request.limit,
                metric=metrics.get(sub_request.anns_field, query.metric),
                filter=sub_request.filter,
                text=None,
                search_params=dict(sub_request.search_params),
                offset=None,
                extra_vectors=(),
                sub_requests=(),
                rerank=None,
                query_id=query.query_id,
            )
        )
    return tuple(companions)


def _comparable_rows(obs: Observation) -> list[Any]:
    """What two responses to the same query must agree on, in an order-stable form.

    A search answer has ids in a deterministic ranking, so the ids in order are the strongest
    comparison. A query/aggregation answer may be re-ordered by the server (group order is not
    promised without an explicit ordering), so its rows are compared as a sorted multiset.
    """
    id_field = obs.vocabulary.id_field
    if obs.query.kind in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR) and all(
        id_field in row for row in obs.rows
    ):
        return [row.get(id_field) for row in obs.rows]
    return sorted(json.dumps(row, sort_keys=True, default=str) for row in obs.rows)


def check_template_equivalence(template: Observation, literal: Observation) -> list[Violation]:
    """A filter sent as ``exprParams`` values returns the same rows as its inline spelling.

    Measured on 3.0.3 (``scripts/probe_milvus_expr_params.py``): comparison, ``in``/``not in`` and
    ``like`` templates all returned the literal request's rows. That equivalence is the family's
    strongest check -- it needs no profile and no expected result, only that both requests be the
    same query in two renderings.
    """
    actual = _comparable_rows(template)
    expected = _comparable_rows(literal)
    if actual == expected:
        return []
    return [
        Violation(
            CHECK_TEMPLATE,
            f"template returned {len(actual)} rows, the literal request {len(expected)}; "
            f"first difference: {actual[:6]} vs {expected[:6]}",
        )
    ]


def query_group_companion_for(query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY) -> QuerySpec | None:
    """The second request that makes a paged *aggregated* query checkable, if one is available.

    Measured on 3.0.3: ``offset`` on a grouped query skips whole groups, so the paged group
    sequence must be the same window of the unpaginated sequence. Without an explicit ordering the
    server's group order need not be stable across two different limits, so only an ordered query
    gets a companion -- silence rather than a guess.
    """
    from dataclasses import replace

    if query.kind is not QueryKind.QUERY or not query.group_by_fields:
        return None
    if query.offset is None or query.limit <= 0 or not query.order_by:
        return None
    window = query.offset + query.limit
    bound = window_bound(vocabulary, query)
    if bound is None or window > bound:
        return None
    return replace(query, offset=None, limit=window, query_id=query.query_id)


def check_query_window(paged: Observation, unpaged: Observation) -> list[Violation]:
    """A paged grouped query equals the same *group* window of the unpaginated grouped order."""
    query = paged.query
    if query.kind is not QueryKind.QUERY or not query.group_by_fields or query.offset is None:
        return []
    if unpaged.query.offset is not None:
        return []
    if unpaged.query.limit < query.offset + query.limit:
        return []
    paged_keys = _query_group_keys(paged)
    unpaged_keys = _query_group_keys(unpaged)
    if paged_keys is None or unpaged_keys is None:
        return []
    expected = unpaged_keys[query.offset : query.offset + len(paged_keys)]
    if paged_keys == expected:
        return []
    return [
        Violation(
            CHECK_QUERY_WINDOW,
            f"offset={query.offset} group keys {paged_keys[:6]} are not window {expected[:6]} of the unpaginated order",
        )
    ]


def companion_for(query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY) -> QuerySpec | None:
    """The second request that makes a cross-response check possible, if one is available.

    Returns the query with exactly one axis changed: a paged query is compared against the same
    query unpaginated with the window included, and an unpaged query against one row less. The
    companion is never sent on its own, so it is not charged to the run's query budget.

    A backend whose vocabulary declares no offset bound cannot express the widened page, so a paged
    query gets no companion there -- better than sending a request the backend is known to refuse.
    A query with ``limit = 0`` gets none either: its page is "everything that matches", so its
    length is not the requested limit and neither the prefix nor the window relation applies to it.
    """
    from dataclasses import replace

    if query.limit == 0:
        return None
    if query.kind is QueryKind.SEARCH_AGG:
        # A faceted search answers buckets, so neither the id-based prefix nor the window relation
        # is defined for it; ``aggregation_companion_for`` owns that family.
        return None
    if query.kind is QueryKind.QUERY and (query.group_by_fields or query.aggregations or query.order_by):
        # An aggregated/grouped/ordered query answers rows without ids, so the id-based prefix and
        # window relations do not apply; ``query_group_companion_for`` owns that family.
        return None
    if query.offset is not None:
        window = query.offset + query.limit
        bound = window_bound(vocabulary, query)
        if bound is None and _exact(query):
            # An exact search has no ordering ambiguity, so the probe budget is a safe window
            # bound even when the backend publishes no server-side offset limit (Qdrant).
            bound = vocabulary.offset_budget()
        if bound is None or window > bound:
            return None
        return replace(query, offset=None, limit=window, query_id=query.query_id)
    if query.limit >= 2:
        return replace(query, limit=query.limit - 1)
    return None


def filter_equivalence_companion_for(
    query: QuerySpec,
    expression: FilterExpression | None,
    vocabulary: Vocabulary = NEUTRAL_VOCABULARY,
) -> QuerySpec | None:
    """A scalar-query request carrying one exact filter, for expression equivalence.

    Both the original tree and its semantics-preserving rewrite are sent here, so the comparison
    runs on the deterministic scalar-query endpoint rather than on approximate ANN results. The
    query may originate from any family; only the filter is retained.
    """
    if expression is None or query.negative is not None or query.text_predicate is not None:
        return None
    if constant_truth(expression) is not None:
        return None
    if not _all_rows_expressible(vocabulary):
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
        filter=expression,
        filter_template=None,
        equivalent_filter=None,
        sub_requests=(),
        rerank=None,
        search_aggregation=None,
        text=None,
        text_field=None,
        text_predicate=None,
        analyzer_texts=(),
        analyzer_field=None,
        analyzer_params=None,
        output_fields=(vocabulary.id_field,),
        search_params={},
    )


def check_filter_equivalence(original: Observation, variant: Observation) -> list[Violation]:
    """Two syntactically different but equivalent filters must select the same ids."""
    if isinstance(original.query.filter, RawFilter) or isinstance(variant.query.filter, RawFilter):
        return []
    if _all_rows_truncated(original) or _all_rows_truncated(variant):
        return []
    id_field = original.vocabulary.id_field
    if not id_field:
        return []
    left = {row.get(id_field) for row in original.rows if isinstance(row.get(id_field), int)}
    right = {row.get(id_field) for row in variant.rows if isinstance(row.get(id_field), int)}
    if left == right:
        return []
    missing = sorted(left - right)
    extra = sorted(right - left)
    return [
        Violation(
            CHECK_FILTER_EQUIVALENCE,
            f"equivalent filters selected different ids: "
            f"original={len(left)} rewrite={len(right)} "
            f"first_missing={missing[:1]} first_extra={extra[:1]}",
        )
    ]


def query_filter_companion_for(
    query: QuerySpec, vocabulary: Vocabulary = NEUTRAL_VOCABULARY
) -> QuerySpec | None:
    """The scalar-query twin of a filtered vector search, or ``None`` when it is not expressible.

    A filtered vector search must return a subset of the rows the filter itself selects. The
    companion asks the query endpoint for every matching primary key with ``limit = 0`` (the
    documented "everything" form), which gives the cross-endpoint check a reference set without
    fetching vectors. A constant-true filter is skipped because that query shape degenerates into
    the measured unbounded-scan rejection; a negative probe is skipped because its expected refusal
    is already classified.
    """
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return None
    if query.filter is None or constant_truth(query.filter) is True:
        return None
    if query.negative is not None:
        return None
    if not _all_rows_expressible(vocabulary):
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
        output_fields=(vocabulary.id_field,),
        search_params={},
        text=None,
        text_field=None,
        selectivity=None,
    )


def check_search_query_subset(search: Observation, query: Observation) -> list[Violation]:
    """Every id a filtered search returned must be a row the same filter selects.

    This is the cross-endpoint relation between the vector search path and the scalar query path:
    the search may return fewer rows (its ``limit``/``offset``), but it may never invent an id or
    return an id the filter excludes. A search block that is empty is compatible with any query
    result; a non-empty block against an empty query result is the strongest mismatch.
    """
    if search.query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return []
    if query.query.kind is not QueryKind.QUERY:
        return []
    if _all_rows_truncated(query):
        return []
    id_field = search.vocabulary.id_field
    if not id_field:
        return []
    if not any(id_field in row for row in search.rows):
        return []
    query_ids = {row.get(id_field) for row in query.rows}
    blocks = _groups(search)
    if blocks is None:
        blocks = [search.rows]
    violations: list[Violation] = []
    for index, block in enumerate(blocks):
        ids = [row.get(id_field) for row in block]
        missing = [value for value in ids if value not in query_ids]
        if missing:
            label = f"group {index}: " if len(blocks) > 1 else ""
            violations.append(
                Violation(
                    CHECK_SEARCH_QUERY,
                    f"{label}search returned ids {missing[:6]} that the same filter's query did not select",
                )
            )
    return violations


def check_filter_recall(search: Observation, query: Observation) -> list[Violation]:
    """An exact filtered search must return every matching id when the page covers them.

    ``check_search_query_subset`` only catches invented ids. This check catches the other half:
    a filtered search with ``exact=true`` and a limit at least as large as the filter's matching
    population must return every id the scalar query reports. Approximate searches are skipped
    because their recall is not a contract.
    """
    if search.query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return []
    if query.query.kind is not QueryKind.QUERY:
        return []
    if search.query.filter is None or query.query.filter is None:
        return []
    if search.query.offset is not None or query.query.offset is not None:
        return []
    if search.query.limit <= 0 or search.query.nq() != 1:
        return []
    if search.query.search_params.get("exact") is not True:
        return []
    if _all_rows_truncated(query):
        return []
    if len(query.rows) > search.query.limit:
        # The search page is narrower than the matching population; missing ids are expected.
        return []
    id_field = search.vocabulary.id_field
    if not id_field:
        return []
    actual = {row.get(id_field) for row in search.rows}
    expected = {row.get(id_field) for row in query.rows}
    missing = sorted(expected - actual, key=repr)
    if not missing:
        return []
    return [
        Violation(
            CHECK_FILTER_RECALL,
            f"exact filtered search missed {len(missing)} matching id(s), first: {missing[:6]}",
        )
    ]
