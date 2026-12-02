"""Structure-aware negative probes for the random phase.

The ordinary generator aims at queries the backend accepts. That is the wrong bias for finding
parser/planner bugs: most of those live one step away from a valid request. A negative probe takes
a *valid* generated query and changes exactly one thing the server should reject (a top-k of zero,
a group size above the measured bound, a reversed range pair, an unknown filter field, a malformed
analyzer config, ...), while keeping every other field valid so the request still reaches the
backend instead of being refused by the adapter.

Each probe carries the response codes that are a legitimate refusal. The engine then turns three
outcomes into findings:

* a code outside that set -- a crash, a 2042 where a validation error was expected, a generic 500;
* ``code 0`` -- the invalid request was accepted;
* an adapter error -- the probe was not serializable, which is a generator bug, not a finding.

Measured code sets come from the probes in ``scripts/``; a case whose expected set is not known yet
is deliberately not added here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

from .adapters.base import Vocabulary
from .models import (
    Filter,
    Phase,
    QueryKind,
    QuerySpec,
)
from .state import StateProfile

#: Codes that mean "the backend refused the request as malformed". A code outside the case's set
#: is a finding; every set here was measured on Milvus 3.0.3.
PARAMETER_INVALID = (1100,)
TYPE_OR_VALUE_INVALID = (1100, 1801)
FIELD_INVALID = (1100, 1700)


@dataclass(frozen=True)
class NegativeCase:
    """One single-axis invalid mutation and the refusal it is allowed to produce.

    ``expected_codes`` is the body-level code convention (Milvus), ``expected_status`` the
    HTTP-level convention (Qdrant), and ``expected_message`` an optional substring that
    distinguishes cases whose code is too coarse. A case may use one or both; at least one must
    be declared, otherwise the case has no measurable expected refusal.
    """

    name: str
    expected_codes: tuple[int, ...]
    apply: Callable[[QuerySpec, StateProfile, Vocabulary], QuerySpec | None]
    expected_status: tuple[int, ...] = ()
    expected_message: str | None = None


def _first_scalar(state: StateProfile, kind: str | None = None) -> str | None:
    for name, field_type in state.scalar_fields.items():
        if kind is None or field_type == kind:
            return name
    return None


def _topk_zero(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR, QueryKind.FTS):
        return None
    return replace(query, limit=0)


def _topk_over(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (
        QueryKind.VECTOR,
        QueryKind.FILTERED_VECTOR,
        QueryKind.QUERY,
        QueryKind.FTS,
    ):
        return None
    if query.kind is QueryKind.QUERY and (
        query.order_by or query.aggregations or query.group_by_fields
    ):
        # The adapter refuses pagination on a count(*) aggregate / ordered scalar query before it
        # is sent, so the probe would never reach the server.
        return None
    return replace(query, limit=16385)


def _topk_negative(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (
        QueryKind.VECTOR,
        QueryKind.FILTERED_VECTOR,
        QueryKind.QUERY,
        QueryKind.FTS,
    ):
        return None
    if query.kind is QueryKind.QUERY and (
        query.order_by or query.aggregations or query.group_by_fields
    ):
        # The adapter refuses a non-positive limit on an ordered/aggregated scalar query before it
        # is sent (measured 1100), so this probe would be a serialization error, not a server test.
        return None
    return replace(query, limit=-1)


def _offset_overflow(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (
        QueryKind.VECTOR,
        QueryKind.FILTERED_VECTOR,
        QueryKind.QUERY,
        QueryKind.FTS,
    ):
        return None
    if query.kind is QueryKind.QUERY and (
        query.order_by or query.aggregations or query.group_by_fields
    ):
        return None
    limit = query.limit if 1 <= query.limit <= 100 else 5
    return replace(query, limit=limit, offset=16385 - limit)


def _group_size_zero(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return None
    field = _first_scalar(state)
    if field is None:
        return None
    return replace(
        query,
        group_by=field,
        group_size=0,
        strict_group_size=True,
        order_by=(),
        offset=None,
    )


def _group_size_over(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return None
    spec = vocabulary.group_by
    if spec is None or spec.group_size_max is None or not state.scalar_fields:
        return None
    return replace(
        query,
        group_by=next(iter(state.scalar_fields)),
        group_size=spec.group_size_max + 1,
        strict_group_size=True,
        order_by=(),
        offset=None,
    )


def _group_with_range(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return None
    range_spec = vocabulary.range_search
    if range_spec is None or not state.scalar_fields:
        return None
    params = dict(query.search_params)
    params[range_spec.lower] = 1.0
    params[range_spec.upper] = 2.0
    return replace(
        query,
        group_by=next(iter(state.scalar_fields)),
        group_size=1,
        strict_group_size=True,
        order_by=(),
        offset=None,
        search_params=params,
    )


def _filter_type_mismatch(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (
        QueryKind.VECTOR,
        QueryKind.FILTERED_VECTOR,
        QueryKind.QUERY,
        QueryKind.FTS,
        QueryKind.SEARCH_AGG,
    ):
        return None
    field = _first_scalar(state, "int")
    if field is None:
        return None
    return replace(query, filter=Filter(field, "==", "not-an-int"), filter_template=None)


def _unknown_filter_field(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (
        QueryKind.VECTOR,
        QueryKind.FILTERED_VECTOR,
        QueryKind.QUERY,
        QueryKind.FTS,
        QueryKind.SEARCH_AGG,
    ):
        return None
    return replace(query, filter=Filter("__no_such_field__", "==", 1), filter_template=None)


def _range_reversed(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind not in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
        return None
    range_spec = vocabulary.range_search
    if range_spec is None:
        return None
    if query.filter is not None or query.text_predicate is not None:
        # A selective/empty predicate can short-circuit range validation: measured on 3.0.3,
        # `radius=10, range_filter=1` returns 2042 with a non-empty filter but code 0 when the
        # filter selects zero rows. Keep this probe on an unfiltered search so it tests the
        # parameter validator rather than the empty-candidate shortcut.
        return None
    params = dict(query.search_params)
    params[range_spec.lower] = 10.0
    params[range_spec.upper] = 1.0
    return replace(query, search_params=params)


def _analyzer_bad_json(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind is not QueryKind.ANALYZER:
        return None
    return replace(query, analyzer_field=None, analyzer_params='{"type":')


def _analyzer_unknown_field(query: QuerySpec, state: StateProfile, vocabulary: Vocabulary) -> QuerySpec | None:
    if query.kind is not QueryKind.ANALYZER:
        return None
    return replace(query, analyzer_field="__no_such_field__", analyzer_params=None)


NEGATIVE_CASES: tuple[NegativeCase, ...] = (
    NegativeCase("topk_zero", PARAMETER_INVALID, _topk_zero),
    NegativeCase("topk_over", PARAMETER_INVALID, _topk_over),
    NegativeCase("topk_negative", PARAMETER_INVALID, _topk_negative),
    NegativeCase("offset_overflow", PARAMETER_INVALID, _offset_overflow),
    NegativeCase("group_size_zero", PARAMETER_INVALID, _group_size_zero),
    NegativeCase("group_size_over", PARAMETER_INVALID, _group_size_over),
    NegativeCase("group_with_range", PARAMETER_INVALID, _group_with_range),
    NegativeCase("filter_type_mismatch", TYPE_OR_VALUE_INVALID, _filter_type_mismatch),
    NegativeCase("unknown_filter_field", FIELD_INVALID, _unknown_filter_field),
    NegativeCase("range_reversed", (1100, 2042), _range_reversed),
    NegativeCase("analyzer_bad_json", (2024, 1100), _analyzer_bad_json),
    NegativeCase("analyzer_unknown_field", FIELD_INVALID, _analyzer_unknown_field),
)


def apply_random_negative(
    query: QuerySpec,
    state: StateProfile,
    vocabulary: Vocabulary,
    rng: Any,
    rate: float,
    weight: float = 1.0,
) -> QuerySpec | None:
    """Return one invalid variant of ``query``, or ``None`` when this query is not a probe.

    The rate is checked before any RNG value is drawn, so ``rate = 0`` consumes nothing. Cases are
    shuffled so the applicable subset is not always drawn in declaration order; a query with no
    applicable case stays valid (the draw happened, but the query is unchanged).
    """
    if rate <= 0 or query.phase is not Phase.RANDOM or query.negative is not None:
        return None
    if not vocabulary.supports_negative_probes:
        # These cases carry Milvus's measured refusal codes/grammar. A backend whose validator
        # accepts an unknown field or a large top-k would report ``unexpected_acceptance`` for a
        # perfectly valid request, so a backend without its own measured case table opts out.
        return None
    if rng.random() >= rate * weight:
        return None
    cases = list(vocabulary.negative_cases) if vocabulary.negative_cases is not None else list(NEGATIVE_CASES)
    rng.shuffle(cases)
    for case in cases:
        mutated = case.apply(query, state, vocabulary)
        if mutated is not None:
            return replace(
                mutated,
                negative=case.name,
                expected_codes=case.expected_codes,
                expected_status=case.expected_status,
                expected_message=case.expected_message,
            )
    return None
