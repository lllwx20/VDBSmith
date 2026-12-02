"""Selectivity-band probes for the random phase.

A filter that matches the wrong number of rows is a different experiment from a filter that
matches a random value. Pushdown, range pruning, faceted aggregation and grouping all have
boundary behaviour at 0 rows, 1 row, a small slice, half the collection and every row. The normal
filter drawer samples values that exist, which rarely lands on those boundaries; this module
replaces the filter with a predicate built from the profiled per-value counts.

The bands are deliberately coarse. ``zero`` is an empty ``in`` list (measured: code 0, no rows);
``one`` is an exact value whose observed count is one; ``small``/``half`` use a range for ordered
fields and a small ``in`` list for low-cardinality fields; ``all`` is ``is not null`` (or the full
value set when it is small). A band that cannot be built for any profiled field returns ``None``
and leaves the query unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .adapters.base import Vocabulary
from .models import Filter, InSet, IsNull, Phase, QueryKind, QuerySpec
from .state import ColumnProfile, StateProfile

#: Coarse bands, in the order a run should exercise them. The names are part of the archive.
SELECTIVITY_BANDS: tuple[str, ...] = ("zero", "one", "small", "half", "all")

#: Above this many distinct values an ``in`` list would be a payload rather than a predicate; the
#: ordered fields switch to a range, and a high-cardinality string field is skipped.
MAX_IN_VALUES = 32


def _rows(profile: ColumnProfile) -> list[tuple[Any, int]]:
    return sorted(profile.counts.items(), key=lambda item: item[0])


def _target_rows(profile: ColumnProfile, fraction: float) -> int:
    return max(1, int(round(sum(profile.counts.values()) * fraction)))


def _in_set(profile: ColumnProfile, fraction: float) -> InSet | None:
    """An ``in`` list covering roughly ``fraction`` of the observed rows, when small enough."""
    if len(profile.counts) > MAX_IN_VALUES:
        return None
    chosen: list[Any] = []
    seen = 0
    target = _target_rows(profile, fraction)
    for value, count in _rows(profile):
        chosen.append(value)
        seen += count
        if seen >= target:
            break
    return InSet(profile.field, tuple(chosen)) if chosen else None


def _zero(profile: ColumnProfile) -> Filter | InSet:
    # Measured on v3.0.3: an empty in-list is accepted by query and search and returns no rows.
    return InSet(profile.field, ())


def _one(profile: ColumnProfile) -> Filter | InSet:
    singles = [value for value, count in profile.counts.items() if count == 1]
    if singles:
        return Filter(profile.field, "==", singles[0])
    value, _ = min(profile.counts.items(), key=lambda item: item[1])
    return Filter(profile.field, "==", value)


def _all(profile: ColumnProfile, field_type: str) -> Filter | InSet | IsNull:
    if len(profile.counts) <= MAX_IN_VALUES:
        return InSet(profile.field, tuple(profile.counts))
    if field_type == "bool":
        return IsNull(profile.field, negated=True)
    return IsNull(profile.field, negated=True)


def _range_or_in(profile: ColumnProfile, field_type: str, fraction: float):
    in_set = _in_set(profile, fraction)
    if in_set is not None:
        return in_set
    if field_type not in ("int", "float"):
        return None
    target = _target_rows(profile, fraction)
    seen = 0
    threshold = None
    for value, count in _rows(profile):
        threshold = value
        seen += count
        if seen >= target:
            break
    return Filter(profile.field, "<=", threshold) if threshold is not None else None


def _selectivity_case(name: str, profile: ColumnProfile, field_type: str):
    if name == "zero":
        return _zero(profile)
    if name == "one":
        return _one(profile)
    if name == "small":
        return _range_or_in(profile, field_type, 0.10)
    if name == "half":
        return _range_or_in(profile, field_type, 0.50)
    if name == "all":
        return _all(profile, field_type)
    return None


def apply_random_selectivity(
    query: QuerySpec,
    state: StateProfile,
    vocabulary: Vocabulary,
    rng: Any,
    rate: float,
    weight: float = 1.0,
) -> QuerySpec | None:
    """Replace the filter with one predicate from a coarse selectivity band.

    Only the random phase and row/filter-bearing families are eligible. ``rate = 0`` returns before
    any RNG draw. A query with no profiled scalar field, or a high-cardinality string field for the
    small/half bands, stays unchanged (the draw is consumed, as with the negative probes).
    """
    if rate <= 0 or query.phase is not Phase.RANDOM:
        return None
    if query.kind in (QueryKind.ANALYZER, QueryKind.HYBRID):
        return None
    if not state.scalar_fields:
        return None
    if rng.random() >= rate * weight:
        return None

    profiles = [
        state.columns[name]
        for name, field_type in state.scalar_fields.items()
        if name in state.columns and state.columns[name].counts
    ]
    rng.shuffle(profiles)
    for profile in profiles:
        field_type = state.scalar_fields[profile.field]
        bands = list(SELECTIVITY_BANDS)
        rng.shuffle(bands)
        for band in bands:
            if band == "zero" and not vocabulary.supports_empty_in:
                # An empty in-list is Milvus's measured match-nothing form; a backend without one
                # would either reject the filter or need a different sentinel that has not been
                # measured. Skip the band rather than turn the probe into a serialization error.
                continue
            predicate = _selectivity_case(band, profile, field_type)
            if predicate is None:
                continue
            kind = QueryKind.FILTERED_VECTOR if query.kind is QueryKind.VECTOR else query.kind
            return replace(
                query,
                kind=kind,
                filter=predicate,
                filter_template=None,
                selectivity=band,
            )
    return None
