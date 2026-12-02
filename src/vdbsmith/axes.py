"""Value sampling axes.

The generator used to spread its value pools across ``_one()`` and ``mutate()``, so a
single value domain was defined in two places and drifted. Each axis is now the single
owner of one value domain: it knows how to *draw* a value and how to *move away* from a
current value.

Two contracts matter:

* **Draw order is data.** ``QueryAxes.axes`` is an ordered tuple and ``QueryAxes.sample``
  sequences it explicitly, so the random stream stays byte-identical to the pre-refactor
  generator. Reordering the axes changes every generated sequence, which is why the order
  is declared here instead of being implied by code layout.
* **Draw counts are part of the same contract.** ``sample`` consumes a fixed number of RNG
  values per axis, while ``mutate`` may redraw -- the vector axis redraws its coordinate and
  the filter axis redraws its triple until the value actually changes, exactly as the
  original generator did. Because that behavior is preserved, a mutated query is not
  guaranteed to differ from its parent in every branch; ``QueryGenerator.mutate`` documents
  the precise guarantee.

This module depends only on the data model and the state profile: it deals in plain
values and plain dicts of field names to field types, never in ``QuerySpec`` itself.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

from .adapters.base import NEUTRAL_VOCABULARY, Vocabulary
from .models import Filter, QueryKind
from .state import StateProfile

# Integer limits offered in the valid phase: every value is a plausible top-k.
VALID_LIMITS: tuple[int, ...] = (1, 5, 10, 20)
# Upper bound used by the boundary phase, including for very small collections.
BOUNDARY_MAX_LIMIT = 10000


def invalid_limits(vocabulary: Vocabulary = NEUTRAL_VOCABULARY) -> tuple[int, ...]:
    """Limits the ``invalid`` phase draws to exercise the validator, for this backend.

    A rejected top-k executes no search, so it lives in the deterministic phase rather than in the
    random one, and the values come from the backend's own vocabulary: the deliberately rejected
    ones it names, plus one past its accepted ceiling when it declares one.
    """
    over_bound = vocabulary.over_bound_limit()
    values = list(vocabulary.invalid_limits)
    if over_bound is not None and over_bound not in values:
        values.append(over_bound)
    return tuple(values)


# A sampled field is either a vector field (name + dimension) or a scalar field
# (name + declared type).
FieldType = tuple[str, Any]


@dataclass(frozen=True)
class QueryContext:
    """Per-query state shared by the axes.

    ``supports_filter`` and ``scalar_fields`` are passed in explicitly rather than read
    from ``StateProfile`` so the capability decision stays with the caller. ``vector_field``
    is filled in while sampling, once the vector field axis has run, and ``vocabulary`` carries
    the backend's value domains (its rejected limits, for instance) so no axis has to know which
    backend it is generating for.
    """

    kind: QueryKind
    supports_filter: bool
    scalar_fields: dict[str, str]
    vector_field: FieldType | None = None
    vocabulary: Vocabulary = NEUTRAL_VOCABULARY


@runtime_checkable
class Axis(Protocol):
    """One value domain.

    ``sample`` draws a fresh value for an assembled query. ``mutate`` produces a
    replacement for an existing value; each implementation documents whether it guarantees
    a different value or merely draws from the same domain.
    """

    name: str
    mutable: bool

    def sample(self, rng: random.Random, state: StateProfile, phase: Any, context: QueryContext) -> Any: ...

    def mutate(
        self,
        rng: random.Random,
        state: StateProfile,
        phase: Any,
        context: QueryContext,
        current: Any,
    ) -> Any: ...


class LimitAxis:
    """Top-k value domain.

    Compatibility note: the pre-refactor generator always drew a valid-phase limit while
    assembling the query, then overwrote it in the boundary and invalid phases. The first
    draw is invisible in the output but consumes a random value, and it happens *after* the
    filter and text draws because the override lives in a later branch. The generator
    therefore calls :meth:`initial`, then :meth:`override` if the phase has one, instead of
    a single :meth:`sample`. Once the byte-for-byte stream stops mattering (see
    ``scripts/_baseline_fingerprint.py``) this split can collapse into :meth:`override`.
    """

    name = "limit"
    mutable = True

    def candidates(self, state: StateProfile, phase: Any, context: QueryContext | None = None) -> tuple[int, ...]:
        phase_value = _phase(phase)
        if phase_value == "boundary":
            return (1, max(1, state.row_count), BOUNDARY_MAX_LIMIT)
        if phase_value == "invalid":
            # Deliberately violates one field while the rest of the shape stays valid; which
            # limits violate this backend is the backend's own declaration.
            vocabulary = context.vocabulary if context is not None else NEUTRAL_VOCABULARY
            return invalid_limits(vocabulary)
        return VALID_LIMITS

    def initial(self, rng, state, phase, context) -> int:
        """The value drawn while assembling the query, which non-valid phases overwrite."""
        return rng.choice(VALID_LIMITS)

    def override(self, rng, state, phase, context) -> int:
        """The boundary or invalid phase value that replaces the initial one."""
        return rng.choice(self.candidates(state, phase, context))

    def sample(self, rng, state, phase, context) -> int:
        """Single-draw view of this axis, for protocol conformance and standalone use.

        ``QueryAxes`` does not call this: it sequences :meth:`initial` and :meth:`override`
        itself so the limit values land in the exact positions the stream requires.
        """
        if _phase(phase) == "valid":
            return self.initial(rng, state, phase, context)
        self.initial(rng, state, phase, context)
        return self.override(rng, state, phase, context)

    def mutate(self, rng, state, phase, context, current) -> int:
        # The parent's limit is excluded from the pool before the draw, which both keeps the
        # draw count at one and guarantees the value changes. Compatibility note: the
        # original built this pool as [0, 1, 10000, -1] with the parent value removed, so the
        # surviving order is what the stream depends on.
        candidates = (1, 5, 10, 20) if _phase(phase) == "valid" else (0, 1, BOUNDARY_MAX_LIMIT, -1)
        remaining = tuple(value for value in candidates if value != current)
        return rng.choice(remaining or candidates)


class VectorFieldAxis:
    """Which vector field a query targets, and therefore its dimension.

    Not mutated on its own: switching the targeted field would also have to resize the
    vector, which is the ``vector`` axis's job.
    """

    name = "vector_field"
    mutable = False

    def sample(self, rng, state, phase, context) -> FieldType:
        return rng.choice(list(state.vector_fields.items()))

    def mutate(self, rng, state, phase, context, current) -> FieldType:
        raise NotImplementedError("vector_field is not an independently mutable axis")


class VectorAxis:
    """The query vector itself, sized by the vector field chosen just before it."""

    name = "vector"
    mutable = True

    def sample(self, rng, state, phase, context) -> list[float]:
        if context.vector_field is None:
            raise ValueError("the vector axis requires the vector field to be sampled first")
        _, dimension = context.vector_field
        return [rng.uniform(-1.0, 1.0) for _ in range(dimension)]

    def mutate(self, rng, state, phase, context, current) -> list[float]:
        # Redraws until the chosen coordinate changes, matching the original generator's
        # retry loop. The draw count is therefore variable, not fixed.
        vector = list(current)
        index = rng.randrange(len(vector))
        replacement = rng.uniform(-1.0, 1.0)
        while replacement == vector[index]:
            replacement = rng.uniform(-1.0, 1.0)
        vector[index] = replacement
        return vector


class FilterAxis:
    """Scalar filter domain: which field, which operator, which literal.

    Draw counts are per declared field type and deliberately asymmetric, because the
    pre-refactor generator was: the operator is drawn only for ``int`` fields and is the
    literal ``eq`` for ``bool`` and ``string``. Drawing an operator unconditionally would
    consume one extra random value per filtered query and shift the whole stream.

    The sample result is a ``(filter, field_type)`` pair: the field's declared type travels
    with the value so the mutation path can redraw within the same type domain without
    re-deriving it.
    """

    name = "filter"
    mutable = True

    OPERATORS: dict[str, tuple[str, ...]] = {
        "int": ("eq", "gt", "lt"),
        "bool": ("eq",),
        "string": ("eq",),
    }
    VALUES: dict[str, tuple[Any, ...]] = {
        "int": (0, 1, 10, 100),
        "bool": (True, False),
        "string": ("a", "book", ""),
    }

    def sample(self, rng, state, phase, context) -> tuple[Filter | None, str | None]:
        if not context.scalar_fields:
            return None, None
        # A scalar field whose declared type is unknown falls back to the string domain.
        field_name, field_type = rng.choice(list(context.scalar_fields.items()))
        if field_type not in self.VALUES:
            field_type = "string"
        if field_type == "int":
            # Value before operator: that is the order the original used for int fields.
            value = rng.choice(self.VALUES["int"])
            operator = rng.choice(self.OPERATORS["int"])
        else:
            # No operator draw: the original hard-coded "eq" for these types.
            operator = "eq"
            value = rng.choice(self.VALUES[field_type])
        return Filter(field_name, operator, value), field_type

    def mutate(self, rng, state, phase, context, current) -> Filter | None:
        """Draw a replacement filter for the mutated query.

        Like the original generator, this redraws the whole ``(field, operator, value)``
        triple until the result differs from the value being replaced. The iteration cap
        keeps a state whose only scalar field is the parent's own field -- where a redraw
        can never differ -- from spinning forever; the original would have looped there.
        """
        if not context.scalar_fields:
            return current
        for _ in range(64):
            field_name, _ = rng.choice(list(context.scalar_fields.items()))
            candidate = self._draw(rng, field_name, self.resolve_type(context.scalar_fields, field_name))
            if candidate != current:
                return candidate
        return current

    def _draw(self, rng, field_name: str, resolved_type: str) -> Filter:
        if resolved_type == "int":
            value = rng.choice(self.VALUES["int"])
            operator = rng.choice(self.OPERATORS["int"])
        else:
            operator = "eq"
            value = rng.choice(self.VALUES[resolved_type])
        return Filter(field_name, operator, value)

    @classmethod
    def resolve_type(cls, scalar_fields: dict[str, str], field_name: str | None) -> str:
        """Declared type of a filter field, defaulting to the string domain."""
        declared = scalar_fields.get(field_name or "", "")
        return declared if declared in cls.VALUES else "string"

    @classmethod
    def alternatives(cls, scalar_fields: dict[str, str]) -> list[Filter]:
        """Every filter the declared scalar fields can express, in a stable order."""
        return [
            Filter(field_name, operator, value)
            for field_name, field_type in scalar_fields.items()
            for operator in cls.OPERATORS.get(field_type, cls.OPERATORS["string"])
            for value in cls.VALUES.get(field_type, cls.VALUES["string"])
        ]


class MetricAxis:
    """Distance metric domain.

    Currently pinned to the metric configured for the target collection, because a metric
    the index was not built with is rejected instead of exercised. It is declared as an
    axis so widening it later needs no change to the generator.
    """

    name = "metric"
    mutable = False

    def sample(self, rng, state, phase, context) -> str:
        return state.metric

    def mutate(self, rng, state, phase, context, current) -> str:
        return state.metric


class TextAxis:
    """Natural-language component of a query.

    Compatibility note: the original generator drew this value for every query and then
    dropped it unless the kind was ``hybrid``, which the adapters reject today. The draw is
    therefore invisible in the output but consumes a random value, so the axis is kept to
    preserve the stream. It becomes genuinely useful once a hybrid serializer exists.
    """

    name = "text"
    mutable = False

    TEXTS: tuple[str, ...] = ("vector database", "search", "coverage")

    def sample(self, rng, state, phase, context) -> str:
        return rng.choice(self.TEXTS)

    def mutate(self, rng, state, phase, context, current) -> str:
        raise NotImplementedError("text is not an independently mutable axis")


# The draw order is part of the generator's contract: it fixes the random stream.
DEFAULT_AXES: tuple[Axis, ...] = (
    LimitAxis(),
    VectorFieldAxis(),
    VectorAxis(),
    FilterAxis(),
    TextAxis(),
)


class QueryAxes:
    """The ordered axis set a generator draws from."""

    def __init__(self, axes: tuple[Axis, ...] = DEFAULT_AXES):
        names = [axis.name for axis in axes]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate axis names: {names}")
        self.axes = axes

    def names(self) -> list[str]:
        return [axis.name for axis in self.axes]

    def by_name(self, name: str) -> Axis:
        for axis in self.axes:
            if axis.name == name:
                return axis
        raise KeyError(name)

    def mutable_names(self) -> list[str]:
        return [axis.name for axis in self.axes if axis.mutable]

    def sample(self, rng, state, phase, context: QueryContext) -> dict[str, Any]:
        """Draw every axis value and return the content fields of a query.

        The order below is the generator's compatibility contract, not a style choice: it
        reproduces the pre-refactor draw order. Callers must not assume the declared axis
        order equals the draw order -- this method sequences the axes itself, because the
        original evaluated the filter expression only after drawing the limit and the text.
        """
        changes: dict[str, Any] = {"kind": context.kind, "filter": None}
        limit_axis = self.by_name("limit")

        vector_field = self.by_name("vector_field").sample(rng, state, phase, context)
        context = replace(context, vector_field=vector_field)
        changes["vector_field"] = vector_field[0]
        changes["vector"] = self.by_name("vector").sample(rng, state, phase, context)
        changes["limit"] = limit_axis.initial(rng, state, phase, context)

        if context.supports_filter and (
            context.kind is QueryKind.FILTERED_VECTOR or _phase(phase) != "valid"
        ):
            filter_value, _ = self.by_name("filter").sample(rng, state, phase, context)
            changes["filter"] = filter_value

        text_axis = self.by_name("text") if "text" in self.names() else None
        if text_axis is not None:
            changes["text"] = text_axis.sample(rng, state, phase, context)

        if _phase(phase) != "valid":
            changes["limit"] = limit_axis.override(rng, state, phase, context)

        # Any further axis contributes a non-content value (for example the metric).
        for axis in self.axes:
            if axis.name in {"filter", "vector_field", "vector", "limit", "text"}:
                continue
            changes.setdefault(axis.name, axis.sample(rng, state, phase, context))
        return changes


def _phase(phase: Any) -> str:
    return getattr(phase, "value", phase)
