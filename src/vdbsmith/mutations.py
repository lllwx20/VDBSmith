"""Mutation rules derived from the old oracle companions.

Every rule answers one question: *given a query that was already answered by the target, what
other query can we ask that is still a legal request?*  The deltas come from the companion requests
the oracle used to construct (limit minus one, ungrouping, moving a filtered search to the scalar
query endpoint, and so on), but the rules no longer carry the oracle's comparison-only restrictions.

The registry owns three policies:

* **Applicability.**  A rule whose guard fails is simply not a candidate; a queue entry that no
  rule applies to falls back to fresh generation.
* **Determinism.**  Rule order is fixed, weighted choice comes from the caller's mutation RNG, and
  the normalisation hook (``QueryGenerator.finalize``) is deterministic.
* **Validity.**  A rule returns ``None`` when it cannot produce a legal request.  The engine also
  validates the serialized request before accepting a mutated query, so a rule that slips through
  is retried rather than counted as a fuzzer finding.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Callable

from . import transforms
from .adapters.base import NEUTRAL_VOCABULARY, Vocabulary
from .axes import FilterAxis, QueryContext
from .expression_algebra import choose_equivalent_filter, equivalent_filter_variants
from .expressions import constant_truth
from .models import Phase, QueryKind, QuerySpec, RawFilter
from .state import StateProfile

#: How many rules the registry tries before reporting that this parent cannot be mutated.
MAX_MUTATION_ATTEMPTS = 8


@dataclass(frozen=True)
class MutationContext:
    """Everything a rule may read about the backend, the data and the run."""

    vocabulary: Vocabulary = NEUTRAL_VOCABULARY
    state: StateProfile | None = None
    phase: Phase | None = None

    def metrics(self) -> dict[str, str]:
        return dict(self.state.vector_metrics) if self.state is not None else {}


@dataclass(frozen=True)
class Mutation:
    """A accepted mutation: the child query and the rule that produced it."""

    query: QuerySpec
    rule: str


@dataclass(frozen=True)
class MutationRule:
    """One named transformation with a cheap applicability guard."""

    name: str
    weight: float
    applies: Callable[[QuerySpec, MutationContext], bool]
    apply: Callable[[QuerySpec, MutationContext, random.Random], QuerySpec | None]


def _filter_rewrite_applies(query: QuerySpec, context: MutationContext) -> bool:
    if query.filter is None or isinstance(query.filter, RawFilter):
        return False
    if query.negative is not None or constant_truth(query.filter) is not None:
        return False
    return bool(equivalent_filter_variants(query.filter))


def _filter_rewrite(query: QuerySpec, context: MutationContext, rng: random.Random) -> QuerySpec | None:
    variant = choose_equivalent_filter(query.filter, rng)
    if variant is None or repr(variant) == repr(query.filter):
        return None
    return transforms.replace_filter(query, variant)


def _has_dense_sub(query: QuerySpec, context: MutationContext) -> bool:
    return query.kind is QueryKind.HYBRID and any(
        isinstance(sub.data, list) for sub in query.sub_requests
    )


def _hybrid_collapse(query: QuerySpec, context: MutationContext, rng: random.Random) -> QuerySpec | None:
    indexes = [
        index for index, sub in enumerate(query.sub_requests) if isinstance(sub.data, list)
    ]
    if not indexes:
        return None
    return transforms.hybrid_sub_to_search(query, rng.choice(indexes), context.metrics())


def _filter_redraw_applies(query: QuerySpec, context: MutationContext) -> bool:
    return (
        context.state is not None
        and bool(context.state.scalar_fields)
        and query.filter is not None
        and not isinstance(query.filter, RawFilter)
        and query.negative is None
    )


def _filter_redraw(query: QuerySpec, context: MutationContext, rng: random.Random) -> QuerySpec | None:
    assert context.state is not None
    axis = FilterAxis()
    axis_context = QueryContext(
        kind=query.kind,
        supports_filter=True,
        scalar_fields=dict(context.state.scalar_fields),
        vocabulary=context.vocabulary,
    )
    draw = axis.mutate(rng, context.state, context.phase or query.phase, axis_context, query.filter)
    if draw is None or draw == query.filter:
        return None
    return transforms.replace_filter(query, draw)


def _vector_perturb_applies(query: QuerySpec, context: MutationContext) -> bool:
    return query.kind in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR) and bool(query.vector)


def _vector_perturb(query: QuerySpec, context: MutationContext, rng: random.Random) -> QuerySpec | None:
    if not query.vector:
        return None
    vector = list(query.vector)
    index = rng.randrange(len(vector))
    replacement = rng.uniform(-1.0, 1.0)
    while replacement == vector[index]:
        replacement = rng.uniform(-1.0, 1.0)
    vector[index] = replacement
    return replace(query, vector=vector)


#: Rules in a stable order.  The weight only controls how often an *applicable* rule is chosen;
#: it never changes the set of legal requests.
DEFAULT_MUTATION_RULES: tuple[MutationRule, ...] = (
    MutationRule(
        "filter_rewrite",
        3.0,
        _filter_rewrite_applies,
        _filter_rewrite,
    ),
    MutationRule(
        "template_to_literal",
        2.0,
        lambda query, context: query.filter_template is not None,
        lambda query, context, rng: transforms.literalize_template(query),
    ),
    MutationRule(
        "limit_decrement",
        1.0,
        lambda query, context: transforms.limit_decrement(query) is not None,
        lambda query, context, rng: transforms.limit_decrement(query),
    ),
    MutationRule(
        "unpaginate",
        2.0,
        lambda query, context: transforms.unpaginate(query, context.vocabulary) is not None,
        lambda query, context, rng: transforms.unpaginate(query, context.vocabulary),
    ),
    MutationRule(
        "group_unpaginate",
        2.0,
        lambda query, context: transforms.group_unpaginate(query, context.vocabulary) is not None,
        lambda query, context, rng: transforms.group_unpaginate(query, context.vocabulary),
    ),
    MutationRule(
        "ungroup",
        2.0,
        lambda query, context: transforms.ungroup(query, context.vocabulary) is not None,
        lambda query, context, rng: transforms.ungroup(query, context.vocabulary),
    ),
    MutationRule(
        "query_group_unpaginate",
        2.0,
        lambda query, context: transforms.query_group_unpaginate(query, context.vocabulary)
        is not None,
        lambda query, context, rng: transforms.query_group_unpaginate(query, context.vocabulary),
    ),
    MutationRule(
        "search_to_query",
        3.0,
        lambda query, context: transforms.search_to_query(query, context.vocabulary) is not None,
        lambda query, context, rng: transforms.search_to_query(query, context.vocabulary),
    ),
    MutationRule(
        "hybrid_collapse",
        2.0,
        _has_dense_sub,
        _hybrid_collapse,
    ),
    MutationRule(
        "search_agg_to_query_agg",
        3.0,
        lambda query, context: transforms.search_agg_to_query_agg(
            query,
            context.vocabulary,
            context.state.scalar_fields if context.state is not None else None,
        )
        is not None,
        lambda query, context, rng: transforms.search_agg_to_query_agg(
            query,
            context.vocabulary,
            context.state.scalar_fields if context.state is not None else None,
        ),
    ),
    MutationRule(
        "analyzer_toggle_detail",
        1.0,
        lambda query, context: query.kind is QueryKind.ANALYZER
        and context.vocabulary.analyzer is not None
        and context.vocabulary.analyzer.supports_detail,
        lambda query, context, rng: transforms.toggle_analyzer_flag(query, "detail"),
    ),
    MutationRule(
        "analyzer_toggle_hash",
        1.0,
        lambda query, context: query.kind is QueryKind.ANALYZER
        and context.vocabulary.analyzer is not None
        and context.vocabulary.analyzer.supports_hash,
        lambda query, context, rng: transforms.toggle_analyzer_flag(query, "hash"),
    ),
    MutationRule(
        "fts_unpaginate",
        2.0,
        lambda query, context: transforms.fts_unpaginate(query) is not None,
        lambda query, context, rng: transforms.fts_unpaginate(query),
    ),
    MutationRule(
        "fts_to_text_match",
        2.0,
        lambda query, context: transforms.fts_to_text_match(query, context.vocabulary) is not None,
        lambda query, context, rng: transforms.fts_to_text_match(query, context.vocabulary),
    ),
    MutationRule(
        "vector_perturb",
        1.0,
        _vector_perturb_applies,
        _vector_perturb,
    ),
    MutationRule(
        "filter_redraw",
        1.0,
        _filter_redraw_applies,
        _filter_redraw,
    ),
)


class MutationRegistry:
    """Chooses and applies mutation rules, normalising the child through ``finalize``."""

    def __init__(
        self,
        rules: tuple[MutationRule, ...] = DEFAULT_MUTATION_RULES,
        finalize: Callable[[QuerySpec], QuerySpec] | None = None,
    ):
        names = [rule.name for rule in rules]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate mutation rule names: {names}")
        for rule in rules:
            if rule.weight <= 0:
                raise ValueError(f"mutation rule {rule.name!r} must have a positive weight")
        self.rules = tuple(rules)
        self.finalize = finalize or (lambda query: query)

    def applicable(self, query: QuerySpec, context: MutationContext) -> tuple[MutationRule, ...]:
        return tuple(rule for rule in self.rules if rule.applies(query, context))

    @staticmethod
    def _choose(rules: tuple[MutationRule, ...], rng: random.Random) -> MutationRule:
        total = sum(rule.weight for rule in rules)
        target = rng.random() * total
        for rule in rules:
            target -= rule.weight
            if target <= 0:
                return rule
        return rules[-1]

    def mutate(
        self,
        parent: QuerySpec,
        context: MutationContext,
        rng: random.Random,
        max_attempts: int = MAX_MUTATION_ATTEMPTS,
    ) -> Mutation | None:
        """Return one accepted mutation, or ``None`` when no rule produced a new legal query.

        A negative probe is never a mutation parent.  Its expected refusal is tied to the exact
        invalid shape (for example "hybrid search with ``rrf.k = 0``"); a mutation that changes
        that shape -- collapsing the hybrid, dropping the rerank, redrawing the limit -- would
        leave the ``negative``/``expected_status`` metadata claiming a refusal the request no
        longer deserves.  The probe is still recorded in the sent-query queue; it just stays a
        fresh-only probe.

        A failing rule is removed from the candidate set for this call, so a parent whose only
        applicable rule cannot build a request does not spin on it.
        """
        if parent.negative is not None:
            return None
        candidates = list(self.applicable(parent, context))
        attempts = min(max_attempts, len(candidates))
        for _ in range(attempts):
            if not candidates:
                return None
            rule = self._choose(tuple(candidates), rng)
            child = rule.apply(parent, context, rng)
            if child is None:
                candidates.remove(rule)
                continue
            child = replace(child, query_id="", parent_id=parent.query_id)
            child = self.finalize(child)
            if child.identity() == parent.identity():
                candidates.remove(rule)
                continue
            return Mutation(child, rule.name)
        return None
