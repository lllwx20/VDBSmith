"""Constraint-aware, reproducible query generation.

This module orchestrates; it does not own value domains. Every value a query can carry is
drawn from an :mod:`~vdbsmith.axes` axis, and the capability flags
(``supported_kinds`` / ``supports_filter``) decide which axes are in play.

The random stream is the generator's compatibility contract: ``tests/test_properties.py``
and the golden tests in ``tests/test_generator.py`` pin it, and the axis draw order is
declared in :data:`~vdbsmith.axes.DEFAULT_AXES` rather than being implied by code here.
"""

from __future__ import annotations

import random
import hashlib
import json
from dataclasses import replace
from collections.abc import Iterator

from .adapters.base import NEUTRAL_VOCABULARY, Vocabulary, bound_search_params
from .axes import Axis, QueryAxes, QueryContext
from .expressions import ALL_FILTER_FEATURES, constant_truth
from .expression_algebra import choose_equivalent_filter
from .models import FacetRequest, Filter, Phase, QueryKind, QuerySpec, TextPredicate
from .negatives import apply_random_negative
from .randomgen import (
    LifecycleDrawer,
    DIMENSION_FACET,
    DIMENSION_LIFECYCLE,
    LIFECYCLE_PREFIX,
    DEFAULT_SCALAR_QUERY_RATE,
    DIMENSION_NEGATIVE,
    DIMENSION_SELECTIVITY,
    DIMENSION_TEXT_MATCH,
    DIMENSIONS,
    RandomQueryDrawer,
    random_kind,
)
from .selectivity import apply_random_selectivity
from .state import StateProfile

# Axes a mutation may target, in the order the original generator offered them. The order
# is part of the compatibility contract: a draw selects a different branch otherwise.
# The generator picks one and delegates the "must differ" work to the axis.
MUTABLE_AXES: tuple[str, ...] = ("vector", "filter", "limit")


class QueryGenerator:
    def __init__(
        self,
        state: StateProfile,
        seed: int = 0,
        axes: QueryAxes | None = None,
        supported_kinds: tuple[QueryKind, ...] | None = None,
        supports_filter: bool | None = None,
        reversed_range_rate: float = 0.0,
        supports_batch: bool | None = None,
        filter_features: frozenset[str] | None = None,
        vocabulary: Vocabulary = NEUTRAL_VOCABULARY,
        scalar_query_rate: float = DEFAULT_SCALAR_QUERY_RATE,
        group_rate: float = 0.0,
        hybrid_rate: float = 0.0,
        query_agg_rate: float = 0.0,
        expr_param_rate: float = 0.0,
        search_agg_rate: float = 0.0,
        analyzer_rate: float = 0.0,
        fts_rate: float = 0.0,
        facet_rate: float = 0.0,
        facet_filter_rate: float = 0.5,
        facet_exact_rate: float = 1.0,
        negative_rate: float = 0.0,
        selectivity_rate: float = 0.0,
        text_match_rate: float = 0.0,
        expr_equiv_rate: float = 0.0,
        literal_chaos_rate: float = 0.0,
        search_chaos_rate: float = 0.0,
        json_array_rate: float = 0.0,
    lifecycle_rate: float = 0.0,
    ):
        state.validate()
        if not 0.0 <= reversed_range_rate <= 1.0:
            raise ValueError(f"reversed_range_rate must be within [0, 1], got {reversed_range_rate}")
        if not 0.0 <= scalar_query_rate <= 1.0:
            raise ValueError(f"scalar_query_rate must be within [0, 1], got {scalar_query_rate}")
        if not 0.0 <= group_rate <= 1.0:
            raise ValueError(f"group_rate must be within [0, 1], got {group_rate}")
        if not 0.0 <= hybrid_rate <= 1.0:
            raise ValueError(f"hybrid_rate must be within [0, 1], got {hybrid_rate}")
        if not 0.0 <= query_agg_rate <= 1.0:
            raise ValueError(f"query_agg_rate must be within [0, 1], got {query_agg_rate}")
        if not 0.0 <= expr_param_rate <= 1.0:
            raise ValueError(f"expr_param_rate must be within [0, 1], got {expr_param_rate}")
        if not 0.0 <= search_agg_rate <= 1.0:
            raise ValueError(f"search_agg_rate must be within [0, 1], got {search_agg_rate}")
        if not 0.0 <= analyzer_rate <= 1.0:
            raise ValueError(f"analyzer_rate must be within [0, 1], got {analyzer_rate}")
        if not 0.0 <= fts_rate <= 1.0:
            raise ValueError(f"fts_rate must be within [0, 1], got {fts_rate}")
        if not 0.0 <= facet_rate <= 1.0:
            raise ValueError(f"facet_rate must be within [0, 1], got {facet_rate}")
        if not 0.0 <= facet_filter_rate <= 1.0:
            raise ValueError(
                f"facet_filter_rate must be within [0, 1], got {facet_filter_rate}"
            )
        if not 0.0 <= facet_exact_rate <= 1.0:
            raise ValueError(
                f"facet_exact_rate must be within [0, 1], got {facet_exact_rate}"
            )
        if not 0.0 <= negative_rate <= 1.0:
            raise ValueError(f"negative_rate must be within [0, 1], got {negative_rate}")
        if not 0.0 <= selectivity_rate <= 1.0:
            raise ValueError(f"selectivity_rate must be within [0, 1], got {selectivity_rate}")
        if not 0.0 <= text_match_rate <= 1.0:
            raise ValueError(f"text_match_rate must be within [0, 1], got {text_match_rate}")
        if not 0.0 <= expr_equiv_rate <= 1.0:
            raise ValueError(f"expr_equiv_rate must be within [0, 1], got {expr_equiv_rate}")
        if not 0.0 <= literal_chaos_rate <= 1.0:
            raise ValueError(f"literal_chaos_rate must be within [0, 1], got {literal_chaos_rate}")
        if not 0.0 <= search_chaos_rate <= 1.0:
            raise ValueError(f"search_chaos_rate must be within [0, 1], got {search_chaos_rate}")
        if not 0.0 <= json_array_rate <= 1.0:
            raise ValueError(f"json_array_rate must be within [0, 1], got {json_array_rate}")
        if not 0.0 <= lifecycle_rate <= 1.0:
            raise ValueError(f"lifecycle_rate must be within [0, 1], got {lifecycle_rate}")
        self.state = state
        self.random = random.Random(seed)
        self.axes = axes or QueryAxes()
        #: Share of random-phase queries that are scalar-only queries rather than searches.
        self.scalar_query_rate = scalar_query_rate
        #: Shares of random-phase search queries that carry grouping axes / are hybrid requests.
        self.group_rate = group_rate
        self.hybrid_rate = hybrid_rate
        #: Share of random-phase *scalar queries* that carry query-side grouping/aggregation or
        #: row ordering.
        self.query_agg_rate = query_agg_rate
        #: Share of random-phase filtered queries that send leaves as ``exprParams`` values.
        self.expr_param_rate = expr_param_rate
        #: Share of random-phase search queries that are faceted searches (bucket aggregation).
        self.search_agg_rate = search_agg_rate
        #: Share of random-phase queries that are analyzer requests (token streams, not rows).
        self.analyzer_rate = analyzer_rate
        #: Share of random-phase search queries that are BM25 full-text searches.
        self.fts_rate = fts_rate
        #: Share of random-phase queries that are direct facet-count requests.
        self.facet_rate = facet_rate
        #: Share of facet requests that filter on the facet field itself.
        self.facet_filter_rate = facet_filter_rate
        #: Share of facet requests that request exact counts.
        self.facet_exact_rate = facet_exact_rate
        #: Share of random-phase queries that get one invalid mutation (a negative probe).
        self.negative_rate = negative_rate
        #: Share of random-phase queries whose filter is replaced by a selectivity band.
        self.selectivity_rate = selectivity_rate
        #: Share of random-phase queries that get a TEXT_MATCH/PHRASE_MATCH predicate.
        self.text_match_rate = text_match_rate
        self.expr_equiv_rate = expr_equiv_rate
        self.literal_chaos_rate = literal_chaos_rate
        self.search_chaos_rate = search_chaos_rate
        self.json_array_rate = json_array_rate
        self.lifecycle_rate = lifecycle_rate
        #: Lifecycle decisions get their own stream too, and it is the last one: enabling the
        #: management plane must not shift any query family drawn above it.
        self.lifecycle_random = random.Random(f"{seed}:lifecycle")
        #: Collection prefix unique to this run: names restart at 001 each time, and a
        #: leftover alias from an earlier run would keep the new collection undeletable.
        self.lifecycle_prefix = f"{LIFECYCLE_PREFIX}{seed:08x}_"
        self.lifecycle_drawer: LifecycleDrawer | None = (
            LifecycleDrawer(state, vocabulary, self.lifecycle_random)
            if vocabulary.lifecycle is not None
            else None
        )
        #: The grouping/hybrid family decisions and their value draws use their own stream, so
        #: enabling them cannot shift the legacy random stream a single value.
        self.family_random = random.Random(f"{seed}:family")
        #: The query-aggregation family gets a third stream for the same reason: enabling it must
        #: not shift the grouping/hybrid draws, and they must not shift it.
        self.aggregate_random = random.Random(f"{seed}:aggregate")
        #: The filter-template family gets a fourth stream, for the same isolation reason.
        self.template_random = random.Random(f"{seed}:template")
        #: The faceted-search family gets a fifth stream: enabling it must not shift any other.
        self.search_agg_random = random.Random(f"{seed}:search_agg")
        #: The analyzer family gets a sixth stream, for the same isolation reason.
        self.analyzer_random = random.Random(f"{seed}:analyzer")
        #: The BM25 full-text family gets a seventh stream, for the same isolation reason.
        self.fts_random = random.Random(f"{seed}:fts")
        #: The direct-facet family gets its own stream, so enabling it shifts no other family.
        self.facet_random = random.Random(f"{seed}:facet")
        #: Negative probes get an eighth stream: enabling them must not shift any valid family.
        self.negative_random = random.Random(f"{seed}:negative")
        #: Selectivity probes get a ninth stream, for the same isolation reason.
        self.selectivity_random = random.Random(f"{seed}:selectivity")
        #: TEXT_MATCH/PHRASE_MATCH probes get a tenth stream.
        self.text_match_random = random.Random(f"{seed}:text_match")
        #: Expression-equivalence rewrites get an eleventh stream.
        self.expr_equiv_random = random.Random(f"{seed}:expr_equiv")
        #: Literal-chaos decisions get a twelfth stream.
        self.literal_random = random.Random(f"{seed}:literal")
        #: Search-chaos decisions get a thirteenth stream.
        self.search_chaos_random = random.Random(f"{seed}:search_chaos")
        #: JSON/Array predicate decisions get a fourteenth stream.
        self.json_array_random = random.Random(f"{seed}:json_array")
        # The vocabulary is the backend's query surface, and it is the *default* source for every
        # capability: a caller can still override one explicitly (the engine narrows the kinds when
        # the schema has no scalar fields), but nothing has to be repeated in two places.
        self.vocabulary = vocabulary
        self.supported_kinds = (
            tuple(supported_kinds) if supported_kinds is not None else tuple(vocabulary.supported_kinds)
        )
        self.supports_filter = vocabulary.supports_filter if supports_filter is None else supports_filter
        # Whether one request may carry several query vectors; a backend without batch search
        # never receives an nq > 1 query.
        self.supports_batch = vocabulary.supports_batch if supports_batch is None else supports_batch
        # Which filter nodes the backend can render; the random phase draws inside this
        # vocabulary so it never produces a query the backend would refuse.
        self.filter_features = (
            vocabulary.filter_features if filter_features is None else filter_features
        )
        # Off by default: a range pair the metric rejects cannot execute a search, so the random
        # phase only draws one when a run asks for it.
        self.reversed_range_rate = reversed_range_rate
        # Per-dimension inclusion weights for the random phase, maintained by the scheduler.
        # A dimension at weight 0 is not drawn at all, which is how a run stops spending budget
        # on an axis that has stopped producing new signals.
        self.weights: dict[str, float] = {name: 1.0 for name in DIMENSIONS}
        # A filter axis is only required when filters can actually be produced.
        required = {"limit", "vector"}
        if self.supports_filter:
            required.add("filter")
        missing = required - set(self.axes.mutable_names())
        if missing:
            raise ValueError(f"axes missing a mutable implementation: {sorted(missing)}")

    @property
    def supported_kinds(self) -> tuple[QueryKind, ...]:
        """The content kinds this generator may produce, always as enum members.

        The engine rewrites this attribute to narrow capabilities, and a caller may hand it
        plain strings (``"vector"``). Normalising on assignment keeps every comparison against a
        member valid: ``"vector" is QueryKind.VECTOR`` is False, so an unnormalised value would
        silently disable the checks that depend on identity.
        """
        return self._supported_kinds

    @supported_kinds.setter
    def supported_kinds(self, kinds: tuple[QueryKind | str, ...]) -> None:
        normalised: list[QueryKind] = []
        for kind in kinds:
            member = kind if isinstance(kind, QueryKind) else QueryKind(kind)
            if member not in normalised:
                normalised.append(member)
        if not normalised:
            raise ValueError("at least one supported query kind is required")
        self._supported_kinds = tuple(normalised)

    def generate(self, count: int, phase: Phase = Phase.VALID) -> Iterator[QuerySpec]:
        phase = Phase(phase)
        if count < 0:
            raise ValueError("count must be non-negative")
        for _ in range(count):
            yield self._one(phase)

    def _one(self, phase: Phase) -> QuerySpec:
        if phase is Phase.RANDOM:
            # Random mode owns its own kind draw, so the kind is not chosen here -- doing so
            # would consume an RNG value the deterministic path does not.
            return self._random_one()
        # The axis phases have value domains for vector and filtered-vector queries only: a
        # scalar-only query is drawn by the random phase, which is where its own domains live,
        # and a hybrid query has no single-vector domain at all.
        kinds = tuple(
            kind
            for kind in self.supported_kinds
            if kind not in (QueryKind.QUERY, QueryKind.HYBRID, QueryKind.SEARCH_AGG, QueryKind.ANALYZER, QueryKind.FTS, QueryKind.FACET, QueryKind.LIFECYCLE)
        ) or (QueryKind.VECTOR,)
        kind = self.random.choice(kinds)
        context = QueryContext(
            kind=kind,
            supports_filter=self.supports_filter,
            scalar_fields=dict(self.state.scalar_fields),
            vocabulary=self.vocabulary,
        )
        content = self.axes.sample(self.random, self.state, phase, context)
        query = QuerySpec(
            query_id="",
            kind=content["kind"],
            phase=phase,
            collection=self.state.collection,
            vector_field=content["vector_field"],
            vector=content["vector"],
            limit=content["limit"],
            metric=self.state.metric,
            filter=content["filter"],
            text=content["text"] if kind == QueryKind.HYBRID else None,
            search_params=dict(self.state.search_params),
            output_fields=self.state.output_fields,
        )
        return self._with_id(query)

    def _lifecycle_drawer(self) -> LifecycleDrawer | None:
        """The management-plane drawer, built on first use.

        The generator is constructed before the engine hands it the backend's vocabulary (unit
        tests construct it with the neutral one), so the drawer cannot be decided in ``__init__``:
        it is created the first time a lifecycle stream is asked for and the vocabulary is known.
        A rate of 0 never reaches here, so a query-only run is untouched.
        """
        if self.lifecycle_rate <= 0:
            return None
        if self.lifecycle_drawer is None and self.vocabulary.lifecycle is not None:
            self.lifecycle_drawer = LifecycleDrawer(
                self.state,
                self.vocabulary,
                self.lifecycle_random,
                prefix=self.lifecycle_prefix,
            )
        return self.lifecycle_drawer

    def confirm_lifecycle(self, succeeded: bool) -> None:
        """Tell the lifecycle drawer whether its last operation landed."""
        drawer = self.lifecycle_drawer
        if drawer is not None:
            drawer.confirm(succeeded)

    def _facet_query(self) -> QuerySpec | None:
        """Draw a direct facet-count request from its own stream, when the backend supports it.

        The field comes from the profiled scalar schema and is restricted to the types the facet
        endpoint accepts. ``exact`` is set so the oracle can compare the returned counts with the
        profiled buckets; the Qdrant declaration says the flag is understood. No filter is drawn
        yet: an unfiltered exact facet is the shape whose counts are independently recomputable
        from ``ColumnProfile.counts``.
        """
        if self.facet_rate <= 0 or QueryKind.FACET not in self.supported_kinds:
            return None
        facet_weight = self.weights.get(DIMENSION_FACET, 1.0)
        if facet_weight <= 0:
            return None
        spec = self.vocabulary.facet
        if spec is None or not (
            self.state.scalar_fields
            or self.state.array_fields
            or self.state.uuid_fields
            or self.state.json_paths
            or self.state.object_array_paths
        ):
            return None
        if self.facet_random.random() >= min(1.0, self.facet_rate * facet_weight):
            return None
        candidates = [
            (name, field_type)
            for name, field_type in {
                **self.state.scalar_fields,
                **self.state.array_fields,
                **{name: "string" for name in self.state.uuid_fields},
                **self.state.json_paths,
                **self.state.object_array_paths,
            }.items()
            if spec.allows_field(field_type)
        ]
        if not candidates:
            return None
        field, field_type = self.facet_random.choice(candidates)
        upper = max(1, min(spec.limit_probe_max, 100))
        use_default_limit = self.facet_random.random() < 0.1
        limit = spec.default_limit if use_default_limit else self.facet_random.randint(1, upper)
        filter_value = self._facet_filter(field, field_type)
        exact = self.facet_random.random() < self.facet_exact_rate
        return self._with_id(
            QuerySpec(
                query_id="",
                kind=QueryKind.FACET,
                phase=Phase.RANDOM,
                collection=self.state.collection,
                vector_field="",
                vector=[],
                limit=limit,
                metric="",
                filter=filter_value,
                search_params={},
                output_fields=(),
                facet=FacetRequest(
                    field=field,
                    exact=exact,
                    use_default_limit=use_default_limit,
                ),
            )
        )

    def _facet_filter(self, field: str, field_type: str):
        """An optional filter that only reads the facet field itself.

        Such a predicate is constant inside every facet bucket, so the exact-count oracle can
        evaluate it against ``ColumnProfile.counts`` without a second request. A filter on another
        field would need a count companion instead, which this phase does not generate yet.
        """
        if self.facet_filter_rate <= 0:
            return None
        if self.facet_random.random() >= self.facet_filter_rate:
            return None
        if self.facet_random.random() < 0.5:
            other = self._facet_other_filter(field)
            if other is not None:
                return other
        if (
            field in self.state.array_fields
            or field in self.state.json_paths
            or field in self.state.object_array_paths
        ):
            # A scalar equality on an array/nested JSON path is not a simple facet-field
            # predicate; keep those facets unfiltered unless the cross-field branch above
            # produced a scalar filter.
            return None
        profile = self.state.columns.get(field)
        values = [value for value in (profile.values if profile is not None else ()) if value is not None]
        if not values:
            return None
        value = self.facet_random.choice(values)
        if field_type == "int":
            return Filter(field, self.facet_random.choice(("ge", "le", "eq")), value)
        if field_type in ("string", "bool"):
            return Filter(field, "eq", value)
        return None

    def _facet_other_filter(self, facet_field: str):
        """A filter on another profiled scalar field, for the count-companion path.

        This is the shape whose bucket counts cannot be recomputed from the facet field's profile:
        the engine instead compares their sum with an exact ``points/count`` of the same filter.
        """
        candidates = [
            (name, field_type)
            for name, field_type in self.state.scalar_fields.items()
            if name != facet_field
            and field_type in ("int", "string", "bool")
            and name in self.state.columns
            and any(value is not None for value in self.state.columns[name].values)
        ]
        if not candidates:
            return None
        name, field_type = self.facet_random.choice(candidates)
        profile = self.state.columns[name]
        values = [value for value in profile.values if value is not None]
        if not values:
            return None
        value = self.facet_random.choice(values)
        if field_type == "int":
            return Filter(name, self.facet_random.choice(("ge", "le", "eq")), value)
        return Filter(name, "eq", value)

    def _random_one(self) -> QuerySpec:
        """Build one fully random query, with parameters drawn per query.

        This is the ``random`` phase's generator: it never consults the axes, so it cannot
        disturb the draw order the deterministic phases depend on. It shares the same RNG, so a
        seed still reproduces the whole run.

        Three consistencies are preserved even here, because breaking them would produce queries no
        backend can act on: the kind comes from ``supported_kinds`` (so the engine's capability
        narrowing holds), the kind always matches what the serializer will find in the query -- a
        filter on a plain vector query would be dropped, and a filtered query without one would
        claim a shape it does not have -- and a scalar-only query always carries a predicate,
        because that predicate is the entire query.

        The family comes first: a share of queries are scalar-only queries rather than searches
        (``scalar_query_rate``), which decides the endpoint, the limit conventions and whether a
        filter is required. Then the request-level axes: ``limit`` before the offset, because the
        offset has to stay inside that family's combined bound.
        """
        lifecycle = self._lifecycle_drawer()
        if lifecycle is not None and lifecycle.due(
            self.lifecycle_rate * self.weights.get(DIMENSION_LIFECYCLE, 1.0)
        ):
            # A management operation replaces this query entirely: it is a different request,
            # not an axis of a search, and it draws from its own stream (checked above), so a
            # rate of 0 consumes nothing and enabling it shifts no other family.
            operation = lifecycle.draw()
            if operation is not None:
                return operation
        facet_query = self._facet_query()
        if facet_query is not None:
            return facet_query
        drawer = RandomQueryDrawer(
            self.state,
            self.random,
            self.supports_filter,
            supports_batch=self.supports_batch,
            filter_features=self.filter_features,
            vocabulary=self.vocabulary,
            reversed_range_rate=self.reversed_range_rate,
            scalar_query_rate=self.scalar_query_rate,
            weights=self.weights,
            group_rate=self.group_rate,
            hybrid_rate=self.hybrid_rate,
            query_agg_rate=self.query_agg_rate,
            expr_param_rate=self.expr_param_rate,
            literal_chaos_rate=self.literal_chaos_rate,
            literal_rng=self.literal_random,
            search_chaos_rate=self.search_chaos_rate,
            search_chaos_rng=self.search_chaos_random,
            json_array_rate=self.json_array_rate,
            json_array_rng=self.json_array_random,
            search_agg_rate=self.search_agg_rate,
            analyzer_rate=self.analyzer_rate,
            fts_rate=self.fts_rate,
            family_rng=self.family_random,
            aggregate_rng=self.aggregate_random,
            template_rng=self.template_random,
            search_agg_rng=self.search_agg_random,
            analyzer_rng=self.analyzer_random,
            fts_rng=self.fts_random,
        )
        # The kind narrowing applies to this family too: a caller that dropped QUERY from
        # `supported_kinds` gets no scalar query, whatever the vocabulary offers.
        scalar = drawer.scalar_query() if QueryKind.QUERY in self.supported_kinds else None
        drawer.last_literal_chaos = False
        drawer.last_search_chaos = False
        drawer.last_json_array = False
        filter_value = drawer.filter(required=scalar is not None)
        if (
            self.json_array_rate > 0
            and self.vocabulary.supports_json_array_filter
            and self.json_array_random.random() < self.json_array_rate
        ):
            raw_filter = drawer.json_array_filter()
            if raw_filter is not None:
                filter_value = raw_filter
        if scalar is not None and filter_value is not None:
            kind = QueryKind.QUERY
        elif filter_value is not None and QueryKind.FILTERED_VECTOR in self.supported_kinds:
            kind = QueryKind.FILTERED_VECTOR
        else:
            # Neither family that needs a predicate is available here, so the fallback pool holds
            # only kinds a plain vector request can be: a filtered query without a filter, a
            # scalar query without a predicate, or a hybrid without sub-requests, would each
            # claim a shape the request does not have. Hybrid and faceted search are produced
            # only through the family conversions below, never as a bare kind.
            kinds = tuple(
                kind
                for kind in self.supported_kinds
                if kind
                not in (
                    QueryKind.FILTERED_VECTOR,
                    QueryKind.QUERY,
                    QueryKind.HYBRID,
                    QueryKind.SEARCH_AGG,
                    QueryKind.ANALYZER,
                    QueryKind.FTS,
                    QueryKind.FACET,
                    QueryKind.LIFECYCLE,
                )
            ) or tuple(
                kind
                for kind in self.supported_kinds
                if kind not in (QueryKind.HYBRID, QueryKind.SEARCH_AGG, QueryKind.ANALYZER, QueryKind.FTS, QueryKind.FACET, QueryKind.LIFECYCLE)
            ) or self.supported_kinds
            kind = random_kind(self.random, kinds)
        vector_field, dimension = self.random.choice(list(self.state.vector_fields.items()))
        # Each vector field is answered by its own index's metric; a search carrying another
        # field's metric is rejected rather than searched (measured on the M1 schema).
        metric = self.state.vector_metrics.get(vector_field, self.state.metric)
        limit = drawer.limit(scalar)
        query = QuerySpec(
            query_id="",
            kind=kind,
            phase=Phase.RANDOM,
            collection=self.state.collection,
            vector_field=vector_field,
            # A scalar query carries no vector on the wire; the model still holds one so a query
            # keeps a single shape, and the serializer simply does not send it for this family.
            vector=drawer.vector(dimension),
            limit=limit,
            metric=metric,
            filter=filter_value,
            literal_chaos=drawer.last_literal_chaos,
            json_array_filter=drawer.last_json_array,
            search_chaos=drawer.last_search_chaos,
            text=drawer.text() if kind == QueryKind.HYBRID else None,
            # Search parameters are index parameters, so a scalar query has none of its own.
            search_params={} if kind == QueryKind.QUERY else drawer.search_params(),
            output_fields=self.state.output_fields,
            offset=drawer.offset(limit, scalar),
            extra_vectors=() if kind == QueryKind.QUERY else drawer.extra_vectors(dimension),
        )
        # The query-aggregation family is a scalar-query shape, drawn from its own stream so that
        # enabling it cannot shift any other family's draws. The draw owns the limit -- a count(*)
        # combined with another aggregate cannot be paginated -- so the offset follows it: an
        # aggregate-only result is one row and has nothing to page.
        if query.kind is QueryKind.QUERY:
            extras = drawer.query_extras(query.limit)
            if extras is not None:
                group_fields, aggregations, order_by, limit = extras
                drop_offset = limit == 0 or (bool(aggregations) and not group_fields)
                query = replace(
                    query,
                    group_by_fields=group_fields,
                    aggregations=aggregations,
                    order_by=order_by,
                    limit=limit,
                    offset=None if drop_offset else query.offset,
                )
        # A filter template sends one or two leaves as typed ``exprParams`` values. It changes only
        # how the tree is rendered, so the tree stays authoritative for every check; the draw uses
        # its own stream, which is why enabling it cannot shift any other family.
        if query.filter is not None:
            template = drawer.filter_template(query.filter)
            if template is not None:
                query = replace(query, filter_template=template)
        # The grouping and hybrid families are drawn *after* everything above, from their own
        # stream, so enabling them cannot shift the legacy draws by a single value. Both are
        # search shapes, so a scalar query is never converted.
        if query.kind in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
            grouped_query = None
            grouped = drawer.group_axes()
            if grouped is not None:
                group_field, group_size, strict = grouped
                group_limit = drawer.group_limit(group_size)
                # Range search and grouping cannot combine (measured: 1100 "Not allowed to do
                # range-search when doing search-group-by"), so a drawn range pair is dropped
                # rather than turning the grouped query into a rejection.
                range_spec = self.vocabulary.range_search
                params = dict(query.search_params)
                if range_spec is not None:
                    params.pop(range_spec.lower, None)
                    params.pop(range_spec.upper, None)
                grouped_query = replace(
                    query,
                    limit=group_limit,
                    offset=drawer.group_offset(group_limit),
                    group_by=group_field,
                    group_size=group_size,
                    strict_group_size=strict,
                    order_by=drawer.group_order_by(),
                    extra_vectors=(
                        query.extra_vectors
                        if self.vocabulary.group_by is None
                        or self.vocabulary.group_by.supports_batch
                        else ()
                    ),
                    search_params=params,
                )
            hybrid_query = None
            if grouped_query is None:
                hybrid = drawer.hybrid()
                if hybrid is not None:
                    subs, rerank, top = hybrid
                    hybrid_query = replace(
                        query,
                        kind=QueryKind.HYBRID,
                        vector_field="",
                        vector=[],
                        limit=top if top is not None else 0,
                        metric="",
                        filter=None,
                        # A hybrid request carries no top-level filter, so a template drawn for the
                        # search shape has nothing to render; drop it rather than leave a stale plan.
                        filter_template=None,
                        text=None,
                        search_params={},
                        offset=None,
                        extra_vectors=(),
                        sub_requests=subs,
                        rerank=rerank,
                    )
            if grouped_query is not None:
                return self._with_id(grouped_query)
            if hybrid_query is not None:
                return self._with_id(hybrid_query)
            # BM25 full-text search replaces the dense query with a text query against the sparse
            # field the text field feeds. It is drawn before faceted search and from its own
            # stream; rate 0 skips the draw before touching that stream.
            if self.fts_rate > 0 and QueryKind.FTS in self.supported_kinds:
                fulltext = drawer.full_text_search()
                if fulltext is not None:
                    text, source, sparse, limit, offset = fulltext
                    spec = self.vocabulary.full_text_search
                    metric = spec.metric if spec is not None else "BM25"
                    return self._with_id(
                        replace(
                            query,
                            kind=QueryKind.FTS,
                            text=text,
                            text_field=source,
                            vector_field=sparse,
                            vector=[],
                            limit=limit,
                            metric=metric,
                            filter_template=None,
                            search_params={},
                            offset=offset,
                            extra_vectors=(),
                            group_by=None,
                            group_size=None,
                            strict_group_size=None,
                            order_by=(),
                            group_by_fields=(),
                            aggregations=(),
                            sub_requests=(),
                            rerank=None,
                            search_aggregation=None,
                        )
                    )
            # The faceted-search family is drawn last and from its own stream, so enabling it
            # cannot shift either of the two families above. Rate 0 skips the draw entirely:
            # a family that is off must not consume a single value from its stream.
            if self.search_agg_rate > 0 and QueryKind.SEARCH_AGG in self.supported_kinds:
                plan = drawer.search_aggregation(query.nq())
                if plan is not None:
                    return self._with_id(
                        replace(
                            query,
                            kind=QueryKind.SEARCH_AGG,
                            search_aggregation=plan,
                            # Measured: an offset and the grouping axes are refused alongside an
                            # aggregation, so the shape carries neither. nq > 1 is accepted (one
                            # bucket block per query vector) and is kept.
                            offset=None,
                        )
                    )
        # The analyzer family is drawn last and from its own stream. It replaces the search shape
        # entirely (the answer is tokens, not rows), so every search-only axis is cleared. Rate 0
        # skips the draw before touching the stream, which keeps the other families byte-identical.
        if self.analyzer_rate > 0 and QueryKind.ANALYZER in self.supported_kinds:
            analyzed = drawer.analyzer()
            if analyzed is not None:
                texts, field_name, params, detail, hashed = analyzed
                return self._with_id(
                    replace(
                        query,
                        kind=QueryKind.ANALYZER,
                        vector_field="",
                        vector=[],
                        limit=0,
                        metric="",
                        filter=None,
                        text=None,
                        search_params={},
                        output_fields=(),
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
                        analyzer_texts=texts,
                        analyzer_field=field_name,
                        analyzer_params=params,
                        with_detail=detail,
                        with_hash=hashed,
                    )
                )
        return self._with_id(query)

    def mutate(self, parent: QuerySpec, phase: Phase) -> QuerySpec:
        """Make a small, reproducible mutation from a coverage-interesting seed.

        Exactly one content field changes. Which value is drawn, and whether it differs
        from the parent's, is the axis's business: the vector and filter axes redraw until
        their value differs, while the limit axis can legitimately draw the parent's own
        limit. The phase recorded on the parent is preserved -- the ``phase`` argument only
        selects the value domain used for the mutated field.

        Under the ``random`` phase there is no value domain to mutate within, so the child is
        simply another random query that still records its parent.
        """
        if Phase(phase) is Phase.RANDOM:
            return replace(self._random_one(), parent_id=parent.query_id)
        return self._mutate_once(parent, Phase(phase), self._context(parent.kind))

    def _context(self, kind: QueryKind) -> QueryContext:
        return QueryContext(
            kind=kind,
            supports_filter=self.supports_filter,
            scalar_fields=dict(self.state.scalar_fields),
            vocabulary=self.vocabulary,
        )

    def _mutate_once(self, parent: QuerySpec, phase: Phase, context: QueryContext) -> QuerySpec:
        if parent.kind is QueryKind.SEARCH_AGG:
            # A bucket plan owns bounds (size x topHits, the order keys, the metric aliases) that a
            # single-axis mutation cannot preserve, so the child is another random query.
            return replace(self._random_one(), parent_id=parent.query_id)
        if parent.kind is QueryKind.ANALYZER:
            # An analyzer request has no vector/filter/limit axis to mutate; the child is another
            # analyzer query (or another random query when the family is off for this run).
            return replace(self._random_one(), parent_id=parent.query_id)
        if parent.kind is QueryKind.FTS:
            # A BM25 query owns a text/df-derived limit; the child is another random query.
            return replace(self._random_one(), parent_id=parent.query_id)
        if parent.kind is QueryKind.FACET:
            # A facet request's limit bounds value/count pairs, not rows; mutate by drawing
            # another facet/random query rather than a search-only axis.
            return replace(self._random_one(), parent_id=parent.query_id)
        if parent.kind is QueryKind.HYBRID or (
            # An aggregated/grouped/ordered scalar query has rules of its own (limit as group
            # count, ordering needs a positive limit, count(*) pagination), so a one-axis
            # mutation could produce a query the backend refuses; the child is another random
            # query that still records its parent.
            parent.kind is QueryKind.QUERY
            and (parent.aggregations or parent.group_by_fields or parent.order_by)
        ):
            # A hybrid query has no single vector/filter/limit axis to mutate: the child is
            # another random hybrid that still records its parent.
            return replace(self._random_one(), parent_id=parent.query_id)
        candidates = [name for name in MUTABLE_AXES if name != "filter" or (self.supports_filter and self.state.scalar_fields)]
        name = self.random.choice(candidates)
        changes: dict = {"query_id": "", "parent_id": parent.query_id, "phase": parent.phase}
        if name == "limit":
            changes["limit"] = self.axes.by_name("limit").mutate(self.random, self.state, phase, context, parent.limit)
        elif name == "vector":
            changes["vector"] = self.axes.by_name("vector").mutate(self.random, self.state, phase, context, parent.vector)
        else:
            filter_axis = self.axes.by_name("filter")
            changes["filter"] = filter_axis.mutate(self.random, self.state, phase, context, parent.filter)
            changes["kind"] = QueryKind.FILTERED_VECTOR
            # A new tree invalidates the old slot indices; the mutation drops the template rather
            # than renumbering it against a shape it was not drawn for.
            changes["filter_template"] = None
        return self._with_id(replace(parent, **changes))

    def axis_names(self) -> list[str]:
        """Names of the axes this generator draws from, in draw order."""
        return self.axes.names()

    @staticmethod
    def to_dict(query: QuerySpec) -> dict:
        """Identity payload of a query: content only, without provenance or phase."""
        payload = query.identity()
        payload.pop("phase", None)
        return payload

    def _text_predicate(self, query: QuerySpec) -> QuerySpec | None:
        """Attach one TEXT_MATCH/PHRASE_MATCH predicate when the rate fires."""
        if query.kind in (QueryKind.ANALYZER, QueryKind.HYBRID, QueryKind.SEARCH_AGG, QueryKind.FACET):
            return None
        profiles = [
            self.state.text_profiles[field]
            for field in self.state.match_fields
            if field in self.state.text_profiles
            and (self.state.text_profiles[field].token_ids or self.state.text_profiles[field].id_tokens)
        ]
        if not profiles:
            return None
        if self.text_match_random.random() >= self.text_match_rate * self.weights.get(
            DIMENSION_TEXT_MATCH, 1.0
        ):
            return None
        profile = self.text_match_random.choice(profiles)
        phrase = bool(profile.id_tokens) and self.text_match_random.random() < 0.5
        if phrase:
            documents = [
                sequence
                for sequence in profile.id_tokens.values()
                if len(sequence) >= 2
            ]
            if documents:
                sequence = self.text_match_random.choice(documents)
                start = self.text_match_random.randrange(len(sequence) - 1)
                text = " ".join(sequence[start : start + 2])
                predicate = TextPredicate(profile.field, text, slop=0)
            else:
                phrase = False
        if not phrase:
            tokens = sorted(profile.token_ids)
            if not tokens:
                return None
            predicate = TextPredicate(profile.field, self.text_match_random.choice(tokens))
        kind = QueryKind.FILTERED_VECTOR if query.kind is QueryKind.VECTOR else query.kind
        return replace(query, kind=kind, text_predicate=predicate)

    def _with_id(self, query: QuerySpec) -> QuerySpec:
        """Return a copy whose ``query_id`` matches its content.

        The id is derived from every content field, so it stays stable across runs and
        across generation order. Note that ``dataclasses.replace`` copies the ``query_id``
        string verbatim, so any manual ``replace`` on content fields must be re-normalised
        through this method before the id can be trusted. Optional request axes that were never
        set are left out of the payload, so adding one to the model does not renumber the queries
        that do not use it.

        Dependent search parameters are raised here, once, before the id is hashed: a limit or
        offset mutation can turn a parameter that was valid for the parent's page (``ef``) into
        one the backend rejects (Milvus requires ``ef >= limit + offset``), and the archived query
        must match the request that is actually sent.
        """
        if self.text_match_rate > 0 and query.phase is Phase.RANDOM and query.text_predicate is None:
            mutated = self._text_predicate(query)
            if mutated is not None:
                query = mutated
        if self.selectivity_rate > 0 and query.phase is Phase.RANDOM and query.selectivity is None:
            mutated = apply_random_selectivity(
                query,
                self.state,
                self.vocabulary,
                self.selectivity_random,
                self.selectivity_rate,
                self.weights.get(DIMENSION_SELECTIVITY, 1.0),
            )
            if mutated is not None:
                query = mutated
        if self.negative_rate > 0 and query.phase is Phase.RANDOM and query.negative is None:
            mutated = apply_random_negative(
                query,
                self.state,
                self.vocabulary,
                self.negative_random,
                self.negative_rate,
                self.weights.get(DIMENSION_NEGATIVE, 1.0),
            )
            if mutated is not None:
                query = mutated
        # Keep the filter tree and a semantics-preserving rewrite together; the engine compares
        # the two on the scalar-query endpoint. A template or text predicate changes the wire
        # shape, so those variants are left alone.
        if (
            self.expr_equiv_rate > 0
            and query.phase is Phase.RANDOM
            and query.equivalent_filter is None
            and query.filter is not None
            and not query.json_array_filter
            and query.filter_template is None
            and query.text_predicate is None
            and query.negative is None
            and constant_truth(query.filter) is None
            and self.expr_equiv_random.random() < self.expr_equiv_rate
        ):
            variant = choose_equivalent_filter(query.filter, self.expr_equiv_random)
            if variant is not None:
                query = replace(query, equivalent_filter=variant)
        if query.search_params:
            query = replace(
                query,
                search_params=bound_search_params(
                    self.vocabulary,
                    query.search_params,
                    query.limit + (query.offset or 0),
                ),
            )
        if query.sub_requests:
            # Each hybrid sub-request validates its parameters against its own limit, not the
            # top-level one, so the same rule is applied per sub-request.
            query = replace(
                query,
                sub_requests=tuple(
                    replace(
                        sub,
                        search_params=bound_search_params(
                            self.vocabulary, sub.search_params, sub.limit
                        ),
                    )
                    if sub.search_params
                    else sub
                    for sub in query.sub_requests
                ),
            )
        identity = query.identity()
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return replace(query, query_id=f"q-{digest}")
