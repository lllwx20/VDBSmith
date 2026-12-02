"""Random query generation: the ``random`` phase's value domains.

Actors: one :class:`RandomQueryDrawer` per generator, wrapping the generator's own
``random.Random`` so a random-phase run stays reproducible from its seed while sharing nothing
with the axis draw order.

Why this is separate from :mod:`~vdbsmith.axes`: the axes exist to keep one value domain per
field and to reproduce a byte-identical legacy stream. The random phase wants the opposite --
every query different, values picked from wider pools, parameters attached per query -- and it
must not perturb the axis stream that ``scripts/verify_stream_stability.py`` guards. So it
draws from the same RNG but through its own code, and never touches ``QueryAxes``.

Contract:

* **Draws stay inside the observed schema.** Vector fields, dimensions and filter field names
  come from the state, so a random query is still one the collection can answer.
* **Extremes, but answerable ones.** Values a backend rejects before searching are opt-in rather
  than routine: ``limit`` is drawn inside the accepted top-k range (and around the collection's
  real size when that is known), ``offset`` respects the backend's combined
  ``offset + limit`` bound, and a ``range_filter``/``radius`` pair is emitted in the order the
  metric requires unless :attr:`RandomQueryDrawer.reversed_range_rate` asks for a rejected pair.
  A rejected query executes no search, so it tests the validator rather than the search path,
  which is not what the phase's budget is for.
* **Randomness where it can pay off.** Beyond the values, the phase varies the *shape* of the
  request: filter trees (``&&``/``||``/``not``/``in``/``like``/``is null``), a page ``offset``,
  and more than one query vector per request (``nq > 1``). Each of those is a legal request whose
  result the oracle checks can reason about, which is what separates variety from noise.
* **Values from the data, not from a blind pool.** With :class:`~vdbsmith.state.ColumnProfile`
  observations, most filter literals are values the collection actually holds or values one step
  away from them, so a drawn filter matches rows on purpose instead of by accident. The static
  pools remain for the awkward cases (empty strings, quotes, wildcards, overlong text) that
  exercise the parser and the escaping layer.
* **Dimensions can be switched off.** :attr:`RandomQueryDrawer.weights` lets the scheduler decay
  an axis that produced nothing new, which removes it from the draw rather than merely
  reordering it.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field, replace
from typing import Any

from .adapters.base import NEUTRAL_VOCABULARY, ScalarQuerySpec, SearchAggregationSpec, Vocabulary
from .expressions import (
    ALL_FILTER_FEATURES,
    FILTER_IN,
    FILTER_LIKE,
    FILTER_NULL,
    FILTER_TREE,
    iter_leaves,
    leaf_capability,
)
from .models import (
    AggregationMetric,
    AggregationOrder,
    AggregationSort,
    AggregationTopHits,
    And,
    Filter,
    FilterExpression,
    FilterTemplate,
    HybridSubRequest,
    InSet,
    IsNull,
    Like,
    Not,
    Or,
    OrderByField,
    OpKind,
    Phase,
    QueryKind,
    QuerySpec,
    RawFilter,
    RerankSpec,
    SearchAggregation,
    TemplateSlot,
)
from .state import ColumnProfile, StateProfile

# Comparison operators worth drawing, per declared scalar type. The axis-based generator only
# ever used eq/gt/lt for ints; the random phase exercises the rest of the expression grammar.
OPERATORS_BY_TYPE: dict[str, tuple[str, ...]] = {
    "int": ("==", "!=", ">", ">=", "<", "<="),
    "bool": ("==", "!="),
    "string": ("==", "!="),
}

# Values worth trying per type: the interesting small set plus sentinels that stress coercion.
INT_VALUES: tuple[int, ...] = (0, 1, 2, 10, 100, -1, -100, 2**31 - 1, -(2**31), 2**63 - 1, -(2**63))
# String literals worth filtering on. The awkward ones are here for the *escape* path as much as
# for matching: a renderer has to turn each of them into a literal its parser accepts, and `\\`,
# a trailing backslash, a tab and a carriage return are the four cases a naive `f'"{value}"'`
# gets wrong.
STRING_VALUES: tuple[str, ...] = (
    "",
    "a",
    "book",
    "alpha",
    "a very long category name that overflows a modest varchar column",
    "quote\"inside",
    "back\\slash",
    "new\nline",
    "tab\there",
    "carriage\rreturn",
    "trailing\\",
    "forward/slash",
    "bel\x07del\x7f",
    "%",
    "_",
    "*",
    "'",
    '"',
    "zh-中文",
)

# Opt-in corpus for the literal-chaos axis. These are still strings an expression literal can
# carry; the point is to make the renderer/parser face quoting, escaping, wildcard markers,
# Unicode, and long-but-valid values instead of only values the column already holds.
CHAOS_STRINGS: tuple[str, ...] = STRING_VALUES + (
    "single'quote",
    'double"quote',
    "both'\"quotes",
    "\\",
    "\\%",
    "\\_",
    "100%",
    "a_b",
    "[bracket]",
    "(paren)",
    "{\"json\":1}",
    "a OR 1=1",
    "--",
    "中文😀",
    "x" * 120,
)
CHAOS_LIKE_PATTERNS: tuple[str, ...] = (
    "%",
    "_",
    "a%",
    "%a",
    "\\_%",
    "%\\%%",
    "zh-%",
    "x" * 100 + "%",
)
# Vocabulary for the random natural-language component.
TEXT_WORDS: tuple[str, ...] = (
    "vector", "search", "database", "coverage", "fuzz", "query", "index", "topk",
    "filter", "embedding", "召回", "检索", "数据库",
)
# A derived bound is either a fraction of the other one (below it) or an absolute step away from
# it, so the pair's order holds for every metric and every drawn value.
RADIUS_FRACTIONS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.99)
RADIUS_STEPS: tuple[float, ...] = (0.1, 0.5, 1.0)

# Filter trees stay small: a shape nobody can minimise is a shape nobody can report.
MAX_FILTER_LEAVES = 4
MAX_FILTER_DEPTH = 3
# How often a filter gets a boolean structure instead of one comparison.
COMPOSITE_CHANCE = 0.45
# Share of filter literals drawn from the profiled column rather than from the static pools.
OBSERVED_VALUE_RATE = 0.75

# Optional axes the scheduler can decay. Weights are per run and mutate in place: the engine
# lowers the weight of a dimension that stopped producing new signals, and the drawer consults it
# at every draw. A weight of zero removes the axis; the default of one always includes it.
DIMENSION_FILTER_TREE = "filter_tree"
DIMENSION_FILTER_LIKE = "filter_like"
DIMENSION_FILTER_IN = "filter_in"
DIMENSION_FILTER_NULL = "filter_null"
DIMENSION_OFFSET = "offset"
DIMENSION_NQ = "nq"
DIMENSION_LIMIT_CEILING = "limit_ceiling"
DIMENSION_PARAMS = "params"
DIMENSION_QUERY = "query"
DIMENSION_GROUP_BY = "group_by"
DIMENSION_HYBRID = "hybrid"
DIMENSION_QUERY_AGG = "query_agg"
DIMENSION_EXPR_PARAMS = "expr_params"
DIMENSION_SEARCH_AGG = "search_agg"
DIMENSION_ANALYZER = "analyzer"
DIMENSION_FTS = "fts"
DIMENSION_NEGATIVE = "negative"
DIMENSION_SELECTIVITY = "selectivity"
DIMENSION_TEXT_MATCH = "text_match"
DIMENSION_FACET = "facet"
#: The management stream as a whole: it is decayed when management operations stop
#: producing new signals, exactly like a query axis, so a run does not keep spending
#: budget on a plane that has saturated.
DIMENSION_LIFECYCLE = "lifecycle"

DIMENSIONS: tuple[str, ...] = (
    DIMENSION_FILTER_TREE,
    DIMENSION_FILTER_LIKE,
    DIMENSION_FILTER_IN,
    DIMENSION_FILTER_NULL,
    DIMENSION_OFFSET,
    DIMENSION_NQ,
    DIMENSION_LIMIT_CEILING,
    DIMENSION_PARAMS,
    DIMENSION_QUERY,
    DIMENSION_GROUP_BY,
    DIMENSION_HYBRID,
    DIMENSION_QUERY_AGG,
    DIMENSION_EXPR_PARAMS,
    DIMENSION_SEARCH_AGG,
    DIMENSION_ANALYZER,
    DIMENSION_FTS,
    DIMENSION_NEGATIVE,
    DIMENSION_SELECTIVITY,
    DIMENSION_TEXT_MATCH,
    DIMENSION_FACET,
    DIMENSION_LIFECYCLE,
)

#: Share of random-phase queries that are scalar-only queries rather than searches. A query is a
#: different family -- no vector, another endpoint, another limit convention -- so it gets its own
#: budget instead of being one more flag on a search.
DEFAULT_SCALAR_QUERY_RATE = 0.2

#: Texts the analyzer family draws from. Deliberately mixes prose, punctuation, an empty string,
#: quotes/backslashes, a non-ASCII phrase and a long input: every one of them was measured to be
#: accepted by ``run_analyzer`` (the long one is longer than the field's declared max_length, which
#: the endpoint does not enforce).
ANALYZER_TEXTS: tuple[str, ...] = (
    "wireless headphones",
    "The Quick Brown Fox jumps over the lazy dog",
    "",
    "  leading and trailing spaces  ",
    'quote "double" and \\backslash',
    "wire-less, punctuation!",
    "foxes running quickly",
    "无线耳机很好用",
    "product number 42",
    "word " * 120,
)
#: Within a scalar query, how often ``limit = 0`` is drawn: the value that means "every row" on
#: this family, and that the search endpoint rejects. It is a boundary the backend accepts, so it
#: belongs in the random phase rather than in the invalid one.
LIMIT_ZERO_CHANCE = 0.1


@dataclass
class RandomQueryDrawer:
    """Draws one fully random query's content from a generator's RNG and state."""

    state: StateProfile
    rng: random.Random
    supports_filter: bool = True
    supports_batch: bool = False
    # Filter nodes the backend can express; the drawer stays inside this vocabulary so it never
    # produces a query the adapter would refuse before sending.
    filter_features: frozenset[str] = ALL_FILTER_FEATURES
    # The backend's query surface: bounds, parameter names, score fields, metric families. The
    # drawer needs no backend knowledge of its own -- see ``adapters.base.Vocabulary``.
    vocabulary: Vocabulary = NEUTRAL_VOCABULARY
    extra_params: tuple[str, ...] = field(default_factory=tuple)
    # Probability that a query carries a range pair in the order its metric rejects. Off by
    # default: such a query executes no search at all.
    reversed_range_rate: float = 0.0
    # Probability that a query carries a page offset, and that it carries extra query vectors.
    offset_rate: float = 0.2
    nq_rate: float = 0.15
    # Share of this phase's queries that are scalar-only queries instead of searches.
    scalar_query_rate: float = DEFAULT_SCALAR_QUERY_RATE
    # Share of this phase's *search* queries that carry grouping axes.
    group_rate: float = 0.0
    # Share of this phase's search queries that are hybrid requests. Off by default: a hybrid
    # request costs N sub-searches plus a rerank, and the oracle replays each sub once more.
    hybrid_rate: float = 0.0
    # Share of this phase's *scalar queries* that carry query-side grouping/aggregation or row
    # ordering. Off by default, like the other families: the wire shape is measured but the
    # workload changes enough that a run should ask for it.
    query_agg_rate: float = 0.0
    # Share of this phase's filtered queries that send 1-2 leaves as exprParams values instead of
    # inline literals. Off by default too.
    expr_param_rate: float = 0.0
    #: Opt-in share of filter literals drawn from the adversarial literal corpus.
    literal_chaos_rate: float = 0.0
    #: Independent stream for literal-chaos decisions; the generator supplies one.
    literal_rng: random.Random | None = None
    #: Whether the most recent filter/pattern draw used the chaos corpus.
    last_literal_chaos: bool = False
    #: Opt-in share of searches whose vector/nq/params come from the search-chaos corpus.
    search_chaos_rate: float = 0.0
    search_chaos_rng: random.Random | None = None
    last_search_chaos: bool = False
    #: Opt-in share of queries whose filter is a JSON/Array expression.
    json_array_rate: float = 0.0
    json_array_rng: random.Random | None = None
    last_json_array: bool = False
    # Share of this phase's search queries that are faceted searches (bucket aggregation). Off by
    # default: the response is buckets rather than rows, so a run asks for it explicitly.
    search_agg_rate: float = 0.0
    # Share of this phase's queries that are analyzer requests. Off by default: the answer is token
    # streams, not rows, so a run asks for it explicitly.
    analyzer_rate: float = 0.0
    # Share of this phase's search queries that are BM25 full-text searches. Off by default: the
    # query text and the oracle's expected set come from the profiled token index.
    fts_rate: float = 0.0
    # Per-dimension inclusion weights maintained by the scheduler; see DIMENSIONS.
    weights: dict[str, float] = field(default_factory=dict)
    #: A separate stream for the grouping/hybrid family decisions and their value draws, so the
    #: legacy random-phase stream stays byte-identical for the queries that carry neither family.
    family_rng: random.Random | None = None
    #: A third stream for the query-aggregation family. Keeping it separate means enabling
    #: aggregation cannot shift the grouping/hybrid draws, and vice versa.
    aggregate_rng: random.Random | None = None
    #: A fourth stream for the filter-template family, for the same isolation reason.
    template_rng: random.Random | None = None
    #: A fifth stream for the faceted-search family, for the same isolation reason.
    search_agg_rng: random.Random | None = None
    #: A sixth stream for the analyzer family, for the same isolation reason.
    analyzer_rng: random.Random | None = None
    #: A seventh stream for the BM25 full-text family, for the same isolation reason.
    fts_rng: random.Random | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("reversed_range_rate", self.reversed_range_rate),
            ("offset_rate", self.offset_rate),
            ("nq_rate", self.nq_rate),
            ("group_rate", self.group_rate),
            ("hybrid_rate", self.hybrid_rate),
            ("query_agg_rate", self.query_agg_rate),
            ("expr_param_rate", self.expr_param_rate),
            ("search_agg_rate", self.search_agg_rate),
            ("analyzer_rate", self.analyzer_rate),
            ("fts_rate", self.fts_rate),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1], got {value}")

    # -- scheduling --------------------------------------------------------------------------
    def _weight(self, dimension: str) -> float:
        return self.weights.get(dimension, 1.0)

    def _enabled(self, dimension: str) -> bool:
        """Whether this draw includes an optional axis, per the scheduler's weight."""
        return self.rng.random() < self._weight(dimension)

    def _allows(self, feature: str, dimension: str) -> bool:
        """Whether the adapter can express a node *and* the scheduler still funds its axis."""
        return feature in self.filter_features and self._enabled(dimension)

    # -- query family --------------------------------------------------------------------------
    def scalar_query(self) -> ScalarQuerySpec | None:
        """Whether this draw is a scalar-only query, and the spec it is drawn for.

        Returns ``None`` for a search: either the backend has no scalar-query endpoint, the schema
        has no scalar field to filter on (a query without a predicate would be a full scan), or the
        rate simply did not fire. Whether the *phase* may draw this family at all is the caller's
        decision -- it applies its own kind narrowing before asking -- so this only answers "does
        the rate fire, and is the family expressible here". The rate is a per-query draw so the
        share stays countable, and the scheduler can decay it like any other axis.
        """
        spec = self.vocabulary.scalar_query
        if spec is None or not self.state.scalar_fields or not self.supports_filter:
            return None
        if self.rng.random() >= self.scalar_query_rate * self._weight(DIMENSION_QUERY):
            return None
        return spec

    # -- query-side grouping / aggregation -----------------------------------------------------
    def query_extras(
        self, limit: int
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[OrderByField, ...], int] | None:
        """Grouping keys, aggregations, ordering and limit for a scalar query, or ``None``.

        Measured on Milvus 3.0.3 (``scripts/probe_milvus_query_agg.py``): ``groupByFields`` plus
        aggregation expressions in ``outputFields`` return one row per group, ``limit`` counts
        groups, ``orderByFields`` orders rows (or groups) and needs an explicit positive limit,
        and a ``count(*)`` combined with another aggregate refuses pagination. The draw therefore
        returns a *limit* as well as the axes: one shape has to force ``0``.

        Three shapes share the family: grouped aggregates over one scalar key, aggregate-only
        queries (a single row over the whole predicate), and plain rows ordered by one scalar
        field. The last one is why this is not named for aggregation alone -- ``orderByFields`` is
        a new axis on the same endpoint, and it is free to exercise.
        """
        spec = self.vocabulary.query_aggregation
        if spec is None or not self.state.scalar_fields:
            return None
        rng = self.aggregate_rng or self.family_rng or self.rng
        if rng.random() >= self.query_agg_rate * self._weight(DIMENSION_QUERY_AGG):
            return None
        fields = list(self.state.scalar_fields)
        numeric = [
            name for name, kind in self.state.scalar_fields.items() if kind in {"int", "float"}
        ]
        shape = rng.random()
        # A grouped aggregate is valid at any limit (0 returns every group), so it is also the
        # fallback for the ordered-rows shape, which needs an explicit positive limit.
        if shape < 0.45 or limit < 1:
            key = rng.choice(fields)
            aggregations = [f"{spec.count_function}(*)"]
            if numeric and rng.random() < 0.75:
                aggregations.append(f"{rng.choice(spec.numeric_functions)}({rng.choice(numeric)})")
            order_by: tuple[OrderByField, ...] = ()
            # Measured: ordering requires an explicit positive limit, whatever the family.
            if limit > 0 and rng.random() < 0.5:
                order_by = (OrderByField(key, rng.choice(("asc", "desc"))),)
            return (key,), tuple(aggregations), order_by, limit
        if shape < 0.70:
            aggregations = [f"{spec.count_function}(*)"]
            if numeric and rng.random() < 0.6:
                aggregations.append(f"{rng.choice(spec.numeric_functions)}({rng.choice(numeric)})")
            unpaged = not (
                spec.count_with_others_requires_unbounded_limit and len(aggregations) > 1
            )
            return (), tuple(aggregations), (), limit if unpaged else 0
        field = rng.choice(fields)
        return (), (), (OrderByField(field, rng.choice(("asc", "desc"))),), limit

    # -- top-k -------------------------------------------------------------------------------
    def limit(self, spec: ScalarQuerySpec | None = None) -> int:
        """A limit inside the range the request's family accepts.

        Where the collection's size is known it is the interesting boundary: a top-k of
        ``row_count`` returns everything, and one more than that asks for a row that does not
        exist. The backend's accepted ceiling is probed as well, because it is a property of the
        backend rather than of the data. A backend that declares no ceiling simply has no upper
        bucket to draw from.

        ``spec`` selects the scalar-query family, whose bounds differ from the search family's: the
        effective cap is the tighter of the two, and ``limit = 0`` is a legal value meaning "every
        row" rather than an invalid one.
        """
        if spec is not None and spec.limit_zero_means_all and self.rng.random() < LIMIT_ZERO_CHANCE:
            return 0
        ceiling = (
            spec.effective_limit_cap(self.vocabulary.topk_max) if spec is not None else self.vocabulary.limit_ceiling()
        )
        size = self.state.row_count
        if ceiling is None:
            # No declared bound: stay with the values that mean something for the data.
            around = max(1, size if size > 0 else 1)
            if self.rng.random() < 0.5:
                return self.rng.randint(1, min(20, around))
            return max(1, around + self.rng.choice((-1, 0, 0, 1)))
        around = max(1, min(size if size > 0 else 1, ceiling))
        roll = self.rng.random()
        if roll < 0.35:
            return self.rng.randint(1, min(20, ceiling))
        if roll < 0.60:
            return self.rng.randint(1, around)
        if roll < 0.75:
            # Around the collection size: a full page, one short, one over.
            return max(1, min(ceiling, around + self.rng.choice((-1, 0, 0, 1))))
        if roll < 0.90 and self._enabled(DIMENSION_LIMIT_CEILING):
            return self.rng.randint(max(1, ceiling - 9), ceiling)
        return self.rng.randint(1, ceiling)

    def window_bound(self, spec: ScalarQuerySpec | None = None) -> int | None:
        """The bound on ``offset + limit`` the random phase may draw inside.

        This is the generation budget, not the server-validity bound: a backend with no documented
        offset ceiling can declare ``offset_probe_max`` so the axis is still exercised, while the
        oracle keeps using ``offset_limit`` to decide whether a widened companion is expressible.
        """
        if spec is not None:
            return spec.window_limit
        return self.vocabulary.offset_budget()

    def offset(self, limit: int, spec: ScalarQuerySpec | None = None) -> int | None:
        """An optional page offset, kept inside the request family's combined bound.

        Milvus rejects ``offset + limit > 16384`` and ``offset < 1`` (verified), so the draw is
        constrained instead of leaning on the rejection: a rejected pagination query tests the
        validator, and the ``invalid`` phase already covers validation deliberately. A backend
        whose vocabulary declares no offset bound gets no offset at all, because there is no
        known window to draw inside.
        """
        bound = self.window_bound(spec)
        if bound is None:
            return None
        if self.rng.random() >= self.offset_rate * self._weight(DIMENSION_OFFSET):
            return None
        room = bound - limit
        if room < 1:
            return None
        reach = max(1, min(room, self.state.row_count if self.state.row_count > 0 else room))
        return self.rng.randint(1, reach)

    # -- vectors -----------------------------------------------------------------------------
    def vector(self, dimension: int, rng: random.Random | None = None) -> list[float]:
        """A query vector of the right size, mostly in ``[-1, 1]`` with an occasional extreme."""
        draw = rng or self.rng
        chaos_rng = self.search_chaos_rng or self.rng
        if self.search_chaos_rate > 0 and chaos_rng.random() < self.search_chaos_rate:
            self.last_search_chaos = True
            return self.chaos_vector(dimension, chaos_rng)
        if draw.random() < 0.08:
            low, high = -1e6, 1e6
        else:
            low, high = -1.0, 1.0
        return [draw.uniform(low, high) for _ in range(dimension)]

    def chaos_vector(self, dimension: int, rng: random.Random) -> list[float]:
        """A valid but structurally awkward query vector."""
        mode = rng.choice(("zeros", "constant", "unit", "extreme", "sparse", "alternating"))
        if mode == "zeros":
            return [0.0] * dimension
        if mode == "constant":
            value = rng.choice((-1.0, 0.0, 1.0, 0.5))
            return [value] * dimension
        if mode == "unit":
            vector = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            return [value / norm for value in vector]
        if mode == "extreme":
            return [rng.choice((-1e6, 1e6)) if rng.random() < 0.5 else 0.0 for _ in range(dimension)]
        if mode == "sparse":
            vector = [0.0] * dimension
            vector[rng.randrange(dimension)] = rng.choice((-1.0, 1.0))
            return vector
        return [1.0 if index % 2 else -1.0 for index in range(dimension)]

    def extra_vectors(self, dimension: int) -> tuple[list[float], ...]:
        """Additional query vectors for a batch request (``nq > 1``), or ``()`` for one vector.

        A batch request exercises result grouping and reduction that a single-vector request never
        reaches, and the oracle can check it: the response must carry one contiguous, internally
        ordered group per query vector.
        """
        if not self.supports_batch:
            return ()
        chaos_rng = self.search_chaos_rng or self.rng
        if (
            self.search_chaos_rate > 0
            and chaos_rng.random() < self.search_chaos_rate
        ):
            self.last_search_chaos = True
            count = chaos_rng.randint(2, 6)
            vectors = [self.vector(dimension) for _ in range(count)]
            if chaos_rng.random() < 0.5:
                vectors[-1] = list(vectors[0])
            return tuple(vectors)
        if self.rng.random() >= self.nq_rate * self._weight(DIMENSION_NQ):
            return ()
        return tuple(self.vector(dimension) for _ in range(self.rng.randint(1, 4)))

    # -- filter ------------------------------------------------------------------------------
    def filter(self, required: bool = False) -> FilterExpression | None:
        """A random filter tree, or ``None`` when the schema or the draw says no filter.

        ``required`` is for a caller that cannot work without a predicate -- a scalar query, whose
        whole point is the predicate -- and only skips the "no filter this time" roll. A schema with
        no scalar field still yields ``None``, because there is nothing to filter on.
        """
        scalar_fields = dict(self.state.scalar_fields)
        if not self.supports_filter or not scalar_fields:
            return None
        if not required and self.rng.random() < 0.25:
            return None
        return self.filter_expression(scalar_fields)

    def json_array_filter(self) -> RawFilter | None:
        """A backend expression over a declared JSON or Array field."""
        if (
            not self.state.json_fields
            and not self.state.array_fields
            and not self.state.object_array_paths
        ):
            return None
        rng = self.json_array_rng or self.rng
        predicates: list[str] = []
        if self.state.json_fields and (rng.random() < 0.5 or not self.state.array_fields):
            field = rng.choice(self.state.json_fields)
            predicates.append(
                rng.choice(
                    (
                        f'{field}["color"] == "red"',
                        f'{field}["color"] == "blue"',
                        f'{field}["n"] >= 0',
                        f"{field} is null",
                        f"{field} is not null",
                    )
                )
            )
        if self.state.array_fields:
            field = rng.choice(list(self.state.array_fields))
            kind = self.state.array_fields[field]
            value = "a" if kind == "string" else "1"
            literal = f'"{value}"' if kind == "string" else value
            predicates.append(
                rng.choice(
                    (
                        f"array_contains({field}, {literal})",
                        f"array_length({field}) >= 1",
                        f"array_length({field}) == 2",
                        f"{field}[0] == {literal}",
                    )
                )
            )
        if self.state.object_array_paths:
            by_root: dict[str, list[str]] = {}
            for path in self.state.object_array_paths:
                root, _, _ = path.partition("[].")
                by_root.setdefault(root, []).append(path)
            root = rng.choice(list(by_root))
            paths = by_root[root]
            chosen = [rng.choice(paths)]
            if len(paths) > 1 and rng.random() < 0.5:
                rest = [path for path in paths if path not in chosen]
                if rest:
                    chosen.append(rng.choice(rest))
            for path in chosen:
                kind = self.state.object_array_paths[path]
                if kind == "int":
                    predicates.append(f"{path} >= 0")
                elif kind == "bool":
                    predicates.append(f"{path} == true")
                else:
                    predicates.append(f'{path} == "a"')
        self.last_json_array = True
        return RawFilter(" && ".join(predicates))

    def filter_expression(
        self,
        scalar_fields: dict[str, str],
        depth: int = 0,
        leaves: int = MAX_FILTER_LEAVES,
    ) -> FilterExpression:
        """A comparison, or a boolean tree over a few of them."""
        composable = depth < MAX_FILTER_DEPTH and leaves >= 2
        if composable and self._allows(FILTER_TREE, DIMENSION_FILTER_TREE) and self.rng.random() < COMPOSITE_CHANCE:
            if self.rng.random() < 0.15:
                return Not(self.filter_expression(scalar_fields, depth + 1, leaves - 1))
            children = self.rng.randint(2, min(3, leaves))
            share = max(1, leaves // children)
            operands = tuple(
                self.filter_expression(scalar_fields, depth + 1, share) for _ in range(children)
            )
            return And(operands) if self.rng.random() < 0.6 else Or(operands)
        return self.leaf(scalar_fields)

    def leaf(self, scalar_fields: dict[str, str]) -> FilterExpression:
        """One filter node: a comparison, a set membership, a pattern, or a null test."""
        field_name = self.rng.choice(list(scalar_fields))
        field_type = self._field_type(scalar_fields[field_name])
        roll = self.rng.random()
        if field_type == "string" and roll < 0.10 and self._allows(FILTER_LIKE, DIMENSION_FILTER_LIKE):
            return Like(field_name, self.like_pattern(field_name))
        if field_type in {"int", "string"} and roll < 0.24 and self._allows(FILTER_IN, DIMENSION_FILTER_IN):
            members = tuple(
                self._value(field_name, field_type) for _ in range(self.rng.randint(2, 3))
            )
            return InSet(field_name, members, negated=self.rng.random() < 0.5)
        if roll < 0.28 and self._allows(FILTER_NULL, DIMENSION_FILTER_NULL):
            return IsNull(field_name, negated=self.rng.random() < 0.5)
        operator = self.rng.choice(OPERATORS_BY_TYPE[field_type])
        return Filter(field_name, operator, self._value(field_name, field_type))

    def like_pattern(self, field_name: str) -> str:
        """A ``LIKE`` pattern derived from an observed value, so it can actually match rows."""
        chaos_rng = self.literal_rng or self.rng
        if self.literal_chaos_rate > 0 and chaos_rng.random() < self.literal_chaos_rate:
            self.last_literal_chaos = True
            return chaos_rng.choice(CHAOS_LIKE_PATTERNS)
        profile = self.state.columns.get(field_name)
        if profile is not None and profile.values:
            value = self.rng.choice(profile.values)
            if isinstance(value, str) and value:
                shape = self.rng.random()
                if shape < 0.30:
                    return f"{value}%"
                if shape < 0.50:
                    return f"%{value}%"
                if shape < 0.70:
                    return f"{value[: max(1, len(value) // 2)]}%"
                if shape < 0.85:
                    replaceable = [character for character in value if character not in "%_"]
                    if replaceable:
                        return value.replace(self.rng.choice(replaceable), "_", 1)
                if len(value) > 1:
                    return f"%{value[-1]}"
        return self.rng.choice(("%", "_", "a%", "%a", "z%"))

    def _field_type(self, declared: str) -> str:
        """Declared type, folded to one the random pools can serve."""
        if declared in OPERATORS_BY_TYPE:
            return declared
        if "int" in declared:
            return "int"
        return "string"

    def _value(self, field_name: str, field_type: str) -> Any:
        """A filter literal: observed, one step from observed, a sentinel, or opt-in chaos.

        Profiled values dominate because a filter that matches nothing by accident teaches
        nothing about the search path; the sentinels stay in the mix because they are what
        exercises the parser and the escaping layer. Literal chaos is a separate opt-in stream so
        its extra draws cannot shift the baseline workload.
        """
        chaos_rng = self.literal_rng or self.rng
        if self.literal_chaos_rate > 0 and chaos_rng.random() < self.literal_chaos_rate:
            self.last_literal_chaos = True
            return self.chaos_value(field_type, chaos_rng)
        profile = self.state.columns.get(field_name)
        if profile is not None and profile.values and self.rng.random() < OBSERVED_VALUE_RATE:
            if self.rng.random() < 0.7:
                return self.rng.choice(profile.values)
            return self.neighbor(profile, field_type)
        return self.sentinel(field_type)

    def neighbor(self, profile: ColumnProfile, field_type: str) -> Any:
        """A value just inside, just outside, or next to something the column holds."""
        value = self.rng.choice(profile.values)
        if field_type == "int" and isinstance(value, int) and not isinstance(value, bool):
            options: list[Any] = [value - 1, value + 1, value + 2, value - 2, value * 2]
            if profile.maximum is not None:
                options.append(profile.maximum + 1)
            if profile.minimum is not None:
                options.append(profile.minimum - 1)
            return self.rng.choice(options)
        if field_type == "string" and isinstance(value, str):
            if not value:
                return self.rng.choice(("a", "0", "%", "_"))
            return self.rng.choice(
                [
                    value + "x",
                    value[:-1] or value + "x",
                    value.upper(),
                    value.lower(),
                    value[: max(1, len(value) // 2)],
                    f"%{value}%",
                    f"{value}_",
                ]
            )
        if field_type == "bool" and isinstance(value, bool):
            return not value
        return value

    def sentinel(self, field_type: str) -> Any:
        """The static awkward-value pools: what the data does not hold, but the parser must face."""
        if field_type == "bool":
            return self.rng.choice((True, False))
        if field_type == "int":
            if self.rng.random() < 0.6:
                return self.rng.choice(INT_VALUES)
            return self.rng.randint(-(2**31), 2**31 - 1)
        if self.rng.random() < 0.5:
            return self.rng.choice(STRING_VALUES)
        return self.text(max_words=2)

    def chaos_value(self, field_type: str, rng: random.Random) -> Any:
        """A literal from the opt-in adversarial corpus."""
        if field_type == "bool":
            return rng.choice((True, False))
        if field_type == "int":
            return rng.choice(INT_VALUES)
        return rng.choice(CHAOS_STRINGS)

    # -- filter templates --------------------------------------------------------------------
    def filter_template(self, item: FilterExpression) -> FilterTemplate | None:
        """One or two leaves to send as typed ``exprParams`` values, or ``None``.

        Measured on Milvus 3.0.3 (``scripts/probe_milvus_expr_params.py``): a ``{name}``
        placeholder may stand where a literal may -- the right side of a comparison, an
        ``in``/``not in`` list, a ``like`` pattern -- and the value is bound as a typed value rather
        than parsed as expression text. Which leaves are eligible is the backend's declaration, so
        this draw never picks an ``is null`` leaf or a leaf the backend cannot template.

        The slots are indices into :func:`~vdbsmith.expressions.iter_leaves`, the same traversal
        the adapter renders with; the values are *not* stored here because the adapter derives them
        from the leaf, which keeps the canonical tree authoritative.
        """
        spec = self.vocabulary.filter_template
        if spec is None:
            return None
        rng = self.template_rng or self.family_rng or self.rng
        if rng.random() >= self.expr_param_rate * self._weight(DIMENSION_EXPR_PARAMS):
            return None
        candidates = [
            index
            for index, leaf in enumerate(iter_leaves(item))
            if leaf_capability(leaf) in spec.templatable
            and not (isinstance(leaf, InSet) and not leaf.values)
        ]
        if not candidates:
            return None
        count = min(len(candidates), rng.randint(1, 2))
        chosen = sorted(rng.sample(candidates, count))
        return FilterTemplate(
            tuple(TemplateSlot(index, f"p{order}") for order, index in enumerate(chosen))
        )

    # -- text --------------------------------------------------------------------------------
    def text(self, max_words: int = 4, rng: random.Random | None = None) -> str:
        """A random natural-language component, occasionally an awkward one."""
        draw = rng or self.rng
        roll = draw.random()
        if roll < 0.12:
            return ""
        if roll < 0.20:
            return "".join(draw.choice(string.printable) for _ in range(draw.randint(1, 64)))
        words = [draw.choice(TEXT_WORDS) for _ in range(draw.randint(1, max_words))]
        return " ".join(words)

    # -- search parameters -------------------------------------------------------------------
    def search_params(self) -> dict[str, Any]:
        """The state's parameters plus a few random ones, drawn from the backend's own pool.

        Random keys are drawn without replacement so a query never carries the same parameter
        twice. A range pair is always emitted in the order the metric accepts: the backend's
        vocabulary names the two parameters and which order similarity metrics need, so the pair
        is *derived* rather than drawn independently, and every pair is one the backend searches
        with instead of rejecting.

        Whether a query may carry a rejected pair instead is decided once per query by
        :attr:`reversed_range_rate`, which is ``0.0`` by default: a rejected pair is the one
        combination that cannot test the search path.
        """
        params = dict(self.state.search_params)
        chaos_rng = self.search_chaos_rng or self.rng
        if self.search_chaos_rate > 0 and chaos_rng.random() < self.search_chaos_rate:
            self.last_search_chaos = True
            return self.chaos_search_params()
        pool_names = list(self.vocabulary.search_param_pool)
        if self._enabled(DIMENSION_PARAMS):
            pool = pool_names + [name for name in self.extra_params if name not in pool_names]
        else:
            pool = []
        drawn = self.rng.sample(pool, min(self.rng.randint(0, 3), len(pool)))
        # One decision per query rather than one per parameter draw, so the rate applies to
        # queries: at 0.2 about a fifth of them are rejected-pair candidates, and only those
        # that actually carry a pair end up reversed.
        reversed_pair = self.rng.random() < self.reversed_range_rate
        for name in drawn:
            params[name] = self._value_for(name)
        spec = self.vocabulary.range_search
        if spec is not None:
            if spec.upper in params:
                # Covers every source of the pair: a drawn upper bound, an independently drawn
                # lower bound (replaced, since only the derived one is ordered), and a pair
                # inherited from the configured state parameters.
                params[spec.lower] = self._lower_for(spec, params[spec.upper], reversed_pair)
            elif spec.lower in params:
                # A lower bound on its own is the known one-sided radius bug; always derive the
                # matching upper bound before the request is sent.
                params[spec.upper] = self._upper_for(spec, params[spec.lower], reversed_pair)
        return params

    def chaos_search_params(self) -> dict[str, Any]:
        """A valid but unusual combination of index parameters and a range pair."""
        rng = self.search_chaos_rng or self.rng
        params = dict(self.state.search_params)
        pool = list(self.vocabulary.search_param_pool)
        if pool:
            count = rng.randint(2, min(4, len(pool)))
            for name in rng.sample(pool, count):
                params[name] = self._value_for(name)
        spec = self.vocabulary.range_search
        if spec is not None:
            upper = rng.choice((0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0))
            params[spec.upper] = upper
            params[spec.lower] = self._lower_for(spec, upper)
        return params

    def _lower_for(self, spec: RangeSearchSpec, upper_value: float, reversed_pair: bool = False) -> float:
        """The range parameter on the side of the upper bound that the metric requires.

        Satisfiable by construction: the lower bound is strictly below the upper one when the
        metric needs that -- a fraction of it when it is positive, a step below it otherwise, since
        an upper bound of ``0`` still requires a strictly smaller lower bound -- and strictly above
        it when the metric needs the opposite. ``reversed_pair`` returns the side the backend
        rejects, which is how a run can still aim at the validator deliberately.
        """
        similarity = self.vocabulary.similarity(self.state.metric)
        below = spec.lower_below_upper(bool(similarity)) if similarity is not None else True
        if reversed_pair:
            below = not below
        if below and upper_value > 0:
            # Scaled towards the upper bound instead of offset, so the pair stays in the range a
            # real query would use; a fraction below 1 is strictly below by construction.
            return round(upper_value * self.rng.choice(RADIUS_FRACTIONS), 6)
        step = self.rng.choice(RADIUS_STEPS)
        return round(upper_value - step if below else upper_value + step, 6)

    def _upper_for(self, spec: RangeSearchSpec, lower_value: float, reversed_pair: bool = False) -> float:
        """Derive the matching upper bound when only ``radius`` was drawn."""
        similarity = self.vocabulary.similarity(self.state.metric)
        below = spec.lower_below_upper(bool(similarity)) if similarity is not None else True
        if reversed_pair:
            below = not below
        step = max(0.1, abs(lower_value) * 0.25)
        return round(lower_value + step if below else lower_value - step, 6)

    def _value_for(self, name: str) -> Any:
        pool = self.vocabulary.search_param_pool
        if name in pool:
            return self.rng.choice(pool[name])
        # A backend-specific parameter name the caller supplied: give it any random value.
        return self.rng.choice((0, 1, 10, True, False, "x"))

    # -- grouping -------------------------------------------------------------------------------
    def group_axes(self) -> tuple[str, int, bool] | None:
        """``(field, group_size, strict)`` when this draw is a grouping search, else ``None``.

        Measured on Milvus 3.0.3 (``scripts/probe_milvus_grouping.py``): ``group_size`` must be a
        positive integer up to the server's configured max (measured 10), ``limit`` counts groups,
        ``offset`` skips groups, and strict mode is the one whose page shape is predictable -- the
        non-strict fill rule came out opaque, so the draw favours strict for the oracle's sake.
        """
        spec = self.vocabulary.group_by
        if spec is None or not self.state.scalar_fields:
            return None
        candidates = [
            name for name, field_type in self.state.scalar_fields.items() if spec.allows_field(field_type)
        ]
        if not candidates:
            return None
        rng = self.family_rng or self.rng
        if rng.random() >= self.group_rate * self._weight(DIMENSION_GROUP_BY):
            return None
        field = rng.choice(candidates)
        size_bound = spec.draw_size_max()
        size = 1 if size_bound is None else rng.randint(1, size_bound)
        # A backend whose group_size is best-effort (Qdrant) has no strict mode, so the draw must
        # not invent one; the strict-size oracle then has nothing to check and stays silent.
        strict = rng.random() < 0.8 if spec.supports_strict else False
        return field, size, strict

    def group_limit(self, group_size: int) -> int:
        """A group count: inside the search top-k domain, and near the collection's group count."""
        rng = self.family_rng or self.rng
        ceiling = self.vocabulary.limit_ceiling() or 16384
        groups = max(1, self.state.row_count // max(1, group_size))
        return rng.randint(1, min(ceiling, max(1, groups), 100))

    def group_order_by(self) -> tuple[OrderByField, ...]:
        """Optionally order groups by a scalar field of each group's top entity."""
        spec = self.vocabulary.group_by
        if spec is not None and not spec.supports_order_by:
            return ()
        rng = self.family_rng or self.rng
        if rng.random() < 0.5:
            return ()
        candidates = [name for name, kind in self.state.scalar_fields.items() if kind != "bool"]
        if not candidates:
            return ()
        return (OrderByField(rng.choice(candidates), rng.choice(("asc", "desc"))),)

    def group_offset(self, group_limit: int) -> int | None:
        """An optional page offset for a grouped query, in *groups* (measured).

        Kept inside the same combined window the plain search enforces, since the backend
        validates ``offset + limit`` before grouping is applied (measured on 3.0.1 for the
        plain search; the grouped form shares the same top-k validator).
        """
        spec = self.vocabulary.group_by
        if spec is not None and not spec.supports_offset:
            return None
        rng = self.family_rng or self.rng
        if rng.random() >= 0.25:
            return None
        bound = self.vocabulary.offset_budget()
        if bound is None:
            return None
        room = bound - group_limit
        if room < 1:
            return None
        return rng.randint(1, min(room, max(1, self.state.row_count)))

    # -- hybrid -------------------------------------------------------------------------------
    def hybrid(self) -> tuple[tuple[HybridSubRequest, ...], RerankSpec, int | None] | None:
        """A hybrid request's content, or ``None`` when the draw or the schema says not hybrid.

        Measured on Milvus 3.0.3 (``scripts/probe_milvus_hybrid.py``): sub data is a dense vector
        or, on a BM25 function field, raw text; every sub shares nq=1; the rerank block is
        required; ``rrf`` takes ``k`` in ``(0, 16384)`` exclusive; ``weighted`` takes one weight
        per sub in ``[0, 1]``; and the top-level limit is optional -- missing means the
        deduplicated union.
        """
        spec = self.vocabulary.hybrid_search
        sources = list(self.state.vector_fields)
        fts = self.vocabulary.full_text_search
        if fts is not None and fts.source_is_field:
            sources.extend(sorted(name for name in self.state.text_sources if name not in sources))
        else:
            sources.extend(sorted(name for name in self.state.text_vector_fields if name not in sources))
        if spec is None or len(sources) < 2:
            return None
        rng = self.family_rng or self.rng
        if rng.random() >= self.hybrid_rate * self._weight(DIMENSION_HYBRID):
            return None
        count = rng.randint(2, min(3, len(sources)))
        subs = tuple(self.sub_request(name, rng) for name in rng.sample(sources, count))
        strategy = rng.choice(tuple(spec.rerankers))
        params: dict[str, Any] = {}
        if strategy == "rrf":
            params["k"] = rng.choice(spec.rrf_k_pool)
        elif "weights" in spec.rerankers.get(strategy, frozenset()):
            raw = [rng.uniform(0.2, 1.0) for _ in subs]
            total = sum(raw)
            params["weights"] = [round(weight / total, 4) for weight in raw]
        rerank = RerankSpec(strategy=strategy, params=params)
        union = sum(sub.limit for sub in subs)
        # The top-level limit is optional on the wire; the model uses None for "leave it out".
        # A backend that prefetches before fusing (Qdrant) needs every prefetch to cover the main
        # page, so the drawn top is bounded by the smallest sub-limit. The number of RNG draws is
        # unchanged, which keeps the stream contract intact.
        top_bound = union
        if spec.prefetch_covers_page and subs:
            top_bound = min(union, min(sub.limit for sub in subs))
        top: int | None = None if rng.random() < 0.2 else rng.randint(1, max(1, top_bound))
        return subs, rerank, top

    def sub_request(self, field: str, rng: random.Random) -> HybridSubRequest:
        """One sub-search: dense data for a vector field, raw text for a BM25 function field."""
        fts = self.vocabulary.full_text_search
        if field in self.state.text_vector_fields or (
            fts is not None and fts.source_is_field and field in self.state.text_sources
        ):
            data: list[float] | str = self.text(max_words=3, rng=rng)
        else:
            data = self.vector(self.state.vector_fields[field], rng)
        spec = self.vocabulary.hybrid_search
        ceiling = spec.sub_limit_max if spec is not None else None
        floor = spec.sub_limit_min if spec is not None else 1
        upper = min(ceiling or 16384, max(1, self.state.row_count), 50)
        limit = rng.randint(min(floor, upper), max(1, upper))
        sub_filter: FilterExpression | None = None
        if self.supports_filter and self.state.scalar_fields and rng.random() < 0.2:
            name = rng.choice(list(self.state.scalar_fields))
            kind = self._field_type(self.state.scalar_fields[name])
            value: Any = (
                rng.choice(INT_VALUES)
                if kind == "int"
                else rng.choice(STRING_VALUES)
                if kind == "string" and rng.random() < 0.5
                else rng.choice((True, False)) if kind == "bool" else self.text(max_words=2, rng=rng)
            )
            sub_filter = Filter(name, rng.choice(OPERATORS_BY_TYPE[kind]), value)
        return HybridSubRequest(
            anns_field=field,
            data=data,
            limit=limit,
            filter=sub_filter,
            search_params={},
        )

    # -- faceted search ---------------------------------------------------------------------
    def full_text_search(self) -> tuple[str, str, str, int, int | None] | None:
        """A BM25 query, or ``None`` when this query is not one.

        Returns ``(query_text, source_field, sparse_field, limit, offset)``. When the run profiled
        a text field, the text is one to three real tokens from that field's token index and the
        limit is drawn around the exact document frequency (``df-1``, ``df``, ``df+1``), which is
        what makes the count/set-equality checks decidable. A small share carries an offset, which
        feeds the cross-response window check. Without a profile the draw falls back to the
        configured text sources and a generic text; the oracle then stays silent.
        """
        if self.fts_rate <= 0:
            return None
        spec = self.vocabulary.full_text_search
        if spec is None:
            return None
        rng = self.fts_rng or self.family_rng or self.rng
        if rng.random() >= self.fts_rate * self._weight(DIMENSION_FTS):
            return None
        profiles = [
            profile
            for profile in self.state.text_profiles.values()
            if profile.sparse_field and profile.token_ids
        ]
        if profiles:
            profile = rng.choice(profiles)
            tokens = sorted(profile.token_ids)
            count = min(len(tokens), rng.choice((1, 1, 1, 2, 3)))
            chosen = tuple(rng.sample(tokens, count))
            text = " ".join(chosen)
            union = profile.union(chosen)
            df = max(1, len(union))
            limit = rng.choice((max(1, df - 1), df, min(16384, df + 1)))
            offset = None
            if rng.random() < 0.2 and limit < 16384:
                offset = rng.randint(1, min(16384 - limit, max(1, df)))
            return text, profile.field, profile.sparse_field, limit, offset
        sources = [
            (source, sparse)
            for source, sparse in self.state.text_sources.items()
            if sparse
        ]
        if not sources:
            return None
        source, sparse = rng.choice(sources)
        text = self.text(max_words=3, rng=rng) or "wireless"
        limit = rng.choice((1, 5, 10, 100))
        offset = rng.randint(1, 20) if rng.random() < 0.2 else None
        return text, source, sparse, limit, offset

    def analyzer(
        self,
    ) -> tuple[tuple[str, ...], str | None, str | None, bool, bool] | None:
        """One analyzer request, or ``None`` when this query is not one.

        Returns ``(texts, field_name, analyzer_params, with_detail, with_hash)``. The family uses
        its own RNG stream and checks its rate before touching that stream, so ``rate = 0`` consumes
        nothing -- enabling it cannot shift any other family's draws.

        The selector is a field name when the schema declares analysed fields, otherwise an inline
        analyzer config from the vocabulary. Both are wire-valid; sending both is refused by the
        server, which is why exactly one is chosen.
        """
        if self.analyzer_rate <= 0:
            return None
        spec = self.vocabulary.analyzer
        if spec is None:
            return None
        rng = self.analyzer_rng or self.family_rng or self.rng
        if rng.random() >= self.analyzer_rate * self._weight(DIMENSION_ANALYZER):
            return None
        scalar_values = [
            str(value)
            for profile in self.state.columns.values()
            for value in profile.values[:20]
        ]
        count = rng.choice((1, 1, 1, 2, 3))
        texts = [rng.choice(ANALYZER_TEXTS)]
        for _ in range(count - 1):
            if scalar_values and rng.random() < 0.25:
                texts.append(rng.choice(scalar_values))
            else:
                texts.append(rng.choice(ANALYZER_TEXTS))
        field_name = None
        analyzer_params = None
        if self.state.text_fields and spec.supports_field_name and rng.random() < 0.5:
            field_name = rng.choice(self.state.text_fields)
        elif spec.analyzer_params:
            analyzer_params = rng.choice(spec.analyzer_params)
        with_detail = bool(spec.supports_detail and rng.random() < 0.5)
        with_hash = bool(spec.supports_hash and rng.random() < 0.3)
        return tuple(texts), field_name, analyzer_params, with_detail, with_hash

    def search_aggregation(self, nq: int = 1) -> SearchAggregation | None:
        """A bucket plan for this draw, or ``None`` when the family did not fire.

        Measured on Milvus 3.0.3 (``scripts/probe_milvus_search_agg*.py``): ``size`` counts buckets
        and may exceed the distinct-value count, ``topHits.size`` is the *per-bucket* window --
        a bucket's ``count`` is capped by it, so a window at least as large as the biggest group
        is what makes the count the group's real cardinality -- ``order`` takes ``_key`` or a
        metric alias, and the endpoint's entry budget covers ``nq`` and the nested level's bucket
        count as well (see :meth:`vdbsmith.models.SearchAggregation.entries`). The draw
        therefore sizes the window from the profiled group sizes and from the budget left after
        the bucket and sub-bucket counts: sometimes saturating (the regime where the
        cross-endpoint recomputation is exact), sometimes deliberately truncating (the regime
        where only the shape and arithmetic checks apply).
        """
        spec = self.vocabulary.search_aggregation
        if spec is None or not self.state.scalar_fields:
            return None
        rng = self.search_agg_rng or self.family_rng or self.rng
        if rng.random() >= self.search_agg_rate * self._weight(DIMENSION_SEARCH_AGG):
            return None
        candidates = [
            name for name, kind in self.state.scalar_fields.items() if kind != "bool"
        ] or list(self.state.scalar_fields)
        fields = [rng.choice(candidates)]
        if len(candidates) > 1 and rng.random() < 0.25:
            fields.append(rng.choice([name for name in candidates if name != fields[0]]))
        profile = self.state.columns.get(fields[0])
        distinct = len(profile.counts) if profile is not None and profile.counts else None
        largest = max(profile.counts.values()) if profile is not None and profile.counts else None
        sub = None
        if len(candidates) > len(fields) and rng.random() < 0.3:
            sub = self._aggregation_sub(rng, spec, candidates, fields)
        sub_size = sub.size if sub is not None else 1
        exact_room = spec.entry_budget // max(1, nq)
        # Half of the draws that can afford it aim at the regime the cross-endpoint replay needs:
        # a page at least as wide as the key space and a window at least as large as the biggest
        # group. Without such draws the exact check would almost never fire, because an arbitrary
        # page or window truncates some bucket legitimately.
        if (
            len(fields) == 1
            and sub is None
            and distinct
            and largest
            and (distinct + 3) * largest <= exact_room
            and rng.random() < 0.5
        ):
            size = distinct + rng.randint(0, 3)
            ceiling = max(1, exact_room // size)
            window = (
                largest
                if ceiling < largest
                else rng.randint(largest, max(largest, min(ceiling, largest * 2)))
            )
        else:
            size = self._aggregation_size(rng, distinct)
            # Budget: the endpoint counts `nq * size * window * (sub.size or 1)` at this level and
            # `nq * size * sub.size * sub.window` at the nested one, against a single cap.
            if nq * size * sub_size > spec.entry_budget:
                size = max(1, spec.entry_budget // max(1, nq * sub_size))
            room = max(1, spec.entry_budget // max(1, nq * size * sub_size))
            window = self._aggregation_window(rng, room, largest)
        if sub is not None:
            sub_room = max(1, spec.entry_budget // max(1, nq * size * sub.size))
            sub_window = min(sub.hit_limit(), sub_room)
            sub = replace(
                sub,
                top_hits=AggregationTopHits(
                    size=sub_window,
                    sort=sub.top_hits.sort if sub.top_hits is not None else (),
                ),
            )
        metrics = self._aggregation_metrics(rng, spec, fields)
        return SearchAggregation(
            fields=tuple(fields),
            size=size,
            metrics=metrics,
            order=self._aggregation_order(rng, spec, metrics),
            top_hits=AggregationTopHits(size=window, sort=self._aggregation_sorts(rng)),
            sub=sub,
        )

    @staticmethod
    def _aggregation_size(rng: random.Random, distinct: int | None) -> int:
        """How many buckets to ask for: usually a page smaller than the key space, sometimes over."""
        if not distinct:
            return rng.randint(1, 12)
        roll = rng.random()
        if roll < 0.2:
            return rng.randint(1, max(1, min(3, distinct)))
        if roll < 0.45:
            # Over the distinct count: the endpoint returns every group and the page is not the
            # thing being truncated, which is the regime the exact recomputation needs.
            return distinct + rng.randint(0, 5)
        return max(1, min(distinct, rng.randint(2, 12)))

    @staticmethod
    def _aggregation_window(rng: random.Random, room: int, largest: int | None) -> int:
        """How many entities each bucket aggregates, inside the room the budget left for it."""
        room = max(1, room)
        if largest and largest <= room and rng.random() < 0.6:
            # Saturating: every bucket can hold its whole group.
            return rng.randint(largest, max(largest, min(room, largest * 2)))
        ceiling = max(1, min(room, largest or 10))
        return rng.randint(1, ceiling)

    def _aggregation_metrics(
        self, rng: random.Random, spec: SearchAggregationSpec, fields: list[str]
    ) -> tuple[AggregationMetric, ...]:
        """Between zero and three named aggregates, each on a field that accepts its operator.

        Measured: ``sum``/``avg`` over a string field are refused ("aggregation operator sum does
        not support ..."), while ``min``/``max`` are accepted there.
        """
        numeric = [
            name for name in fields if self.state.scalar_fields.get(name) in ("int", "float")
        ]
        metrics: list[AggregationMetric] = []
        for index in range(rng.randint(0, 3)):
            field = rng.choice(numeric if numeric and rng.random() < 0.75 else fields)
            kind = self.state.scalar_fields.get(field)
            ops = sorted(
                op
                for op in spec.operators
                if op not in spec.numeric_operators or kind in ("int", "float")
            )
            if not ops:
                continue
            metrics.append(AggregationMetric(alias=f"m{index}", op=rng.choice(ops), field=field))
        return tuple(metrics)

    def _aggregation_sorts(self, rng: random.Random) -> tuple[AggregationSort, ...]:
        """Zero to two per-bucket hit orderings (a lexicographic sequence when there are two)."""
        if rng.random() >= 0.4:
            return ()
        pool = [
            name for name, kind in self.state.scalar_fields.items() if kind != "bool"
        ] or list(self.state.scalar_fields)
        count = 1 if len(pool) < 2 or rng.random() < 0.7 else 2
        return tuple(
            AggregationSort(field, rng.choice(("asc", "desc")))
            for field in rng.sample(pool, min(count, len(pool)))
        )

    @staticmethod
    def _aggregation_order(
        rng: random.Random, spec: SearchAggregationSpec, metrics: tuple[AggregationMetric, ...]
    ) -> tuple[AggregationOrder, ...]:
        """Optionally order the buckets, by the bucket key or by one of this level's metrics."""
        if rng.random() >= 0.35:
            return ()
        keys = [spec.key_alias, *(metric.alias for metric in metrics)]
        return (AggregationOrder(rng.choice(keys), rng.choice(("asc", "desc"))),)

    def _aggregation_sub(
        self,
        rng: random.Random,
        spec: SearchAggregationSpec,
        candidates: list[str],
        parent_fields: list[str],
    ) -> SearchAggregation:
        """One nested bucket level over a field the parent does not already bucket by."""
        field = rng.choice([name for name in candidates if name not in parent_fields])
        metrics: tuple[AggregationMetric, ...] = ()
        if self.state.scalar_fields.get(field) in ("int", "float") and rng.random() < 0.5:
            metrics = (
                AggregationMetric("sm", rng.choice(sorted(spec.numeric_operators)), field),
            )
        return SearchAggregation(
            fields=(field,),
            size=rng.randint(1, 5),
            metrics=metrics,
            top_hits=AggregationTopHits(size=rng.randint(1, 10)),
        )


#: Prefix of the collections a lifecycle stream creates. Recognisable on purpose: a leftover from
#: an interrupted run is identifiable, and a teardown knows what belongs to it.
LIFECYCLE_PREFIX = "vdbsmith_lc_"


@dataclass
class LifecycleDrawer:
    """Draw management operations from a state machine over the collections it created.

    A lifecycle stream is the second kind of workload: create a collection, seed it, index it,
    load it, compact it, drop it. The operations are not independent -- indexing a collection that
    does not exist, or inserting into a dropped one, measures nothing but the validator -- so the
    drawer keeps the state and only offers operations that are meaningful in it.

    Compaction is the one operation whose *precondition* is a shape rather than a flag: merging
    segments needs several sealed ones, so the drawer flushes between inserts and only offers
    compaction once two flushes have landed. Without that, every compaction is a no-op and the
    whole compactor path stays dark.

    The state also makes the stream finite: at most two collections exist at a time and a drop is
    always available, so a run cannot accumulate objects it never cleans up.
    """

    state: StateProfile
    vocabulary: Vocabulary
    rng: random.Random
    prefix: str = LIFECYCLE_PREFIX
    #: collection -> what is known about it (loaded, indexed, rows, segments, ids, alias).
    objects: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Scratch databases the stream created, dropped again at teardown.
    databases: set[str] = field(default_factory=set)
    #: Share of draws spent reading state back instead of advancing a lifecycle.
    free_rate: float = 0.35
    #: The database the collections live in; the management plane names it explicitly.
    database: str = "default"
    renames: int = 0
    #: Databases created in this run, so a name is never reused after a drop.
    databases_created: int = 0
    #: The ids the last deletion removed, so the engine can verify they are gone.
    last_delete_ids: list[int] = field(default_factory=list)
    created: int = 0
    next_row_id: int = 1
    #: The operation the last ``draw`` returned, until the engine confirms whether it landed.
    pending: tuple[OpKind, str, dict[str, Any]] | None = None

    def due(self, rate: float) -> bool:
        """Whether this query is a lifecycle operation instead. ``rate = 0`` consumes nothing."""
        if rate <= 0 or self.vocabulary.lifecycle is None:
            return False
        return self.rng.random() < rate

    #: Operations that address the catalog or a database rather than one collection.
    _GLOBAL_OPS = frozenset(
        {
            OpKind.LIST_COLLECTIONS,
            OpKind.LIST_DATABASES,
            OpKind.DESCRIBE_DATABASE,
            OpKind.ALTER_DATABASE,
            OpKind.CREATE_DATABASE,
            OpKind.DROP_DATABASE,
        }
    )

    def draw(self) -> QuerySpec | None:
        """One management request: the next lifecycle step, or a read of the current state.

        The two halves are complementary. Advancing the plan is what creates the work a backend can
        only do at a particular point in a collection's life -- a delete needs sealed segments, a
        compaction needs the delete, a load state only exists after the load. Reading the state back
        is what makes those transitions observable, and it is also where the enumerating and
        catalog operations live. A stream that only did the first would never report what it built;
        one that only did the second would never build anything.
        """
        spec = self.vocabulary.lifecycle
        if spec is None:
            return None
        if self.objects and self.rng.random() >= self.free_rate:
            staged = self._staged_query()
            if staged is not None:
                return staged
        candidates = [operation for operation in self._candidates() if operation in spec.ops]
        if not candidates:
            return None
        operation = OpKind(self.rng.choice(candidates))
        if operation in self._GLOBAL_OPS or operation is OpKind.CREATE_COLLECTION:
            # Neither addresses an existing collection: the name is allocated in _compose.
            return self._compose(operation, "")
        collection = self._pick(operation)
        if collection is None:
            return None
        return self._compose(operation, collection)

    def _staged_query(self) -> QuerySpec | None:
        """The next step of the least-finished collection's lifecycle."""
        name = self._least_advanced()
        if name is None:
            return None
        operation = self._next_step(self.objects[name])
        spec = self.vocabulary.lifecycle
        if spec is None or operation.value not in spec.ops:
            return None
        return self._compose(operation, name)

    def _least_advanced(self) -> str | None:
        if not self.objects:
            return None
        return min(self.objects, key=lambda name: (self.objects[name].get("ops", 0), name))

    def _next_step(self, flags: dict[str, Any]) -> OpKind:
        """What this collection's lifecycle still needs, given what it has already done.

        Derived from the observed state rather than from a stage counter, so a refused operation
        (which rolls the state back) is simply asked for again, and a collection that was created
        but never seeded resumes at the seed instead of at the next planned step. The capability
        flags on ``LifecycleSpec`` decide which steps exist for this backend.
        """
        spec = self.vocabulary.lifecycle
        supports_flush = bool(spec and spec.supports_flush)
        supports_load = bool(spec and spec.supports_load)
        supports_index = bool(spec and spec.supports_index)
        supports_partitions = bool(spec and spec.supports_partitions)
        supports_compaction = bool(spec and spec.supports_compaction)
        supports_aliases = bool(spec and spec.supports_aliases)
        supports_release = bool(spec and spec.supports_release)
        if flags.get("abandoned"):
            if supports_release and flags.get("loaded"):
                return OpKind.RELEASE
            return OpKind.DROP_COLLECTION
        if supports_flush and flags.get("needs_flush"):
            return OpKind.FLUSH
        if int(flags.get("sealed", 0)) < 2:
            return OpKind.INSERT
        if supports_index and not flags.get("indexed"):
            return OpKind.CREATE_INDEX
        if supports_load and not flags.get("loaded"):
            return OpKind.LOAD
        if supports_partitions and not flags.get("partitions"):
            return OpKind.CREATE_PARTITION
        if supports_partitions and not flags.get("partition_loaded") and not flags.get("partition_done"):
            return OpKind.LOAD_PARTITION
        if not flags.get("upserted"):
            return OpKind.UPSERT
        if not flags.get("deleted"):
            return OpKind.DELETE
        if supports_flush and flags.get("needs_flush"):
            return OpKind.FLUSH
        if supports_compaction and not flags.get("compacted"):
            return OpKind.COMPACT
        if supports_aliases and flags.get("alias"):
            # An alias pins the collection: it has to go before the release/drop steps.
            return OpKind.DROP_ALIAS
        if supports_partitions and flags.get("partition_loaded"):
            return OpKind.RELEASE_PARTITION
        if supports_release and flags.get("loaded"):
            return OpKind.RELEASE
        if supports_partitions and flags.get("partitions"):
            return OpKind.DROP_PARTITION
        return OpKind.DROP_COLLECTION

    def _compose(self, operation: OpKind, collection: str) -> QuerySpec | None:
        """Build and record one request; the payload rules live in one place."""
        args: list[tuple[str, Any]] = []
        if operation is OpKind.LIST_DATABASES:
            args = []
        elif operation is OpKind.LIST_COLLECTIONS:
            args = [("dbName", self.database)]
        elif operation is OpKind.DESCRIBE_DATABASE:
            if not self.databases:
                return None
            args = [("dbName", self.rng.choice(sorted(self.databases)))]
        elif operation is OpKind.ALTER_DATABASE:
            if not self.databases:
                return None
            args = [
                ("dbName", self.rng.choice(sorted(self.databases))),
                ("properties", {"database.replica.number": "1"}),
            ]
        elif operation is OpKind.CREATE_DATABASE:
            # The counter, not the live set: reusing a dropped name collided with a database the
            # server still had (measured: 28 x "database already exist").
            args = [("dbName", f"{self.prefix}db{self.databases_created + 1}")]
        elif operation is OpKind.DROP_DATABASE:
            if not self.databases:
                return None
            args = [("dbName", self.rng.choice(sorted(self.databases)))]
        elif operation is OpKind.CREATE_COLLECTION:
            collection = self._next_name()
            args = [("schema", self._schema())]
        else:
            flags = self.objects.get(collection)
            if flags is None:
                return None
            if operation is OpKind.INSERT:
                args = [("data", self._rows())]
            elif operation is OpKind.UPSERT:
                args = [("data", self._upsert_rows(flags))]
            elif operation is OpKind.DELETE:
                ids = list(flags.get("ids") or [])
                # Half the rows: a delete that removes one or two rows produces no compaction
                # work, so a "delete then compact" sequence would test nothing.
                ids = ids[: max(1, len(ids) // 2)]
                if not ids:
                    return None
                self.last_delete_ids = list(ids)
                args = [("filter", f"id in [{', '.join(str(value) for value in ids)}]")]
            elif operation is OpKind.CREATE_INDEX:
                args = [("indexParams", [self._index_param()])]
            elif operation is OpKind.CREATE_PARTITION:
                args = [("partitionName", f"{collection}_p")]
            elif operation in (OpKind.CREATE_ALIAS, OpKind.DROP_ALIAS):
                args = [("aliasName", self._alias_name(collection))]
            elif operation is OpKind.RENAME_COLLECTION:
                args = [("newCollectionName", self._next_rename(collection))]
            elif operation is OpKind.ALTER_COLLECTION_PROPERTIES:
                args = [("properties", {"mmap.enabled": bool(self.rng.getrandbits(1))})]
            elif operation in (OpKind.DESCRIBE_INDEX, OpKind.DROP_INDEX):
                args = [("indexName", self._index_name(collection))]
            elif operation is OpKind.DROP_PARTITION:
                args = [("partitionName", self.rng.choice(sorted(flags["partitions"])))]
            elif operation is OpKind.LOAD_PARTITION:
                args = [("partitionNames", [self.rng.choice(sorted(flags["partitions"]))])]
            elif operation is OpKind.RELEASE_PARTITION:
                args = [("partitionNames", [flags.get("partition_loaded")])]
            elif operation is OpKind.ADD_COLLECTION_FIELD:
                args = [
                    (
                        "schema",
                        {
                            # The endpoint takes one field description, not a field list: the
                            # request struct reads schema.fieldName directly (measured: 1802 when
                            # a list is sent).
                            "fieldName": "extra_note",
                            "dataType": "Int64",
                            "nullable": True,
                            "defaultValue": 0,
                        },
                    )
                ]

        self.pending = (operation, collection, dict(args))
        self._advance(operation, collection, dict(args))
        return QuerySpec(
            query_id="",
            kind=QueryKind.LIFECYCLE,
            phase=Phase.RANDOM,
            collection=collection,
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            op=operation.value,
            op_args=tuple(args),
        )

    def confirm(self, succeeded: bool) -> None:
        """Apply or roll back the state change of the last drawn operation.

        The drawer has to decide the state *before* a request is sent, but a management call can
        still be refused (a rate limiter, a rejected schema). Without this feedback the next
        operation would be built on a collection that does not exist, and the run would measure
        the validator instead of the lifecycle.
        """
        pending, self.pending = self.pending, None
        if pending is None or succeeded:
            return
        operation, collection, args = pending
        if operation is OpKind.CREATE_COLLECTION:
            self.objects.pop(collection, None)
            return
        if operation is OpKind.CREATE_DATABASE:
            self.databases.discard(str(args.get("dbName", "")))
            return
        if operation is OpKind.DROP_DATABASE:
            self.databases.add(str(args.get("dbName", "")))
            return
        if operation is OpKind.DROP_COLLECTION:
            # The object was removed when the drop was drawn; a refused drop has to put it
            # back, or the teardown forgets it and the collection outlives the run.
            self.objects[collection] = self._blank()
            return
        flags = self.objects.get(collection)
        if flags is None:
            return
        elif operation is OpKind.CREATE_INDEX:
            flags["indexed"] = False
        elif operation is OpKind.LOAD:
            flags["loaded"] = False
        elif operation is OpKind.CREATE_ALIAS:
            flags["alias"] = False
        elif operation is OpKind.DROP_ALIAS:
            flags["alias"] = True
        elif operation is OpKind.INSERT:
            flags["rows"] = max(0, int(flags.get("rows", 0)) - 1)
        if operation is not OpKind.DROP_COLLECTION:
            flags["failures"] = int(flags.get("failures", 0)) + 1
            if flags["failures"] >= 3:
                # Something about this collection cannot be built here (a rejected schema, a
                # refused index). Keep retrying and the stream spends the run on one object,
                # so it stops evolving it and releases/drops it instead.
                flags["abandoned"] = True

    def teardown(self) -> list[QuerySpec]:
        """The drops that clear everything this stream still owns, in dependency order.

        Aliases first (an alias keeps a collection visible), then collections, then databases (a
        database cannot be dropped while it still holds one). Returning them as requests keeps the
        drawer free of I/O; the engine sends each through the same adapter and executor as any
        other operation, so a refusal is reported instead of swallowed.
        """
        queries: list[QuerySpec] = []
        for collection in sorted(self.objects):
            if self.objects[collection].get("alias"):
                queries.append(
                    self._query(OpKind.DROP_ALIAS, collection, [("aliasName", self._alias_name(collection))])
                )
        for collection in sorted(self.objects):
            queries.append(self._query(OpKind.DROP_COLLECTION, collection))
        for database in sorted(self.databases):
            queries.append(self._query(OpKind.DROP_DATABASE, "", [("dbName", database)]))
        self.objects.clear()
        self.databases.clear()
        self.pending = None
        return queries

    # -- state machine ----------------------------------------------------------------------

    def _candidates(self) -> list[str]:
        spec = self.vocabulary.lifecycle
        if spec is None:
            return []
        if not self.objects:
            return [OpKind.CREATE_COLLECTION.value]

        loaded = [name for name, flags in self.objects.items() if flags.get("loaded")]
        unloaded = [name for name, flags in self.objects.items() if not flags.get("loaded")]
        operations = [
            OpKind.DESCRIBE_COLLECTION.value,
            OpKind.HAS_COLLECTION.value,
            # Enumeration is always meaningful: it is how the state is read back.
            OpKind.LIST_COLLECTIONS.value,
            OpKind.LIST_DATABASES.value,
        ]
        operations += [OpKind.INSERT.value, OpKind.FLUSH.value]
        if any(flags.get("indexed") for flags in self.objects.values() if not flags.get("loaded")):
            operations.append(OpKind.LOAD.value)
        if any(not flags.get("indexed") for flags in self.objects.values()):
            operations.append(OpKind.CREATE_INDEX.value)
        if loaded:
            operations += [OpKind.RELEASE.value, OpKind.CREATE_PARTITION.value]
        # The operations whose precondition the drawer can check per collection. They are offered
        # when *some* object satisfies them and the target is chosen by the same predicate.
        for operation in (
            OpKind.COMPACT,
            OpKind.UPSERT,
            OpKind.DELETE,
            OpKind.TRUNCATE,
            OpKind.CREATE_ALIAS,
            OpKind.DROP_ALIAS,
            OpKind.GET_LOAD_STATE,
            OpKind.REFRESH_LOAD,
            OpKind.RENAME_COLLECTION,
            OpKind.ALTER_COLLECTION_PROPERTIES,
            OpKind.DESCRIBE_INDEX,
            OpKind.DROP_INDEX,
            OpKind.LIST_PARTITIONS,
            OpKind.DROP_PARTITION,
            OpKind.ADD_COLLECTION_FIELD,
            OpKind.COLLECTION_STATISTICS,
        ):
            if any(self._supports(operation, flags) for flags in self.objects.values()):
                operations.append(operation.value)
        if self.databases:
            # A database the stream owns can also be described and changed; those are the reads
            # that make a create/drop pair a lifecycle instead of two blind calls.
            operations += [
                OpKind.DROP_DATABASE.value,
                OpKind.DESCRIBE_DATABASE.value,
                OpKind.ALTER_DATABASE.value,
            ]
        else:
            operations.append(OpKind.CREATE_DATABASE.value)
        if len(self.objects) < 2:
            operations.append(OpKind.CREATE_COLLECTION.value)
        if unloaded:
            operations.append(OpKind.DROP_COLLECTION.value)
        return operations

    def _next_name(self) -> str:
        return f"{self.prefix}{self.created + 1:03d}"

    def _next_rename(self, collection: str) -> str:
        self.renames += 1
        return f"{collection}r{self.renames}"

    def _index_name(self, collection: str) -> str:
        return self.objects.get(collection, {}).get("index_name") or self._default_index_name()

    def _default_index_name(self) -> str:
        field = next(iter(self.state.vector_fields), "embedding")
        return f"{field}_lc"

    @staticmethod
    def _alias_name(collection: str) -> str:
        return f"{collection}_a"

    @staticmethod
    def _blank() -> dict[str, Any]:
        return {
            "loaded": False,
            "indexed": False,
            "rows": 0,
            "partitions": [],
            "sealed": 0,
            "upserted": False,
            "deleted": False,
            "compacted": False,
            "partition_loaded": None,
            "partition_done": False,
            "stats_stale": False,
            "ops": 0,
            "failures": 0,
            "abandoned": False,
            "ids": [],
            "alias": False,
        }

    def _pick(self, operation: OpKind) -> str | None:
        """A target that satisfies ``operation``'s precondition, or ``None``.

        The candidate list is a coarse filter -- it says which operations make sense somewhere in
        the stream -- while the target has to satisfy the operation itself. Without this split a
        second index was built on an already-indexed collection (rejected: "at most one distinct
        index is allowed per field"), and a load was aimed at a collection with no index at all.
        """
        eligible = [
            name for name in sorted(self.objects) if self._supports(operation, self.objects[name])
        ]
        return self.rng.choice(eligible) if eligible else None

    def _supports(self, operation: OpKind, flags: dict[str, Any]) -> bool:
        """Whether one collection can take one operation right now."""
        spec = self.vocabulary.lifecycle
        supports_load = bool(spec and spec.supports_load)
        supports_release = bool(spec and spec.supports_release)
        supports_partitions = bool(spec and spec.supports_partitions)
        supports_compaction = bool(spec and spec.supports_compaction)
        supports_aliases = bool(spec and spec.supports_aliases)
        if operation is OpKind.CREATE_INDEX:
            return bool(spec and spec.supports_index) and not flags.get("indexed")
        if operation is OpKind.LOAD:
            return supports_load and bool(flags.get("indexed")) and not flags.get("loaded")
        if operation is OpKind.RELEASE:
            return supports_release and bool(flags.get("loaded"))
        if operation is OpKind.DROP_COLLECTION:
            # An alias makes the collection undeletable (measured: 1100 "unable to drop
            # the collection ... because it has associated alias(es)"), so the alias has
            # to be dropped first and the drawer only offers the drop once it is gone.
            return not flags.get("loaded") and not flags.get("alias")
        if operation is OpKind.CREATE_PARTITION:
            return supports_partitions and len(flags.get("partitions") or []) < 2
        if operation is OpKind.COMPACT:
            # Two sealed segments are what makes a compaction do work instead of nothing.
            return supports_compaction and int(flags.get("sealed", 0)) >= 2
        if operation is OpKind.UPSERT:
            return bool(flags.get("ids"))
        if operation is OpKind.DELETE:
            # Deleting only produces compaction work once the rows it removes are in a sealed
            # segment: a delete on a growing segment is applied immediately and leaves no L0
            # task behind. The stream therefore flushes first and deletes after. A backend
            # without load has no loaded state to wait for.
            sealed = int(flags.get("sealed", 0)) >= 1 if (spec and spec.supports_flush) else True
            return (bool(flags.get("loaded")) or not supports_load) and bool(flags.get("ids")) and sealed
        if operation is OpKind.TRUNCATE:
            return (bool(flags.get("loaded")) or not supports_load) and bool(flags.get("ids"))
        if operation is OpKind.CREATE_ALIAS:
            return supports_aliases and bool(flags.get("indexed")) and not flags.get("alias")
        if operation is OpKind.DROP_ALIAS:
            return supports_aliases and bool(flags.get("alias"))
        if operation is OpKind.GET_LOAD_STATE:
            return supports_load and bool(flags.get("indexed"))
        if operation is OpKind.REFRESH_LOAD:
            return supports_load and bool(flags.get("loaded"))
        if operation is OpKind.RENAME_COLLECTION:
            # Renaming a loaded collection, or one behind an alias, is refused; the stream
            # renames only what it can safely continue to use under the new name.
            return not flags.get("loaded") and not flags.get("alias")
        if operation is OpKind.ALTER_COLLECTION_PROPERTIES:
            # Measured: "can not alter mmap properties if collection loaded". The property
            # this stream changes is a storage one, so the state machine releases first.
            return not flags.get("loaded")
        if operation is OpKind.INSERT:
            # An insert that is never flushed leaves its rows in a growing segment, where a
            # delete is applied immediately and produces no level-zero work. Inserting only
            # into a collection with no pending rows keeps the write/flush/delete/compact
            # sequence honest.
            return not flags.get("needs_flush")
        if operation is OpKind.ADD_COLLECTION_FIELD:
            # Schema evolution applies to a released collection, and one evolution per
            # collection is enough for the stream to demonstrate the capability.
            return not flags.get("loaded") and not flags.get("evolved")
        if operation is OpKind.DESCRIBE_INDEX:
            return bool(flags.get("indexed"))
        if operation is OpKind.DROP_INDEX:
            # Measured: "vector index cannot be dropped on loaded collection".
            return bool(flags.get("indexed")) and not flags.get("loaded")
        if operation is OpKind.LOAD_PARTITION:
            # A partition is loaded on its own once the collection is loaded; loading it
            # twice is meaningless, so the state machine remembers which one is in.
            return (
                supports_partitions
                and bool(flags.get("loaded"))
                and bool(flags.get("partitions"))
                and not flags.get("partition_loaded")
                and not flags.get("partition_done")
            )
        if operation is OpKind.RELEASE_PARTITION:
            return supports_partitions and bool(flags.get("partition_loaded"))
        if operation is OpKind.LIST_PARTITIONS:
            return supports_partitions and bool(flags.get("partitions"))
        if operation is OpKind.DROP_PARTITION:
            # Measured: "partition cannot be dropped, partition is loaded".
            return supports_partitions and bool(flags.get("partitions")) and not flags.get("loaded")
        return True

    def _advance(self, operation: OpKind, collection: str, args: dict[str, Any]) -> None:
        if operation is OpKind.CREATE_DATABASE:
            self.databases_created += 1
            self.databases.add(str(args.get("dbName", "")))
            return
        if operation is OpKind.DROP_DATABASE:
            self.databases.discard(str(args.get("dbName", "")))
            return
        if not collection:
            # Enumerating and database-scoped operations own no collection. Keeping them out of
            # the ledger matters: an empty key would later be picked as a target, and a rename of
            # it would invent a collection name that never existed.
            return
        flags = self.objects.setdefault(collection, self._blank())
        if operation is OpKind.CREATE_COLLECTION:
            self.created += 1
        elif operation is OpKind.INSERT:
            for row in args.get("data") or []:
                flags["ids"].append(row["id"])
            flags["rows"] = len(flags["ids"])
            if self.vocabulary.lifecycle is not None and not self.vocabulary.lifecycle.supports_flush:
                # A backend without flush has no growing/sealed distinction; count the insert
                # itself as a completed batch so the planner can move on after two inserts.
                flags["sealed"] = int(flags.get("sealed", 0)) + 1
                flags["needs_flush"] = False
            else:
                flags["needs_flush"] = True
        elif operation is OpKind.UPSERT:
            flags["upserted"] = True
        elif operation is OpKind.DELETE:
            removed = len((args.get("filter") or "").split(","))
            flags["ids"] = list(flags.get("ids") or [])[removed:]
            flags["rows"] = len(flags["ids"])
            flags["deleted"] = True
        elif operation is OpKind.TRUNCATE:
            flags["ids"] = []
            flags["rows"] = 0
            flags["stats_stale"] = True
        elif operation is OpKind.FLUSH:
            flags["sealed"] = int(flags.get("sealed", 0)) + 1
            flags["needs_flush"] = False
        elif operation is OpKind.COMPACT:
            flags["compacted"] = True
        elif operation is OpKind.CREATE_INDEX:
            flags["indexed"] = True
            params = args.get("indexParams") or []
            if params:
                flags["index_name"] = params[0].get("indexName")
        elif operation is OpKind.CREATE_PARTITION:
            name = str(args.get("partitionName", ""))
            flags["partitions"].append(name)
        elif operation is OpKind.LOAD_PARTITION:
            names = args.get("partitionNames") or [""]
            flags["partition_loaded"] = str(names[0])
        elif operation is OpKind.RELEASE_PARTITION:
            flags["partition_loaded"] = None
            flags["partition_done"] = True
        elif operation is OpKind.DROP_PARTITION:
            name = str(args.get("partitionName", ""))
            if name in flags["partitions"]:
                flags["partitions"].remove(name)
            if flags.get("partition_loaded") == name:
                flags["partition_loaded"] = None
        elif operation is OpKind.DROP_INDEX:
            flags["indexed"] = False
        elif operation is OpKind.ADD_COLLECTION_FIELD:
            flags["evolved"] = True
        elif operation is OpKind.RENAME_COLLECTION:
            new = str(args.get("newCollectionName", ""))
            if new:
                self.objects[new] = flags
                self.objects.pop(collection, None)
        elif operation is OpKind.CREATE_ALIAS:
            flags["alias"] = True
        elif operation is OpKind.DROP_ALIAS:
            flags["alias"] = False
        elif operation is OpKind.LOAD:
            flags["loaded"] = True
        elif operation is OpKind.RELEASE:
            flags["loaded"] = False
        elif operation is OpKind.DROP_COLLECTION:
            self.objects.pop(collection, None)
        flags["ops"] = int(flags.get("ops", 0)) + 1

    # -- payloads ---------------------------------------------------------------------------

    def _schema(self) -> dict[str, Any]:
        """A collection the generator can immediately use: primary key, vectors, scalars."""
        fields: list[dict[str, Any]] = [
            {"fieldName": "id", "dataType": "Int64", "isPrimary": True, "autoID": False}
        ]
        for name, dimension in self.state.vector_fields.items():
            fields.append(
                {
                    "fieldName": name,
                    "dataType": "FloatVector",
                    "elementTypeParams": {"dim": str(dimension)},
                }
            )
        for name, kind in self.state.scalar_fields.items():
            if kind == "int":
                fields.append({"fieldName": name, "dataType": "Int64"})
            elif kind == "bool":
                fields.append({"fieldName": name, "dataType": "Bool"})
            else:
                fields.append(
                    {
                        "fieldName": name,
                        "dataType": "VarChar",
                        "elementTypeParams": {"max_length": "256"},
                    }
                )
        return {"autoID": False, "enableDynamicField": True, "fields": fields}

    def _row(self, row_id: int) -> dict[str, Any]:
        row: dict[str, Any] = {"id": row_id}
        for name, dimension in self.state.vector_fields.items():
            row[name] = [round(self.rng.uniform(-1.0, 1.0), 6) for _ in range(dimension)]
        for name, kind in self.state.scalar_fields.items():
            if kind == "int":
                row[name] = self.rng.randint(0, 100)
            elif kind == "bool":
                row[name] = bool(self.rng.getrandbits(1))
            else:
                row[name] = f"lc{self.rng.randint(0, 9)}"
        return row

    def _rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        # Enough rows per batch that a sealed segment is a real one: a compaction over two
        # three-row segments is skipped by the coordinator's policy.
        for _ in range(self.rng.randint(5, 20)):
            rows.append(self._row(self.next_row_id))
            self.next_row_id += 1
        return rows

    def _upsert_rows(self, flags: dict[str, Any]) -> list[dict[str, Any]]:
        """Overwrite an existing row: the update path is the point, not new data."""
        ids = list(flags.get("ids") or [])
        if not ids:
            return self._rows()
        target = self.rng.choice(ids)
        return [self._row(int(target))]

    def _index_param(self) -> dict[str, Any]:
        field, dimension = next(iter(self.state.vector_fields.items()))
        spec = self.vocabulary.range_search
        metric = self.state.metric or "COSINE"
        index_type = self.rng.choice(("FLAT", "AUTOINDEX"))
        param: dict[str, Any] = {
            "fieldName": field,
            "indexName": f"{field}_lc",
            "metricType": metric,
            "indexType": index_type,
        }
        if index_type == "HNSW":
            param["params"] = {"M": 16, "efConstruction": 200}
        _ = (spec, dimension, metric)  # the pair check is the oracle's job, not the drawer's
        return param

    @staticmethod
    def _query(operation: OpKind, collection: str, args: list[tuple[str, Any]] | None = None) -> QuerySpec:
        return QuerySpec(
            query_id=f"lifecycle-{operation.value}-{collection or 'db'}",
            kind=QueryKind.LIFECYCLE,
            phase=Phase.RANDOM,
            collection=collection,
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            op=operation.value,
            op_args=tuple(args or []),
        )


def random_kind(rng: random.Random, supported_kinds: tuple[QueryKind, ...]) -> QueryKind:
    """Pick a content kind at random from the kinds the adapter and schema allow."""
    return rng.choice(supported_kinds)
