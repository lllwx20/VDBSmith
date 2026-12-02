"""Coverage signal ingestion and novelty-based corpus scheduling."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .expressions import shape as filter_shape
from .models import QueryKind, QuerySpec
from .randomgen import (
    DIMENSION_ANALYZER,
    DIMENSION_EXPR_PARAMS,
    DIMENSION_FACET,
    DIMENSION_FTS,
    DIMENSION_NEGATIVE,
    DIMENSION_SELECTIVITY,
    DIMENSION_TEXT_MATCH,
    DIMENSION_FILTER_IN,
    DIMENSION_FILTER_LIKE,
    DIMENSION_FILTER_NULL,
    DIMENSION_FILTER_TREE,
    DIMENSION_LIFECYCLE,
    DIMENSION_GROUP_BY,
    DIMENSION_HYBRID,
    DIMENSION_LIMIT_CEILING,
    DIMENSION_NQ,
    DIMENSION_OFFSET,
    DIMENSION_PARAMS,
    DIMENSION_QUERY,
    DIMENSION_QUERY_AGG,
    DIMENSION_SEARCH_AGG,
    DIMENSIONS,
)


@dataclass(frozen=True)
class CoverageSignal:
    edges: frozenset[str] = frozenset()
    features: frozenset[str] = frozenset()


@dataclass
class Seed:
    query: QuerySpec
    signal: CoverageSignal
    #: How often the rarity-weighted choice has picked this seed; keeps one seed from dominating.
    picks: int = 0


class SeedCorpus:
    def __init__(self):
        self.seeds: list[Seed] = []
        self.seen_edges: set[str] = set()
        self.seen_features: set[str] = set()
        # feature -> number of retained seeds carrying it, so rarity is cheap to compute.
        self.feature_frequency: Counter[str] = Counter()

    def consider(self, query: QuerySpec, signal: CoverageSignal, retainable: bool = True) -> bool:
        """Whether this outcome entered the mutation corpus.

        ``retainable=False`` is how a failed outcome is kept out of the corpus. A rejection is
        worth reporting, but making it a mutation seed concentrates the run on shapes the backend
        already turned down -- and, because its features are not marked as seen either, the same
        shape stays eligible to be retained later if it succeeds.
        """
        novel = bool((signal.edges - self.seen_edges) or (signal.features - self.seen_features))
        if not novel or not retainable:
            return False
        self.seeds.append(Seed(query, signal))
        self.seen_edges.update(signal.edges)
        self.seen_features.update(signal.features)
        self.feature_frequency.update(signal.features)
        return True

    def choose(self, index: int = 0) -> Seed | None:
        """Round-robin choice, kept for callers that supply their own ordering."""
        return self.seeds[index % len(self.seeds)] if self.seeds else None

    def choose_weighted(self, rng: random.Random) -> Seed | None:
        """Pick a seed, favouring rare features and seeds that have been used less.

        Uniform choice re-derives the same behaviour once a feature is easy to reach. Weighting by
        feature rarity (the idea behind AFL's favoured seeds, without the edge-count bookkeeping)
        keeps pressure on the parts of the input space few seeds reach; the per-seed pick count
        stops a single seed from dominating that pressure.
        """
        if not self.seeds:
            return None
        weights = [
            (sum(1.0 / self.feature_frequency[feature] for feature in seed.signal.features) or 1.0)
            / (1 + seed.picks)
            for seed in self.seeds
        ]
        total = sum(weights)
        if total <= 0:
            return self.seeds[0]
        target = rng.random() * total
        for seed, weight in zip(self.seeds, weights):
            target -= weight
            if target <= 0:
                seed.picks += 1
                return seed
        chosen = self.seeds[-1]
        chosen.picks += 1
        return chosen


def used_dimensions(
    query: QuerySpec,
    base_params: dict | None = None,
    topk_max: int | None = None,
) -> frozenset[str]:
    """Which optional axes a query actually used.

    The scheduler needs this to credit the axis that produced a new signal, and to decay the axes
    that keep producing nothing. A dimension counts as used only when the query really carries the
    feature -- an unset offset is not the offset axis -- and the ceiling dimension exists only for
    a backend that declares a ceiling.
    """
    used: set[str] = set()
    if query.kind is QueryKind.LIFECYCLE:
        # One dimension for the whole management stream: its sub-operations are features
        # (for novelty), not separately scheduled axes -- they are ordered by the state
        # machine, so decaying one of them individually would break the sequence.
        return frozenset({DIMENSION_LIFECYCLE})
    if query.kind is QueryKind.QUERY:
        used.add(DIMENSION_QUERY)
        if query.group_by_fields or query.aggregations or query.order_by:
            used.add(DIMENSION_QUERY_AGG)
    if query.kind is QueryKind.FACET:
        used.add(DIMENSION_FACET)
    if query.filter_template is not None:
        used.add(DIMENSION_EXPR_PARAMS)
    if query.kind is QueryKind.HYBRID:
        used.add(DIMENSION_HYBRID)
    if query.kind is QueryKind.SEARCH_AGG:
        used.add(DIMENSION_SEARCH_AGG)
    if query.kind is QueryKind.ANALYZER:
        used.add(DIMENSION_ANALYZER)
    if query.kind is QueryKind.FTS:
        used.add(DIMENSION_FTS)
    if query.negative is not None:
        used.add(DIMENSION_NEGATIVE)
    if query.selectivity is not None:
        used.add(DIMENSION_SELECTIVITY)
    if query.text_predicate is not None:
        used.add(DIMENSION_TEXT_MATCH)
    if query.group_by is not None:
        used.add(DIMENSION_GROUP_BY)
    if query.offset is not None:
        used.add(DIMENSION_OFFSET)
    if query.nq() > 1:
        used.add(DIMENSION_NQ)
    if query.filter is not None:
        signature = filter_shape(query.filter)
        if "(" in signature:
            used.add(DIMENSION_FILTER_TREE)
        if "like" in signature:
            used.add(DIMENSION_FILTER_LIKE)
        if "in" in signature:
            used.add(DIMENSION_FILTER_IN)
        if "null" in signature:
            used.add(DIMENSION_FILTER_NULL)
    if topk_max is not None and query.limit >= topk_max - 9:
        used.add(DIMENSION_LIMIT_CEILING)
    if set(query.search_params) - set(base_params or {}):
        used.add(DIMENSION_PARAMS)
    return frozenset(used)


@dataclass
class DimensionScheduler:
    """Decays optional axes that stopped producing new signals.

    A dimension is *sampled* whenever a query uses it; the sample *yields* when the outcome was
    retained and did not fail. After ``window`` consecutive samples without a yield the weight is
    multiplied by ``decay``, down to ``floor``; a yield restores it in full. The generator consults
    the weights while drawing, so a dead axis leaves the workload instead of merely being
    reordered -- the difference between variety and noise.
    """

    dimensions: tuple[str, ...] = DIMENSIONS
    window: int = 25
    decay: float = 0.5
    floor: float = 0.05
    _weights: dict[str, float] = field(default_factory=dict)
    _misses: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be at least one sample")
        if not 0.0 < self.decay < 1.0:
            raise ValueError("decay must be within (0, 1)")
        if not 0.0 <= self.floor < 1.0:
            raise ValueError("floor must be within [0, 1)")
        self._weights = {name: 1.0 for name in self.dimensions}
        self._misses = {name: 0 for name in self.dimensions}

    def observe(self, used: Iterable[str], yielded: bool) -> None:
        """Record one outcome against every dimension the query used."""
        for name in self.dimensions:
            if name not in used:
                continue
            if yielded:
                self._weights[name] = 1.0
                self._misses[name] = 0
                continue
            self._misses[name] += 1
            if self._misses[name] >= self.window:
                self._weights[name] = max(self.floor, self._weights[name] * self.decay)
                self._misses[name] = 0

    def weights(self) -> dict[str, float]:
        return dict(self._weights)


class JsonlCoverageCollector:
    """Reads externally produced query_id/edge mappings from a JSONL file."""

    def __init__(self, path: str | Path):
        # Accept both str (as passed by the CLI) and Path.
        self.path = Path(path)

    def load(self) -> dict[str, CoverageSignal]:
        signals: dict[str, CoverageSignal] = {}
        if not self.path.exists():
            return signals
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            signals[item["query_id"]] = CoverageSignal(edges=frozenset(item.get("edges", [])))
        return signals


def query_features(query: QuerySpec) -> CoverageSignal:
    """Black-box feature novelty; these are not server code coverage edges."""
    features = {f"kind:{query.kind.value}", f"phase:{query.phase.value}", f"metric:{query.metric}"}
    if query.kind is QueryKind.LIFECYCLE:
        # The operation is the shape: two runs that both created a collection are only
        # interesting when what they did to it differs.
        features.add(f"op:{query.op}")
    features.add("filter:none" if query.filter is None else f"filter:{filter_shape(query.filter)}")
    features.add(f"limit_bucket:{'small' if query.limit <= 10 else 'large'}")
    # Request-level axes are features too: a page offset and a batch request are shapes the corpus
    # has to be able to tell apart, or mutation would keep re-deriving the same one.
    if query.offset is not None:
        features.add("offset:present")
    if query.nq() > 1:
        features.add(f"nq:{query.nq()}")
    if query.group_by is not None:
        features.add(f"group_by:{query.group_by}")
        if query.strict_group_size:
            features.add("group_strict:true")
    if query.aggregations:
        features.add(f"aggregations:{len(query.aggregations)}")
    if query.group_by_fields:
        features.add(f"query_group_by:{','.join(query.group_by_fields)}")
    if query.kind is QueryKind.QUERY and query.order_by:
        features.add("query_order:present")
    if query.filter_template is not None:
        features.add(f"template_slots:{len(query.filter_template.slots)}")
    if query.kind is QueryKind.HYBRID:
        features.add(f"hybrid_subs:{len(query.sub_requests)}")
        features.add(f"hybrid_rerank:{query.rerank.strategy if query.rerank else 'none'}")
    if query.search_aggregation is not None:
        plan = query.search_aggregation
        features.add(f"agg_fields:{','.join(plan.fields)}")
        features.add(f"agg_size:{'single' if plan.size <= 1 else 'page'}")
        features.add(f"agg_metrics:{len(plan.metrics)}")
        # Bucketed, not verbatim: a feature whose value is drawn from a wide domain would read as
        # novel coverage on every draw and crowd out genuine novelty.
        features.add(f"agg_window:{'small' if plan.hit_limit() <= 10 else 'large'}")
        features.add(f"agg_order:{'yes' if plan.order else 'no'}")
        features.add(f"agg_sub:{1 if plan.sub is not None else 0}")
    if query.kind is QueryKind.ANALYZER:
        selector = (
            "field" if query.analyzer_field is not None
            else "params" if query.analyzer_params is not None
            else "default"
        )
        features.add(f"analyzer_selector:{selector}")
        features.add(f"analyzer_texts:{min(len(query.analyzer_texts), 3)}")
        if any(text == "" for text in query.analyzer_texts):
            features.add("analyzer_empty_text")
        if any(len(text) > 512 for text in query.analyzer_texts):
            features.add("analyzer_long_text")
        if query.with_detail:
            features.add("analyzer_detail:true")
        if query.with_hash:
            features.add("analyzer_hash:true")
    if query.kind is QueryKind.FTS:
        terms = query.text.split() if isinstance(query.text, str) else []
        features.add(f"fts_terms:{min(len(terms), 3)}")
        features.add(f"fts_field:{query.text_field or 'none'}")
        features.add(f"fts_limit:{'small' if query.limit <= 10 else 'large'}")
    if query.kind is QueryKind.FACET and query.facet is not None:
        features.add(f"facet_field:{query.facet.field}")
        features.add(f"facet_exact:{query.facet.exact}")
        features.add("facet_filtered" if query.filter is not None else "facet_unfiltered")
        features.add(
            "facet_default_limit" if query.facet.use_default_limit else "facet_explicit_limit"
        )
    if query.negative is not None:
        features.add(f"negative:{query.negative}")
    if query.selectivity is not None:
        features.add(f"selectivity:{query.selectivity}")
    if query.text_predicate is not None:
        features.add(
            "text_predicate:phrase" if query.text_predicate.is_phrase else "text_predicate:match"
        )
        features.add(f"text_predicate_field:{query.text_predicate.field}")
    return CoverageSignal(features=frozenset(features))
