"""Baseline invariants for corpus scheduling: retention, rarity weighting and axis decay."""

from __future__ import annotations

import random
import unittest

from support import make_state  # noqa: F401

from vdbsmith.feedback import (
    CoverageSignal,
    DimensionScheduler,
    SeedCorpus,
    query_features,
    used_dimensions,
)
from vdbsmith.models import And, FacetRequest, Filter, InSet, IsNull, Like, Phase, QueryKind, QuerySpec
from vdbsmith.adapters.milvus import MILVUS_TOPK_MAX
from vdbsmith.randomgen import (
    DIMENSION_FACET,
    DIMENSION_FILTER_IN,
    DIMENSION_FILTER_NULL,
    DIMENSION_FILTER_TREE,
    DIMENSION_LIMIT_CEILING,
    DIMENSION_NQ,
    DIMENSION_OFFSET,
    DIMENSION_PARAMS,
    DIMENSION_QUERY,
    DIMENSIONS,
)


def spec(**overrides) -> QuerySpec:
    values = {
        "query_id": "q-1",
        "kind": QueryKind.VECTOR,
        "phase": Phase.RANDOM,
        "collection": "demo",
        "vector_field": "embedding",
        "vector": [0.1, 0.2],
        "limit": 5,
        "metric": "COSINE",
    }
    values.update(overrides)
    return QuerySpec(**values)


class RetentionTests(unittest.TestCase):
    def test_a_novel_success_enters_the_corpus(self):
        corpus = SeedCorpus()
        signal = CoverageSignal(features=frozenset({"kind:vector"}))
        self.assertTrue(corpus.consider(spec(), signal))
        self.assertEqual(len(corpus.seeds), 1)
        # The same signal again is not novel.
        self.assertFalse(corpus.consider(spec(query_id="q-2"), signal))
        self.assertEqual(len(corpus.seeds), 1)

    def test_a_failed_outcome_never_enters_the_corpus(self):
        corpus = SeedCorpus()
        signal = CoverageSignal(features=frozenset({"kind:vector"}))
        self.assertFalse(corpus.consider(spec(), signal, retainable=False))
        self.assertEqual(corpus.seeds, [])
        # …and because its features were not marked as seen, the same shape can still be retained
        # once it succeeds.
        self.assertTrue(corpus.consider(spec(query_id="q-3"), signal))
        self.assertEqual(len(corpus.seeds), 1)


class WeightedChoiceTests(unittest.TestCase):
    def corpus_with_two_seeds(self) -> SeedCorpus:
        """Two retained seeds: novelty requires every seed to own at least one unique feature.

        ``q-broad`` carries two rare features against one for ``q-narrow``, so it should attract
        more mutations -- that is the whole point of weighting by rarity.
        """
        corpus = SeedCorpus()
        corpus.consider(spec(query_id="q-narrow"), CoverageSignal(features=frozenset({"shared", "only-narrow"})))
        corpus.consider(
            spec(query_id="q-broad"), CoverageSignal(features=frozenset({"shared", "only-broad-1", "only-broad-2"}))
        )
        return corpus

    def test_choice_favours_the_seed_with_the_rarer_features(self):
        corpus = self.corpus_with_two_seeds()
        rng = random.Random(0)
        picks = [corpus.choose_weighted(rng).query.query_id for _ in range(400)]
        self.assertGreater(picks.count("q-broad"), picks.count("q-narrow"))

    def test_every_pick_is_counted_so_one_seed_cannot_dominate(self):
        corpus = self.corpus_with_two_seeds()
        rng = random.Random(3)
        for _ in range(50):
            corpus.choose_weighted(rng)
        self.assertEqual(sum(seed.picks for seed in corpus.seeds), 50)

    def test_an_empty_corpus_chooses_nothing(self):
        self.assertIsNone(SeedCorpus().choose_weighted(random.Random(0)))

    def test_round_robin_choice_still_works_for_external_orderings(self):
        corpus = self.corpus_with_two_seeds()
        self.assertEqual(corpus.choose(0).query.query_id, "q-narrow")
        self.assertEqual(corpus.choose(1).query.query_id, "q-broad")
        self.assertEqual(corpus.choose(2).query.query_id, "q-narrow")


class UsedDimensionTests(unittest.TestCase):
    def test_it_reports_only_the_axes_the_query_really_used(self):
        plain = used_dimensions(spec(), base_params={})
        self.assertEqual(plain, frozenset())

        rich = spec(
            limit=MILVUS_TOPK_MAX,
            offset=3,
            extra_vectors=([0.1, 0.2],),
            filter=And((Filter("year", "gt", 1), Like("category", "a%"))),
            search_params={"ef": 16},
        )
        # The ceiling dimension exists only for a backend that declares a ceiling, so the
        # caller passes it; without it the same query reports no ceiling axis.
        used = used_dimensions(rich, base_params={}, topk_max=MILVUS_TOPK_MAX)
        self.assertIn(DIMENSION_OFFSET, used)
        self.assertIn(DIMENSION_NQ, used)
        self.assertIn(DIMENSION_LIMIT_CEILING, used)
        self.assertIn(DIMENSION_PARAMS, used)
        self.assertIn(DIMENSION_FILTER_TREE, used)
        self.assertNotIn(DIMENSION_LIMIT_CEILING, used_dimensions(rich, base_params={}, topk_max=None))

    def test_inherited_parameters_are_not_credited_to_the_random_draw(self):
        query = spec(search_params={"ef": 16})
        self.assertNotIn(DIMENSION_PARAMS, used_dimensions(query, base_params={"ef": 16}))
        self.assertIn(DIMENSION_PARAMS, used_dimensions(query, base_params={}))

    def test_leaf_nodes_have_their_own_dimension(self):
        # `filter_tree` funds composition; a set or null leaf is funded by its own axis, so a run
        # can keep the leaves while dropping trees.
        single = used_dimensions(spec(filter=Filter("year", "gt", 1)), base_params={})
        self.assertNotIn(DIMENSION_FILTER_TREE, single)
        self.assertIn(DIMENSION_FILTER_IN, used_dimensions(spec(filter=InSet("year", (1,))), base_params={}))
        self.assertNotIn(
            DIMENSION_FILTER_TREE, used_dimensions(spec(filter=InSet("year", (1,))), base_params={})
        )
        self.assertIn(DIMENSION_FILTER_NULL, used_dimensions(spec(filter=IsNull("year")), base_params={}))
        self.assertIn(
            DIMENSION_FILTER_TREE,
            used_dimensions(spec(filter=And((Filter("year", "gt", 1), Filter("year", "lt", 9)))), base_params={}),
        )


class DimensionSchedulerTests(unittest.TestCase):
    def test_a_dimension_that_never_yields_decays_to_the_floor(self):
        scheduler = DimensionScheduler(window=1, decay=0.5, floor=0.1)
        for _ in range(6):
            scheduler.observe([DIMENSION_OFFSET], yielded=False)
        self.assertEqual(scheduler.weights()[DIMENSION_OFFSET], 0.1)

    def test_a_yield_restores_the_weight(self):
        scheduler = DimensionScheduler(window=2, decay=0.5)
        scheduler.observe([DIMENSION_OFFSET], yielded=False)
        scheduler.observe([DIMENSION_OFFSET], yielded=False)
        self.assertLess(scheduler.weights()[DIMENSION_OFFSET], 1.0)
        scheduler.observe([DIMENSION_OFFSET], yielded=True)
        self.assertEqual(scheduler.weights()[DIMENSION_OFFSET], 1.0)

    def test_unused_dimensions_are_untouched(self):
        scheduler = DimensionScheduler(window=1)
        scheduler.observe([DIMENSION_NQ], yielded=False)
        weights = scheduler.weights()
        self.assertLess(weights[DIMENSION_NQ], 1.0)
        for name in DIMENSIONS:
            if name != DIMENSION_NQ:
                self.assertEqual(weights[name], 1.0)

    def test_a_partial_yield_keeps_the_other_dimensions_decaying(self):
        scheduler = DimensionScheduler(window=1, decay=0.5)
        scheduler.observe([DIMENSION_OFFSET, DIMENSION_NQ], yielded=False)
        weights = scheduler.weights()
        self.assertLess(weights[DIMENSION_OFFSET], 1.0)
        self.assertLess(weights[DIMENSION_NQ], 1.0)

    def test_invalid_configuration_is_refused(self):
        with self.assertRaises(ValueError):
            DimensionScheduler(window=0)
        with self.assertRaises(ValueError):
            DimensionScheduler(decay=1.0)
        with self.assertRaises(ValueError):
            DimensionScheduler(floor=1.0)


class FeatureTests(unittest.TestCase):
    def test_request_axes_are_features(self):
        features = query_features(spec(offset=2, extra_vectors=([0.1, 0.2], [0.3, 0.4]))).features
        self.assertIn("offset:present", features)
        self.assertIn("nq:3", features)

    def test_a_plain_query_carries_no_axis_features(self):
        features = query_features(spec()).features
        self.assertNotIn("offset:present", features)
        self.assertFalse([feature for feature in features if feature.startswith("nq:")])

    def test_tree_filters_get_their_own_feature(self):
        self.assertIn("filter:and(gt,like)", query_features(spec(filter=And((Filter("year", "gt", 1), Like("category", "a%"))))).features)


class FacetDimensionTests(unittest.TestCase):
    def test_a_facet_reports_its_dimension_and_features(self):
        query = spec(kind=QueryKind.FACET, facet=FacetRequest("category"), limit=10)
        self.assertIn(DIMENSION_FACET, used_dimensions(query, base_params={}))
        features = query_features(query).features
        self.assertIn("facet_field:category", features)
        self.assertIn("facet_unfiltered", features)
        self.assertIn("facet_explicit_limit", features)

    def test_the_facet_dimension_decays_like_any_other(self):
        scheduler = DimensionScheduler(window=1, decay=0.5, floor=0.1)
        scheduler.observe([DIMENSION_FACET], yielded=False)
        self.assertLess(scheduler.weights()[DIMENSION_FACET], 1.0)


if __name__ == "__main__":
    unittest.main()


class ScalarQueryDimensionTests(unittest.TestCase):
    """The scalar-query family is an axis the scheduler can credit or decay."""

    def test_a_scalar_query_reports_its_dimension(self):
        query = spec(kind=QueryKind.QUERY, filter=Filter("year", "gt", 1), search_params={})
        self.assertIn(DIMENSION_QUERY, used_dimensions(query, base_params={}))

    def test_a_search_does_not(self):
        self.assertNotIn(DIMENSION_QUERY, used_dimensions(spec(), base_params={}))

    def test_the_dimension_decays_like_any_other(self):
        scheduler = DimensionScheduler(window=1, decay=0.5, floor=0.1)
        scheduler.observe([DIMENSION_QUERY], yielded=False)
        self.assertLess(scheduler.weights()[DIMENSION_QUERY], 1.0)

    def test_the_kind_names_the_family_as_a_feature(self):
        features = query_features(spec(kind=QueryKind.QUERY, filter=Filter("year", "gt", 1))).features
        self.assertIn("kind:query", features)
