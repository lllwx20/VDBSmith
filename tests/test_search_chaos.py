"""Unit tests for the search-side chaos corpus."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from support import DEFAULT_DIMENSION, make_state

from vdbsmith.adapters.milvus import MILVUS_VOCABULARY
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import Phase, QueryKind
from vdbsmith.randomgen import RandomQueryDrawer


class SearchChaosTests(unittest.TestCase):
    def test_chaos_vectors_are_valid_shapes(self):
        state = make_state()
        drawer = RandomQueryDrawer(state, random.Random(7), search_chaos_rate=1.0)
        vectors = [drawer.chaos_vector(DEFAULT_DIMENSION, random.Random(seed)) for seed in range(12)]
        self.assertTrue(all(len(vector) == DEFAULT_DIMENSION for vector in vectors))
        self.assertTrue(any(all(value == 0.0 for value in vector) for vector in vectors))
        self.assertTrue(any(any(abs(value) > 1.0 for value in vector) for vector in vectors))

    def test_chaos_nq_and_parameters_are_opt_in(self):
        state = make_state()
        drawer = RandomQueryDrawer(
            state,
            random.Random(7),
            search_chaos_rate=1.0,
            search_chaos_rng=random.Random(9),
            supports_batch=True,
            vocabulary=MILVUS_VOCABULARY,
        )
        self.assertGreaterEqual(len(drawer.extra_vectors(DEFAULT_DIMENSION)), 2)
        params = drawer.search_params()
        self.assertIn("radius", params)

    def test_generator_marks_search_chaos_queries(self):
        generator = QueryGenerator(
            make_state(),
            seed=7,
            search_chaos_rate=1.0,
        )
        queries = list(generator.generate(40, Phase.RANDOM))
        searches = [query for query in queries if query.kind is not QueryKind.QUERY]
        self.assertTrue(searches)
        self.assertTrue(all(query.search_chaos for query in searches))

    def test_radius_is_always_paired_with_range_filter(self):
        state = replace(make_state(), search_params={"radius": 0.2})
        drawer = RandomQueryDrawer(
            state,
            random.Random(7),
            vocabulary=MILVUS_VOCABULARY,
        )
        for _ in range(200):
            params = drawer.search_params()
            self.assertEqual("radius" in params, "range_filter" in params)


if __name__ == "__main__":
    unittest.main()
