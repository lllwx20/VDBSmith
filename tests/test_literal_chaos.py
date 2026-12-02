"""Unit tests for the opt-in adversarial literal corpus."""

from __future__ import annotations

import random
import unittest

from support import make_state

from vdbsmith.generator import QueryGenerator
from vdbsmith.models import Phase
from vdbsmith.randomgen import CHAOS_STRINGS, INT_VALUES, RandomQueryDrawer


class LiteralChaosTests(unittest.TestCase):
    def test_drawer_uses_the_chaos_corpus_when_asked(self):
        state = make_state()
        drawer = RandomQueryDrawer(
            state,
            random.Random(7),
            literal_chaos_rate=1.0,
            literal_rng=random.Random(9),
        )
        strings = {drawer._value("category", "string") for _ in range(50)}
        self.assertTrue(strings)
        self.assertTrue(strings <= set(CHAOS_STRINGS))
        integers = {drawer._value("year", "int") for _ in range(50)}
        self.assertTrue(integers)
        self.assertTrue(integers <= set(INT_VALUES))

    def test_generator_marks_chaos_queries(self):
        generator = QueryGenerator(
            make_state(),
            seed=7,
            scalar_query_rate=1.0,
            literal_chaos_rate=1.0,
        )
        queries = list(generator.generate(40, Phase.RANDOM))
        self.assertTrue(any(query.literal_chaos for query in queries))
        for query in queries:
            if query.literal_chaos:
                self.assertIsNotNone(query.filter)


if __name__ == "__main__":
    unittest.main()
