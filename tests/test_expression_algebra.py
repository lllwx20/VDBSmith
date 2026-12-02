"""Unit tests for the semantics-preserving filter rewrites."""

from __future__ import annotations

import random
import unittest

from vdbsmith.expression_algebra import (
    choose_equivalent_filter,
    equivalent_filter_variants,
)
from vdbsmith.models import And, Filter, InSet, Not, Or


class ExpressionAlgebraTests(unittest.TestCase):
    def test_double_negation_and_commutative_swap_are_offered(self):
        expression = And((Filter("price", "gt", 10), Filter("category", "eq", "a")))
        variants = equivalent_filter_variants(expression)
        self.assertIn(Not(Not(expression)), variants)
        self.assertIn(And(tuple(reversed(expression.operands))), variants)

    def test_de_morgan_is_offered(self):
        expression = Not(Or((Filter("price", "gt", 10), Filter("price", "lt", 0))))
        self.assertIn(
            And((Not(Filter("price", "gt", 10)), Not(Filter("price", "lt", 0)))),
            equivalent_filter_variants(expression),
        )

    def test_in_expands_to_or_and_not_in_to_and(self):
        positive = InSet("category", ("a", "b", "a"))
        self.assertIn(
            Or((Filter("category", "eq", "a"), Filter("category", "eq", "b"), Filter("category", "eq", "a"))),
            equivalent_filter_variants(positive),
        )
        negative = InSet("category", ("a", "b"), negated=True)
        self.assertIn(
            And((Filter("category", "ne", "a"), Filter("category", "ne", "b"))),
            equivalent_filter_variants(negative),
        )

    def test_negated_leaf_and_flattening_are_offered(self):
        expression = Filter("price", "eq", 10)
        self.assertIn(Filter("price", "ne", 10), equivalent_filter_variants(Not(expression)))
        self.assertIn(
            InSet("price", (1, 2), True),
            equivalent_filter_variants(Not(InSet("price", (1, 2)))),
        )
        nested = And((And((Filter("price", "gt", 1), Filter("price", "gt", 2))), Filter("price", "gt", 3)))
        self.assertIn(
            And((Filter("price", "gt", 1), Filter("price", "gt", 2), Filter("price", "gt", 3))),
            equivalent_filter_variants(nested),
        )

    def test_choose_returns_a_repr_distinct_variant(self):
        expression = Filter("price", "gt", 10)
        chosen = choose_equivalent_filter(expression, random.Random(1))
        self.assertIsNotNone(chosen)
        self.assertNotEqual(repr(chosen), repr(expression))


if __name__ == "__main__":
    unittest.main()
