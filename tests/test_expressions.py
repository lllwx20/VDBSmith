"""Baseline invariants for the filter expression tree: evaluation and signatures.

Rendering is a backend concern and is tested next to the backend (``tests/test_adapters.py``).
"""

from __future__ import annotations

import unittest

from support import make_state  # noqa: F401  (keeps sys.path setup consistent across the suite)

from vdbsmith.expressions import (
    constant_truth,
    evaluate,
    like_matches,
    referenced_fields,
    shape,
    size,
)
from vdbsmith.models import And, Filter, InSet, IsNull, Like, Not, Or


class EvaluationTests(unittest.TestCase):
    def test_comparisons_follow_the_operator_table(self):
        for operator, value, expected in (
            ("eq", 10, True),
            ("==", 10, True),
            ("ne", 10, False),
            ("!=", 10, False),
            ("gt", 5, True),
            ("ge", 10, True),
            ("lt", 11, True),
            ("le", 10, True),
        ):
            with self.subTest(operator=operator):
                self.assertIs(evaluate(Filter("year", operator, value), {"year": 10}), expected)

    def test_booleans_never_equal_integers(self):
        # Python says True == 1; a filter must not, or `active == true` would match year == 1.
        self.assertFalse(evaluate(Filter("active", "eq", True), {"active": 1}))
        self.assertFalse(evaluate(Filter("year", "eq", 1), {"year": True}))
        self.assertTrue(evaluate(Filter("active", "eq", True), {"active": True}))

    def test_a_missing_field_is_not_a_match(self):
        self.assertFalse(evaluate(Filter("year", "eq", 10), {}))
        self.assertFalse(evaluate(InSet("year", (10,)), {}))
        self.assertFalse(evaluate(Like("category", "%"), {}))
        # …except for the null test, whose whole point is absence.
        self.assertTrue(evaluate(IsNull("category"), {}))
        self.assertFalse(evaluate(IsNull("category", negated=True), {}))

    def test_set_membership_and_like(self):
        self.assertTrue(evaluate(InSet("category", ("a", "b")), {"category": "b"}))
        self.assertFalse(evaluate(InSet("category", ("a", "b"), negated=True), {"category": "b"}))
        self.assertTrue(evaluate(Like("category", "gr%"), {"category": "group-7"}))
        self.assertTrue(evaluate(Like("category", "grou_-7"), {"category": "group-7"}))
        self.assertFalse(evaluate(Like("category", "gr%"), {"category": "alpha"}))

    def test_like_wildcards_do_not_match_across_the_wrong_span(self):
        self.assertTrue(like_matches("a%c", "abbbc"))
        self.assertFalse(like_matches("a_c", "abbc"))
        # A regex metacharacter in the pattern is data, not syntax.
        self.assertTrue(like_matches("a.c", "a.c"))
        self.assertFalse(like_matches("a.c", "abc"))

    def test_nested_trees_evaluate_by_their_operators(self):
        expression = And(
            (
                Filter("year", "gt", 10),
                Not(Or((Filter("category", "eq", "book"), IsNull("category")))),
            )
        )
        self.assertTrue(evaluate(expression, {"year": 11, "category": "alpha"}))
        self.assertFalse(evaluate(expression, {"year": 11, "category": "book"}))
        self.assertFalse(evaluate(expression, {"year": 9, "category": "alpha"}))

    def test_unrelated_types_compare_as_no_match_instead_of_raising(self):
        self.assertFalse(evaluate(Filter("year", "gt", 1), {"year": "text"}))
        self.assertFalse(evaluate(Filter("category", "eq", "a"), {"category": 5}))


class ConstantTruthTests(unittest.TestCase):
    """A predicate that answers the same for every row is not really a predicate.

    The folding is deliberately one-sided: only structures it can prove are called constant, so a
    predicate that merely happens to be true of the sampled data keeps answering ``None``.
    """

    def test_a_leaf_depends_on_the_data(self):
        self.assertIsNone(constant_truth(Filter("year", "gt", 10)))
        self.assertIsNone(constant_truth(Like("category", "a%")))
        self.assertIsNone(constant_truth(IsNull("category")))

    def test_an_empty_in_list_is_constant(self):
        self.assertIs(constant_truth(InSet("year", ())), False)
        self.assertIs(constant_truth(InSet("year", (), negated=True)), True)

    def test_contradictory_bounds_on_one_field_are_impossible(self):
        contradiction = And((Filter("doc_id", ">", 19), Filter("doc_id", "<", -1)))
        self.assertIs(constant_truth(contradiction), False)
        # The shape the fuzzer actually produced: a negated contradiction is a tautology.
        self.assertIs(constant_truth(Not(contradiction)), True)

    def test_an_equality_outside_the_bounds_is_impossible(self):
        contradiction = And(
            (
                InSet("price", (-629433718, 1186)),
                Filter("price", "==", 754),
                Filter("price", "<=", -1),
            )
        )
        self.assertIs(constant_truth(Not(contradiction)), True)
        # `in` is set membership, so the same tree stays satisfiable once 754 is a member and the
        # bound admits it.
        satisfiable = And((InSet("price", (-629433718, 754, 1186)), Filter("price", "==", 754)))
        self.assertIsNone(constant_truth(satisfiable))

    def test_bounds_that_meet_at_one_value_are_only_impossible_when_open(self):
        self.assertIs(constant_truth(And((Filter("year", ">", 5), Filter("year", "<", 5)))), False)
        self.assertIs(constant_truth(And((Filter("year", ">", 5), Filter("year", "<=", 5)))), False)
        self.assertIsNone(constant_truth(And((Filter("year", ">=", 5), Filter("year", "<=", 5)))))

    def test_contradictory_equalities_are_impossible(self):
        self.assertIs(constant_truth(And((Filter("year", "==", 1), Filter("year", "==", 2)))), False)

    def test_a_satisfiable_conjunction_stays_unknown(self):
        self.assertIsNone(constant_truth(And((Filter("price", ">=", 796), Filter("doc_id", ">", 19)))))

    def test_a_disjunction_is_constant_when_one_side_is(self):
        self.assertIs(constant_truth(Or((Filter("year", "gt", 1), InSet("year", (), negated=True)))), True)
        self.assertIs(constant_truth(Or((InSet("year", ()), InSet("year", ())))), False)
        self.assertIsNone(constant_truth(Or((Filter("year", "gt", 1), Filter("year", "lt", 9)))))

    def test_a_conjunct_that_cannot_be_ordered_is_not_a_contradiction(self):
        # An integer bound against a text literal says nothing, so the folding must stay silent.
        self.assertIsNone(constant_truth(And((Filter("year", ">", 5), Filter("year", "<", "abc")))))

    def test_a_negated_unknown_child_stays_unknown(self):
        self.assertIsNone(constant_truth(Not(Filter("year", "gt", 1))))
        self.assertIs(constant_truth(Not(InSet("year", ()))), True)


class SignatureTests(unittest.TestCase):
    def test_leaf_shapes_keep_their_operator_spelling(self):
        # `filter:gt` is the feature every stored coverage record already uses.
        self.assertEqual(shape(Filter("year", "gt", 1)), "gt")
        self.assertEqual(shape(Filter("year", ">", 1)), ">")

    def test_compound_shapes_name_the_structure(self):
        # And joins with a comma and Or with a bar, so the two shapes cannot be confused.
        expression = And((Filter("year", "gt", 1), Or((Like("category", "a%"), Not(IsNull("category"))))))
        self.assertEqual(shape(expression), "and(gt,or(like|not(is_null)))")
        self.assertEqual(shape(InSet("year", (1,), negated=True)), "not_in")

    def test_size_counts_leaves_and_fields_are_collected(self):
        expression = And((Filter("year", "gt", 1), Not(Filter("category", "eq", "a")), InSet("year", (2,))))
        self.assertEqual(size(expression), 3)
        self.assertEqual(referenced_fields(expression), frozenset({"year", "category"}))

