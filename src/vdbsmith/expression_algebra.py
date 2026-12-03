"""Semantics-preserving filter rewrites used by the ``filter_rewrite`` mutation rule.

The random generator already varies filter *content*. This module varies the *syntax* while
keeping the truth value under Milvus' three-valued logic: double negation, commutativity of
``and``/``or``, De Morgan, and ``in``/``not in`` expansion. The mutation rule replaces the parent
filter with one of these variants; the request stays semantically the same while its wire syntax
changes, which is the kind of variation a pure fuzzer wants without an oracle verdict.
"""

from __future__ import annotations

import random

from .models import And, Filter, FilterExpression, InSet, IsNull, Not, Or

MAX_REWRITE_DEPTH = 2


def _double_not(expression: FilterExpression) -> FilterExpression:
    return Not(Not(expression))


def _swap(expression: FilterExpression) -> FilterExpression | None:
    if isinstance(expression, And):
        return And(tuple(reversed(expression.operands)))
    if isinstance(expression, Or):
        return Or(tuple(reversed(expression.operands)))
    return None


def _demorgan(expression: FilterExpression) -> FilterExpression | None:
    if not isinstance(expression, Not):
        return None
    operand = expression.operand
    if isinstance(operand, And):
        return Or(tuple(Not(child) for child in operand.operands))
    if isinstance(operand, Or):
        return And(tuple(Not(child) for child in operand.operands))
    return None


def _in_expansion(expression: FilterExpression) -> FilterExpression | None:
    if not isinstance(expression, InSet):
        return None
    if expression.negated:
        return And(tuple(Filter(expression.field, "ne", value) for value in expression.values))
    return Or(tuple(Filter(expression.field, "eq", value) for value in expression.values))


def _negated_leaf(expression: FilterExpression) -> FilterExpression | None:
    """Rewrite ``not`` over one leaf to its complementary operator."""
    if not isinstance(expression, Not):
        return None
    operand = expression.operand
    if isinstance(operand, Filter):
        if operand.operator == "eq":
            return Filter(operand.field, "ne", operand.value)
        if operand.operator == "ne":
            return Filter(operand.field, "eq", operand.value)
    if isinstance(operand, InSet):
        return InSet(operand.field, operand.values, not operand.negated)
    if isinstance(operand, IsNull):
        return IsNull(operand.field, not operand.negated)
    return None


def _flatten(expression: FilterExpression) -> FilterExpression | None:
    """Associatively flatten one level of nested same-kind boolean nodes."""
    if isinstance(expression, And):
        operands: list[FilterExpression] = []
        changed = False
        for operand in expression.operands:
            if isinstance(operand, And):
                operands.extend(operand.operands)
                changed = True
            else:
                operands.append(operand)
        return And(tuple(operands)) if changed else None
    if isinstance(expression, Or):
        operands = []
        changed = False
        for operand in expression.operands:
            if isinstance(operand, Or):
                operands.extend(operand.operands)
                changed = True
            else:
                operands.append(operand)
        return Or(tuple(operands)) if changed else None
    return None


def _rebuild(expression: FilterExpression, child: FilterExpression, index: int = 0) -> FilterExpression:
    if isinstance(expression, And):
        operands = list(expression.operands)
        operands[index] = child
        return And(tuple(operands))
    if isinstance(expression, Or):
        operands = list(expression.operands)
        operands[index] = child
        return Or(tuple(operands))
    if isinstance(expression, Not):
        return Not(child)
    return expression


def equivalent_filter_variants(
    expression: FilterExpression,
    depth: int = 0,
) -> tuple[FilterExpression, ...]:
    """Return distinct rewrites of ``expression`` with the same three-valued truth value."""
    variants: list[FilterExpression] = []
    for candidate in (
        _double_not(expression),
        _swap(expression),
        _demorgan(expression),
        _in_expansion(expression),
        _negated_leaf(expression),
        _flatten(expression),
    ):
        if candidate is not None:
            variants.append(candidate)
    if depth < MAX_REWRITE_DEPTH:
        children: list[FilterExpression] = []
        if isinstance(expression, And | Or):
            children = list(expression.operands)
        elif isinstance(expression, Not):
            children = [expression.operand]
        for index, child in enumerate(children):
            for child_variant in equivalent_filter_variants(child, depth + 1):
                variants.append(_rebuild(expression, child_variant, index))
    unique: list[FilterExpression] = []
    seen = {repr(expression)}
    for variant in variants:
        marker = repr(variant)
        if marker not in seen:
            seen.add(marker)
            unique.append(variant)
    return tuple(unique)


def choose_equivalent_filter(
    expression: FilterExpression,
    rng: random.Random,
) -> FilterExpression | None:
    variants = equivalent_filter_variants(expression)
    if not variants:
        return None
    return rng.choice(variants)
