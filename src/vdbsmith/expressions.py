"""Filter expressions: client-side evaluation and structural signatures.

Two jobs live here, both of them about the *tree* rather than about any backend:

* **Evaluation.** An oracle has to answer "does this returned row actually satisfy the filter it
  was asked for?" without asking the database again. That is what :func:`evaluate` is for, and it
  is deliberately forgiving: a type mismatch is ``False`` rather than an exception, because a
  checker that raises on surprising data reports nothing.
* **Constant folding.** :func:`constant_truth` reads the same tree abstractly: a predicate that
  holds for every row (or for none) is not really a predicate, and knowing that is what lets the
  engine tell a backend refusing a degenerate request from a backend answering wrongly.
* **Signatures.** :func:`shape` gives a bounded, black-box name to a filter's structure so the
  novelty signal can distinguish a single comparison from a boolean tree, and
  :func:`referenced_fields` says which columns a predicate reads.

Rendering is deliberately *not* here: an expression string is a backend's own little language
(its escape table, its operator symbols, its composition rules), so each backend owns its renderer
-- see :func:`vdbsmith.adapters.milvus.render_milvus`. Keeping the tree generic is what lets a
new backend render it without touching the evaluator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from .errors import AdapterError
from .models import And, Filter, FilterExpression, InSet, IsNull, Like, Not, Or, RawFilter

# Both spellings of every comparison operator, so a renderer can normalise before emitting. The
# axes emit names (``eq``, ``gt``); the random phase emits the symbols the backend accepts.
OPERATOR_ALIASES: dict[str, str] = {
    "eq": "eq",
    "ne": "ne",
    "gt": "gt",
    "ge": "ge",
    "lt": "lt",
    "le": "le",
    "==": "eq",
    "!=": "ne",
    ">": "gt",
    ">=": "ge",
    "<": "lt",
    "<=": "le",
}

# Filter vocabulary, as capability names a backend can declare. A backend that cannot express a
# node must say so instead of receiving a query it has to refuse: the generator narrows the
# vocabulary per backend, exactly as it narrows query kinds and filter support.
FILTER_COMPARISON = "comparison"
FILTER_IN = "in"
FILTER_LIKE = "like"
FILTER_NULL = "null"
FILTER_TREE = "tree"
ALL_FILTER_FEATURES: frozenset[str] = frozenset(
    {FILTER_COMPARISON, FILTER_IN, FILTER_LIKE, FILTER_NULL, FILTER_TREE}
)


def canonical_operator(operator: str) -> str:
    """Fold an operator to its canonical short name (``==`` -> ``eq``)."""
    return OPERATOR_ALIASES.get(operator, operator)


# -- client-side evaluation --------------------------------------------------------------------


def _equal(left: Any, right: Any) -> bool:
    """Type-aware equality.

    ``True == 1`` in Python, which would make a boolean filter match an integer literal; filters
    are compared the way the backend compares them, so a boolean only ever equals a boolean.
    """
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return left == right


def _compare(left: Any, operator: str, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    try:
        if operator == "eq":
            return left == right
        if operator == "ne":
            return left != right
        if operator == "gt":
            return left > right
        if operator == "ge":
            return left >= right
        if operator == "lt":
            return left < right
        if operator == "le":
            return left <= right
    except TypeError:
        # Comparing unrelated types is a "does not match", not a crash: the checker has to keep
        # working on whatever a backend happened to return.
        return False
    raise AdapterError(f"unsupported comparison operator: {operator}")


def like_regex(pattern: str) -> re.Pattern[str]:
    """Translate a LIKE pattern (``%`` any run, ``_`` one character) into a regex."""
    parts: list[str] = []
    for character in pattern:
        if character == "%":
            parts.append(".*")
        elif character == "_":
            parts.append(".")
        else:
            parts.append(re.escape(character))
    return re.compile("".join(parts), re.DOTALL)


def like_matches(pattern: str, value: str) -> bool:
    return like_regex(pattern).fullmatch(value) is not None


def evaluate(item: FilterExpression, row: Mapping[str, Any]) -> bool:
    """Whether ``row`` satisfies ``item``, using the semantics the expression language defines.

    A field the row does not carry counts as "not satisfied" for every node except ``is null``,
    which is exactly why an oracle can check a projection-independent predicate too.
    """
    if isinstance(item, RawFilter):
        # The client cannot evaluate a backend-specific JSON/Array expression; callers that
        # need a row-level answer must skip RawFilter explicitly.
        return False
    if isinstance(item, Filter):
        if item.field not in row:
            return False
        return _compare(row[item.field], canonical_operator(item.operator), item.value)
    if isinstance(item, InSet):
        if item.field not in row:
            return False
        hit = any(_equal(row[item.field], value) for value in item.values)
        return not hit if item.negated else hit
    if isinstance(item, Like):
        value = row.get(item.field)
        if not isinstance(value, str):
            return False
        return like_matches(item.pattern, value)
    if isinstance(item, IsNull):
        present = item.field in row and row[item.field] is not None
        return present if item.negated else not present
    if isinstance(item, Not):
        return not evaluate(item.operand, row)
    if isinstance(item, And):
        return all(evaluate(operand, row) for operand in item.operands)
    if isinstance(item, Or):
        return any(evaluate(operand, row) for operand in item.operands)
    raise AdapterError(f"unknown filter expression: {item!r}")


# -- constant folding --------------------------------------------------------------------------


@dataclass
class _FieldConstraints:
    """What a conjunction has said so far about one scalar field.

    Only facts that hold for *every* value the field can take are recorded, so an unsatisfiable
    set really is unsatisfiable rather than merely unlikely.
    """

    equals: list[Any] = field(default_factory=list)
    #: ``(literal, exclusive)`` pairs: the field is above (or at) this value.
    lowers: list[tuple[Any, bool]] = field(default_factory=list)
    #: ``(literal, exclusive)`` pairs: the field is below (or at) this value.
    uppers: list[tuple[Any, bool]] = field(default_factory=list)
    #: One list per ``in`` node; the field is a member of each of them.
    members: list[list[Any]] = field(default_factory=list)
    #: Values the field is known *not* to hold (``!=`` and ``not in``).
    exclusions: list[Any] = field(default_factory=list)


def _literal_compare(left: Any, operator: str, right: Any) -> bool | None:
    """Compare two literals, or ``None`` when they are not comparable at all.

    ``None`` is what keeps the folding sound: a pair it cannot order (an integer and a string, or
    a boolean and a number) is "no conclusion", never a contradiction.
    """
    if isinstance(left, bool) != isinstance(right, bool):
        return None
    operator = canonical_operator(operator)
    try:
        if operator == "eq":
            return left == right
        if operator == "ne":
            return left != right
        if operator == "gt":
            return left > right
        if operator == "ge":
            return left >= right
        if operator == "lt":
            return left < right
        if operator == "le":
            return left <= right
    except TypeError:
        return None
    return None


def _conjuncts(item: FilterExpression) -> list[FilterExpression]:
    """The leaves a conjunction conjoins, with nested ``And`` nodes flattened.

    Anything that is not an ``And`` is returned as itself: a disjunction or negated subtree is a
    conjunct this module cannot draw bounds from, and ignoring it only costs precision.
    """
    if isinstance(item, And):
        return [leaf for operand in item.operands for leaf in _conjuncts(operand)]
    return [item]


def _add_constraint(fields: dict[str, _FieldConstraints], leaf: FilterExpression) -> None:
    """Record what one leaf says about its field, if it says something orderable."""
    if isinstance(leaf, Filter):
        constraints = fields.setdefault(leaf.field, _FieldConstraints())
        operator = canonical_operator(leaf.operator)
        if operator == "eq":
            constraints.equals.append(leaf.value)
        elif operator == "ne":
            constraints.exclusions.append(leaf.value)
        elif operator in ("gt", "ge"):
            constraints.lowers.append((leaf.value, operator == "gt"))
        elif operator in ("lt", "le"):
            constraints.uppers.append((leaf.value, operator == "lt"))
        return
    if isinstance(leaf, InSet):
        constraints = fields.setdefault(leaf.field, _FieldConstraints())
        if leaf.negated:
            constraints.exclusions.extend(leaf.values)
        else:
            constraints.members.append(list(leaf.values))


def _intersect_members(groups: list[list[Any]]) -> list[Any] | None:
    """Values every ``in`` list contains, or ``None`` when the conjunction has no ``in`` node."""
    members: list[Any] | None = None
    for group in groups:
        if members is None:
            members = list(group)
            continue
        members = [
            value for value in members if any(_literal_compare(value, "eq", other) is True for other in group)
        ]
    return members


def _member_status(value: Any, constraints: _FieldConstraints) -> bool | None:
    """Whether one candidate value satisfies the constraints; ``None`` when that cannot be told."""
    checks: list[bool | None] = []
    for bound, exclusive in constraints.lowers:
        checks.append(_literal_compare(value, "gt" if exclusive else "ge", bound))
    for bound, exclusive in constraints.uppers:
        checks.append(_literal_compare(value, "lt" if exclusive else "le", bound))
    for exclusion in constraints.exclusions:
        comparison = _literal_compare(value, "eq", exclusion)
        checks.append(None if comparison is None else not comparison)
    for other in constraints.equals:
        checks.append(_literal_compare(value, "eq", other))
    if any(check is False for check in checks):
        return False
    return True if all(check is True for check in checks) else None


def _satisfiable(constraints: _FieldConstraints) -> bool:
    """Whether some value could satisfy every constraint a conjunction put on one field."""
    for left in constraints.equals:
        for right in constraints.equals:
            if _literal_compare(left, "eq", right) is False:
                return False
    for value in constraints.equals:
        for bound, exclusive in constraints.lowers:
            if _literal_compare(value, "gt" if exclusive else "ge", bound) is False:
                return False
        for bound, exclusive in constraints.uppers:
            if _literal_compare(value, "lt" if exclusive else "le", bound) is False:
                return False
        for exclusion in constraints.exclusions:
            if _literal_compare(value, "eq", exclusion) is True:
                return False
    members = _intersect_members(constraints.members)
    if members is not None:
        if not members:
            return False
        for value in constraints.equals:
            if all(_literal_compare(value, "eq", member) is False for member in members):
                return False
        if all(_member_status(member, constraints) is False for member in members):
            return False
    for lower, lower_exclusive in constraints.lowers:
        for upper, upper_exclusive in constraints.uppers:
            relation = _literal_compare(lower, "gt", upper)
            if relation is True:
                return False
            if relation is None:
                continue
            if _literal_compare(lower, "eq", upper) is True and (lower_exclusive or upper_exclusive):
                return False
    return True


def _conjunction_is_impossible(item: And) -> bool:
    """Whether the conjoined bounds, equalities and memberships on one field exclude every value."""
    fields: dict[str, _FieldConstraints] = {}
    for leaf in _conjuncts(item):
        _add_constraint(fields, leaf)
    return any(not _satisfiable(constraints) for constraints in fields.values())


def constant_truth(item: FilterExpression) -> bool | None:
    """Whether ``item`` holds for every row (``True``), for no row (``False``), or for some rows.

    The answer is deliberately conservative: it is ``True``/``False`` only where the tree proves
    it -- an empty ``in`` list, a negation of something proven, a conjunction whose per-field
    bounds, equalities and set memberships cannot all hold, and the boolean combinations of those.
    Everything else is ``None``: a predicate that is merely *likely* constant must not be folded,
    because the answer decides whether a backend refusal is a defect.

    A predicate proven ``True`` is equivalent to no predicate at all. That equivalence is why this
    lives next to :func:`evaluate`: the same semantics, read abstractly instead of per row.
    """
    if isinstance(item, RawFilter):
        return None
    if isinstance(item, Filter):
        return None
    if isinstance(item, InSet):
        if item.values:
            return None
        # Membership in nothing matches no row; its negation matches every row.
        return item.negated
    if isinstance(item, (Like, IsNull)):
        return None
    if isinstance(item, Not):
        inner = constant_truth(item.operand)
        return None if inner is None else not inner
    if isinstance(item, And):
        truths = [constant_truth(operand) for operand in item.operands]
        if any(truth is False for truth in truths):
            return False
        if all(truth is True for truth in truths):
            return True
        return False if _conjunction_is_impossible(item) else None
    if isinstance(item, Or):
        truths = [constant_truth(operand) for operand in item.operands]
        if any(truth is True for truth in truths):
            return True
        return False if all(truth is False for truth in truths) else None
    raise AdapterError(f"unknown filter expression: {item!r}")


# -- structural signature ----------------------------------------------------------------------


def iter_leaves(item: FilterExpression) -> list[FilterExpression]:
    """The comparison-level leaves, in the order a renderer meets them.

    This is the numbering a :class:`~vdbsmith.models.TemplateSlot` indexes into, so the
    generator (which chooses slots) and the adapter (which renders them) must use this one
    traversal. It is structural: ``Not`` and the boolean nodes recurse, everything else is a leaf.
    """
    if isinstance(item, Filter | InSet | Like | IsNull | RawFilter):
        return [item]
    if isinstance(item, Not):
        return iter_leaves(item.operand)
    if isinstance(item, And | Or):
        return [leaf for operand in item.operands for leaf in iter_leaves(operand)]
    raise AdapterError(f"unknown filter expression: {item!r}")


def leaf_capability(item: FilterExpression) -> str:
    """Which ``FILTER_*`` capability a backend needs to express this leaf."""
    if isinstance(item, Filter):
        return FILTER_COMPARISON
    if isinstance(item, InSet):
        return FILTER_IN
    if isinstance(item, Like):
        return FILTER_LIKE
    if isinstance(item, IsNull):
        return FILTER_NULL
    if isinstance(item, RawFilter):
        return "raw"
    raise AdapterError(f"not a leaf: {item!r}")


def referenced_fields(item: FilterExpression) -> frozenset[str]:
    """Every field name the expression reads."""
    if isinstance(item, Filter | InSet | Like | IsNull):
        return frozenset({item.field})
    if isinstance(item, RawFilter):
        return frozenset()
    if isinstance(item, Not):
        return referenced_fields(item.operand)
    if isinstance(item, And | Or):
        return frozenset().union(*(referenced_fields(operand) for operand in item.operands))
    raise AdapterError(f"unknown filter expression: {item!r}")


def size(item: FilterExpression) -> int:
    """Number of comparison leaves in the tree."""
    if isinstance(item, Filter | InSet | Like | IsNull | RawFilter):
        return 1
    if isinstance(item, Not):
        return size(item.operand)
    if isinstance(item, And | Or):
        return sum(size(operand) for operand in item.operands)
    raise AdapterError(f"unknown filter expression: {item!r}")


def shape(item: FilterExpression) -> str:
    """A bounded, black-box name for a filter's structure.

    A leaf keeps its own operator spelling -- ``filter:gt`` is the feature the single-comparison
    phases have always emitted, and renaming it would invalidate every stored coverage record.
    Composite nodes name their shape and recurse, so ``(a && b)`` and ``(b && a)`` differ even
    though they are equivalent queries.
    """
    if isinstance(item, Filter):
        return item.operator
    if isinstance(item, InSet):
        return "not_in" if item.negated else "in"
    if isinstance(item, Like):
        return "like"
    if isinstance(item, IsNull):
        return "not_null" if item.negated else "is_null"
    if isinstance(item, RawFilter):
        return "raw"
    if isinstance(item, Not):
        return f"not({shape(item.operand)})"
    if isinstance(item, (And, Or)):
        joiner = "," if isinstance(item, And) else "|"
        return ("and(" if isinstance(item, And) else "or(") + joiner.join(shape(operand) for operand in item.operands) + ")"
    raise AdapterError(f"unknown filter expression: {item!r}")
