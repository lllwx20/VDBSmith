"""Property tests for the axis-based generator.

Where ``test_generator.py`` pins concrete shapes (a golden suite), these tests state
properties that must hold for every input in a domain and let Hypothesis search for
counterexamples. A failure here arrives with a minimised reproducing example, which is a
materially different debugging experience from a hand-written case.

Reproducibility: the profile is deterministic by default so a normal run is stable, and
only explores the wider search space when ``vdbsmith_DERANDOMIZE=0`` is set.
"""

from __future__ import annotations

import os
import random
import unittest
from dataclasses import replace

from hypothesis import HealthCheck, given, settings, strategies as st

from support import make_state

from vdbsmith.adapters.milvus import MILVUS_VOCABULARY

from vdbsmith.axes import (
    DEFAULT_AXES,
    invalid_limits,
    VALID_LIMITS,
    Axis,
    FilterAxis,
    LimitAxis,
    MetricAxis,
    QueryAxes,
    QueryContext,
    TextAxis,
    VectorAxis,
    VectorFieldAxis,
)
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import Filter, Phase, QueryKind, QuerySpec

settings.register_profile(
    "vdbsmith",
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    derandomize=os.environ.get("vdbsmith_DERANDOMIZE", "1") != "0",
)
settings.load_profile("vdbsmith")

# --------------------------------------------------------------------------------------
# shared strategies
# --------------------------------------------------------------------------------------

FIELD_NAMES = ["year", "category", "active", "n"]
FIELD_TYPES = st.sampled_from(["int", "string", "bool"])
SCALAR_FIELDS = st.dictionaries(st.sampled_from(FIELD_NAMES), FIELD_TYPES, max_size=3)
PHASES = st.sampled_from([Phase.VALID, Phase.BOUNDARY, Phase.INVALID])
SEEDS = st.integers(min_value=0, max_value=10_000)
KIND_SETS = st.sampled_from(
    [
        tuple(QueryKind),
        (QueryKind.VECTOR,),
        (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR),
    ]
)


@st.composite
def states(draw):
    return make_state(
        collection=draw(st.text(min_size=1, max_size=8)),
        vector_fields=draw(
            st.dictionaries(
                st.sampled_from(["embedding", "other"]),
                st.integers(min_value=1, max_value=6),
                min_size=1,
                max_size=2,
            )
        ),
        metric=draw(st.sampled_from(["COSINE", "L2", "IP"])),
        scalar_fields=draw(SCALAR_FIELDS),
        row_count=draw(st.integers(min_value=0, max_value=500)),
        output_fields=draw(st.tuples(st.sampled_from(FIELD_NAMES))),
    )


def generator_for(state, seed: int, **kwargs) -> QueryGenerator:
    """A generator wired the way the engine wires it, for the backend this suite targets."""
    kwargs.setdefault("vocabulary", MILVUS_VOCABULARY)
    return QueryGenerator(state, seed, **kwargs)


def context_for(state, kind=QueryKind.FILTERED_VECTOR) -> QueryContext:
    return QueryContext(kind=kind, supports_filter=True, scalar_fields=dict(state.scalar_fields))


# --------------------------------------------------------------------------------------
# determinism and identity
# --------------------------------------------------------------------------------------


class DeterminismProperties(unittest.TestCase):
    @given(state=states(), seed=SEEDS, count=st.integers(min_value=0, max_value=15), phase=PHASES)
    def test_same_seed_yields_an_identical_sequence(self, state, seed, count, phase):
        first = generator_for(state, seed).generate(count, phase)
        second = generator_for(state, seed).generate(count, phase)
        self.assertEqual([q.to_dict() for q in first], [q.to_dict() for q in second])

    @given(state=states(), seed=SEEDS, phase=PHASES)
    def test_query_ids_are_independent_of_generation_order(self, state, seed, phase):
        queries = list(generator_for(state, seed).generate(3, phase))
        generator = generator_for(state, 0)
        for query in queries:
            self.assertEqual(generator._with_id(query).query_id, query.query_id)

    @given(state=states(), seed=SEEDS, phase=PHASES)
    def test_query_id_depends_on_every_content_field(self, state, seed, phase):
        query = next(generator_for(state, seed).generate(1, phase))
        generator = generator_for(state, 0)
        self.assertEqual(generator._with_id(query).query_id, query.query_id)
        # Rewriting provenance must not move the id.
        relabelled = generator._with_id(
            QuerySpec(**{**query.__dict__, "query_id": "", "parent_id": "q-somewhere"})
        )
        self.assertEqual(relabelled.query_id, query.query_id)
        # Rewriting a content field must move it.
        self.assertNotEqual(
            generator._with_id(replace(query, limit=query.limit + 1)).query_id, query.query_id
        )


# --------------------------------------------------------------------------------------
# axis domains
# --------------------------------------------------------------------------------------


class LimitDomainProperties(unittest.TestCase):
    @given(state=states(), seed=SEEDS)
    def test_valid_phase_limits_stay_in_the_valid_domain(self, state, seed):
        for query in generator_for(state, seed).generate(20, Phase.VALID):
            self.assertIn(query.limit, VALID_LIMITS)

    @given(state=states(), seed=SEEDS)
    def test_invalid_phase_limits_stay_in_the_invalid_domain(self, state, seed):
        for query in generator_for(state, seed).generate(20, Phase.INVALID):
            self.assertIn(query.limit, invalid_limits(MILVUS_VOCABULARY))

    @given(state=states(), seed=SEEDS)
    def test_boundary_phase_limits_are_bounded_by_the_state(self, state, seed):
        allowed = {1, max(1, state.row_count), 10000}
        for query in generator_for(state, seed).generate(20, Phase.BOUNDARY):
            self.assertIn(query.limit, allowed)

    @given(
        row_count=st.integers(min_value=0, max_value=500),
        current=st.integers(min_value=-5, max_value=20000),
        phase=PHASES,
    )
    def test_limit_mutation_never_repeats_the_current_value(self, row_count, current, phase):
        state = make_state(row_count=row_count)
        axis = LimitAxis()
        for seed in range(20):
            drawn = axis.mutate(random.Random(seed), state, phase, None, current)
            self.assertNotEqual(drawn, current)
            allowed = (1, 5, 10, 20) if phase is Phase.VALID else (0, 1, 10000, -1)
            self.assertIn(drawn, allowed)


class VectorDomainProperties(unittest.TestCase):
    @given(state=states(), seed=SEEDS, phase=PHASES)
    def test_vector_length_matches_the_declared_vector_field(self, state, seed, phase):
        for query in generator_for(state, seed).generate(15, phase):
            self.assertEqual(len(query.vector), state.vector_fields[query.vector_field])

    @given(state=states(), seed=SEEDS, phase=PHASES)
    def test_vector_mutation_changes_exactly_one_coordinate(self, state, seed, phase):
        query = next(generator_for(state, seed).generate(1, phase))
        for trial in range(10):
            mutated = VectorAxis().mutate(random.Random(trial), state, phase, None, query.vector)
            self.assertNotEqual(mutated, query.vector)
            differing = [i for i, (a, b) in enumerate(zip(mutated, query.vector)) if a != b]
            self.assertEqual(len(differing), 1, f"coordinates changed: {differing}")


# --------------------------------------------------------------------------------------
# filter domains
# --------------------------------------------------------------------------------------


class FilterDomainProperties(unittest.TestCase):
    @given(state=states(), seed=SEEDS, phase=PHASES)
    def test_filter_values_match_the_declared_scalar_type(self, state, seed, phase):
        for query in generator_for(state, seed).generate(20, phase):
            if query.filter is None:
                continue
            declared = state.scalar_fields[query.filter.field]
            with self.subTest(field=query.filter.field, declared=declared):
                self.assertIn(query.filter.value, FilterAxis.VALUES[declared])
                self.assertIn(query.filter.operator, FilterAxis.OPERATORS[declared])

    @given(state=states(), seed=SEEDS, phase=PHASES)
    def test_filters_are_absent_when_there_are_no_scalar_fields(self, state, seed, phase):
        bare = make_state(vector_fields=state.vector_fields, scalar_fields={})
        for query in generator_for(bare, seed).generate(15, phase):
            self.assertIsNone(query.filter)

    @given(scalar_fields=SCALAR_FIELDS, seed=st.integers(min_value=0, max_value=500))
    def test_filter_mutation_always_yields_a_different_filter(self, scalar_fields, seed):
        state = make_state(scalar_fields=scalar_fields)
        axis = FilterAxis()
        context = context_for(state)
        for name in scalar_fields:
            current = Filter(name, "eq", None)
            mutated = axis.mutate(random.Random(seed), state, Phase.VALID, context, current)
            if mutated is None:
                continue
            self.assertNotEqual(mutated, current)

    @given(scalar_fields=SCALAR_FIELDS)
    def test_declared_alternatives_match_the_pools(self, scalar_fields):
        alternatives = FilterAxis.alternatives(scalar_fields)
        self.assertEqual(
            len(alternatives),
            sum(
                len(FilterAxis.OPERATORS.get(kind, FilterAxis.OPERATORS["string"]))
                * len(FilterAxis.VALUES.get(kind, FilterAxis.VALUES["string"]))
                for kind in scalar_fields.values()
            ),
        )
        for item in alternatives:
            kind = FilterAxis.resolve_type(scalar_fields, item.field)
            self.assertIn(item.value, FilterAxis.VALUES[kind])
            self.assertIn(item.operator, FilterAxis.OPERATORS[kind])


# --------------------------------------------------------------------------------------
# mutation contract
# --------------------------------------------------------------------------------------


class MutationProperties(unittest.TestCase):
    @given(state=states(), seed=SEEDS, phase=PHASES, kinds=KIND_SETS, supports_filter=st.booleans())
    def test_mutation_preserves_phase_and_parent_link(self, state, seed, phase, kinds, supports_filter):
        generator = generator_for(state, seed, supported_kinds=kinds, supports_filter=supports_filter)
        parent = next(generator.generate(1, Phase.INVALID))
        child = generator.mutate(parent, phase)
        self.assertEqual(child.phase, parent.phase)
        self.assertEqual(child.parent_id, parent.query_id)
        self.assertNotEqual(child.query_id, parent.query_id)

    @given(state=states(), seed=SEEDS, phase=PHASES, supports_filter=st.booleans())
    def test_mutation_changes_only_mutable_content_fields(self, state, seed, phase, supports_filter):
        generator = generator_for(state, seed, supports_filter=supports_filter)
        parent = next(generator.generate(1, Phase.INVALID))
        mutated = generator.mutate(parent, phase)
        changed = {
            name
            for name in ("vector", "limit", "filter", "vector_field", "metric", "kind")
            if getattr(mutated, name) != getattr(parent, name)
        }
        self.assertTrue(
            changed <= {"vector", "limit", "filter", "kind"},
            f"immutable fields changed: {sorted(changed - {'vector', 'limit', 'filter', 'kind'})}",
        )
        if "filter" in changed:
            # The invariant is that the child is a filtered-vector query, not that the kind field
            # *changed*: a parent whose kind was already FILTERED_VECTOR keeps it, so only the
            # filter differs. (The deterministic phases do attach filters to vector-kind queries,
            # which is exactly what this branch repairs.)
            self.assertIs(mutated.kind, QueryKind.FILTERED_VECTOR)

    @given(state=states(), seed=SEEDS, phase=PHASES)
    def test_mutation_is_reproducible(self, state, seed, phase):
        parent = next(generator_for(state, seed).generate(1, Phase.INVALID))
        first = generator_for(state, seed).mutate(parent, phase).to_dict()
        second = generator_for(state, seed).mutate(parent, phase).to_dict()
        self.assertEqual(first, second)

    @given(state=states(), seed=SEEDS, phase=PHASES)
    def test_mutation_always_produces_a_different_query(self, state, seed, phase):
        generator = generator_for(state, seed)
        parent = next(generator.generate(1, Phase.INVALID))
        mutated = generator.mutate(parent, phase)
        self.assertNotEqual(QueryGenerator.to_dict(mutated), QueryGenerator.to_dict(parent))

    @given(state=states(), seed=SEEDS)
    def test_mutation_cannot_introduce_a_filter(self, state, seed):
        # supports_filter only gates filter production; it does not restrict the kind. With
        # the kind set narrowed as well, filtered_vector cannot appear at all.
        generator = generator_for(
            state, seed, supports_filter=False, supported_kinds=(QueryKind.VECTOR,)
        )
        parent = next(generator.generate(1, Phase.INVALID))
        self.assertIs(parent.kind, QueryKind.VECTOR)
        for phase in (Phase.VALID, Phase.BOUNDARY, Phase.INVALID):
            mutated = generator.mutate(parent, phase)
            self.assertIsNone(mutated.filter)
            self.assertIs(mutated.kind, QueryKind.VECTOR)


# --------------------------------------------------------------------------------------
# axis registry
# --------------------------------------------------------------------------------------


class AxisRegistryProperties(unittest.TestCase):
    def test_default_draw_order_is_declared_not_implied(self):
        self.assertEqual(QueryAxes().names(), ["limit", "vector_field", "vector", "filter", "text"])

    def test_every_default_axis_satisfies_the_protocol(self):
        # Note: runtime_checkable protocols verify method presence only, so data members
        # are asserted explicitly rather than inferred from isinstance().
        for axis in DEFAULT_AXES:
            with self.subTest(axis=axis.name):
                self.assertIsInstance(axis.name, str)
                self.assertIsInstance(axis.mutable, bool)
                self.assertTrue(callable(axis.sample))
                self.assertTrue(callable(axis.mutate))

    def test_a_class_without_the_axis_methods_is_not_an_axis(self):
        class NotAnAxis:
            name = "nope"
            mutable = False

        self.assertNotIsInstance(NotAnAxis(), Axis)
        self.assertIsInstance(DEFAULT_AXES[0], Axis)

    def test_duplicate_axis_names_are_rejected(self):
        with self.assertRaises(ValueError):
            QueryAxes((LimitAxis(), LimitAxis()))

    def test_generator_rejects_an_axis_set_without_a_mutable_implementation(self):
        with self.assertRaises(ValueError):
            QueryGenerator(make_state(), 0, axes=QueryAxes((MetricAxis(), TextAxis())))

    def test_generator_rejects_an_empty_kind_set(self):
        with self.assertRaises(ValueError):
            QueryGenerator(make_state(), 0, supported_kinds=())

    @given(state=states(), seed=st.integers(min_value=0, max_value=500))
    def test_a_custom_axis_set_is_honoured(self, state, seed):
        axes = QueryAxes((LimitAxis(), VectorFieldAxis(), VectorAxis(), TextAxis()))
        generator = generator_for(state, seed, axes=axes, supports_filter=False)
        self.assertEqual(generator.axis_names(), ["limit", "vector_field", "vector", "text"])
        for query in generator.generate(5, Phase.INVALID):
            self.assertIn(query.limit, invalid_limits(MILVUS_VOCABULARY))
