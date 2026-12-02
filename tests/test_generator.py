"""Baseline invariants for deterministic query generation.

These tests pin the *current* generation distributions. When a later step widens a
value domain on purpose, the corresponding expectation here must be updated in the
same change -- that is the point of this file.
"""

from __future__ import annotations

import collections
import unittest
from dataclasses import replace

from support import DEFAULT_DIMENSION, make_state

from vdbsmith.adapters.milvus import MILVUS_VOCABULARY
from vdbsmith.expressions import iter_leaves, leaf_capability, referenced_fields, shape as filter_shape
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import IsNull, Phase, QueryKind, QuerySpec  # QuerySpec used in type hints below
from vdbsmith.state import ColumnProfile, StateProfile, TextProfile


def generate(state=None, seed: int = 7, count: int = 12, phase: Phase = Phase.VALID) -> list[QuerySpec]:
    generator = QueryGenerator(state or make_state(), seed)
    return list(generator.generate(count, phase))


class ExpressionEquivalenceGenerationTests(unittest.TestCase):
    def test_rate_attaches_a_rewrite_without_changing_the_base_filter(self):
        generator = QueryGenerator(
            make_state(),
            seed=7,
            scalar_query_rate=1.0,
            expr_equiv_rate=1.0,
        )
        queries = list(generator.generate(30, Phase.RANDOM))
        rewritten = [query for query in queries if query.equivalent_filter is not None]
        self.assertTrue(rewritten)
        for query in rewritten:
            self.assertIsNotNone(query.filter)
            self.assertNotEqual(repr(query.filter), repr(query.equivalent_filter))


class DeterminismTests(unittest.TestCase):
    def test_same_seed_same_sequence(self):
        first = [query.to_dict() for query in generate(count=15)]
        second = [query.to_dict() for query in generate(count=15)]
        self.assertEqual(first, second)

    def test_different_seed_changes_sequence(self):
        self.assertNotEqual(
            [query.query_id for query in generate(seed=1, count=10)],
            [query.query_id for query in generate(seed=2, count=10)],
        )

    def test_query_id_is_stable_for_identical_intent(self):
        # query_id must depend only on query content, not on generation order.
        first = generate(seed=3, count=1)[0]
        other = QueryGenerator(make_state(), seed=99)
        clone = other._with_id(first)
        self.assertEqual(clone.query_id, first.query_id)

    def test_query_id_ignores_query_id_and_parent_id(self):
        from dataclasses import replace
        query = generate(count=1)[0]
        rehashed = QueryGenerator(make_state(), 0)._with_id(
            replace(query, query_id="q-other", parent_id="q-parent")
        )
        self.assertEqual(rehashed.query_id, query.query_id)

    def test_changed_content_changes_query_id(self):
        from dataclasses import replace
        query = generate(count=1)[0]
        mutated = QueryGenerator(make_state(), 0)._with_id(replace(query, limit=query.limit + 1))
        self.assertNotEqual(mutated.query_id, query.query_id)

    def test_query_id_format(self):
        for query in generate(count=5):
            self.assertRegex(query.query_id, r"^q-[0-9a-f]{16}$")


class ShapeTests(unittest.TestCase):
    def test_vector_length_matches_declared_dimension(self):
        state = make_state(vector_fields={"embedding": 6})
        for query in generate(state=state, count=10):
            self.assertEqual(len(query.vector), 6)

    def test_collection_and_metric_come_from_state(self):
        state = make_state(collection="other", metric="L2")
        for query in generate(state=state, count=8):
            self.assertEqual(query.collection, "other")
            self.assertEqual(query.metric, "L2")

    def test_search_params_and_output_fields_are_propagated(self):
        state = make_state(search_params={"ef": 64}, output_fields=("category",))
        for query in generate(state=state, count=6):
            self.assertEqual(query.search_params, {"ef": 64})
            self.assertEqual(query.output_fields, ("category",))

    def test_generate_returns_an_iterator_and_validates_count(self):
        generator = QueryGenerator(make_state(), 1)
        stream = generator.generate(2)
        self.assertIs(iter(stream), stream)
        self.assertEqual(len(list(stream)), 2)
        with self.assertRaises(ValueError):
            list(generator.generate(-1))

    def test_invalid_state_is_rejected_at_construction(self):
        with self.assertRaises(ValueError):
            QueryGenerator(make_state(vector_fields={}), 0)


class PhaseTests(unittest.TestCase):
    def test_valid_phase_limits(self):
        for query in generate(count=40, phase=Phase.VALID):
            self.assertIn(query.limit, {1, 5, 10, 20})
            self.assertEqual(query.phase, Phase.VALID)

    def test_boundary_phase_includes_extremes(self):
        limits = {query.limit for query in generate(count=40, phase=Phase.BOUNDARY)}
        self.assertTrue(limits <= {1, 50, 10000}, limits)
        self.assertTrue(limits & {50, 10000}, "boundary phase should reach beyond the valid domain")

    def test_invalid_phase_only_breaks_limit(self):
        for query in generate(count=40, phase=Phase.INVALID):
            self.assertIn(query.limit, {0, -1, 16385})
            # The surrounding request shape stays intact: one field is violated per query.
            self.assertEqual(len(query.vector), DEFAULT_DIMENSION)
            self.assertEqual(query.collection, "demo")

    def test_hybrid_queries_carry_text_only(self):
        for query in generate(count=20):
            if query.kind is QueryKind.HYBRID:
                self.assertIsNotNone(query.text)
            else:
                self.assertIsNone(query.text)


class FilterTests(unittest.TestCase):
    def test_no_filter_without_scalar_fields(self):
        state = make_state(scalar_fields={})
        for query in generate(state=state, count=30, phase=Phase.BOUNDARY):
            self.assertIsNone(query.filter)

    def test_valid_phase_filters_only_on_filtered_vector_queries(self):
        for query in generate(count=40, phase=Phase.VALID):
            if query.kind is QueryKind.FILTERED_VECTOR:
                self.assertIsNotNone(query.filter)
            else:
                self.assertIsNone(query.filter)

    def test_boundary_phase_always_filters_when_scalar_fields_exist(self):
        for query in generate(count=40, phase=Phase.BOUNDARY):
            self.assertIsNotNone(query.filter)

    def test_filter_field_and_value_match_declared_type(self):
        for query in generate(count=60, phase=Phase.BOUNDARY):
            spec = query.filter
            self.assertIsNotNone(spec)
            kind = make_state().scalar_fields[spec.field]
            if kind == "int":
                self.assertIsInstance(spec.value, int)
                self.assertIn(spec.operator, {"eq", "gt", "lt"})
            elif kind == "bool":
                self.assertIsInstance(spec.value, bool)
                self.assertEqual(spec.operator, "eq")
            else:
                self.assertIsInstance(spec.value, str)
                self.assertEqual(spec.operator, "eq")


class MutateTests(unittest.TestCase):
    def test_mutate_records_parent_and_preserves_phase(self):
        parent = generate(count=1, phase=Phase.BOUNDARY)[0]
        generator = QueryGenerator(make_state(), 11)
        for _ in range(30):
            child = generator.mutate(parent, Phase.BOUNDARY)
            self.assertEqual(child.parent_id, parent.query_id)
            self.assertEqual(child.phase, parent.phase)

    def test_mutate_changes_exactly_one_content_field(self):
        parent = generate(count=1)[0]
        generator = QueryGenerator(make_state(), 11)
        for _ in range(30):
            child = generator.mutate(parent, Phase.BOUNDARY)
            changed = [
                name
                for name in ("vector", "limit", "filter", "kind")
                if getattr(child, name) != getattr(parent, name)
            ]
            self.assertEqual(len(changed), 1, f"unexpected multi-field mutation: {changed}")

    def test_mutate_never_returns_an_unchanged_query(self):
        # The limit domain redraw can land on the parent's value, so the child must be
        # redrawn rather than returned unchanged. Note that dataclasses.replace copies the
        # query_id verbatim, so a hand-built parent must be re-normalised first.
        for limit in (1, 5, 10, 20):
            parent = QueryGenerator(make_state(), 0)._with_id(replace(generate(count=1)[0], limit=limit))
            self.assertEqual(parent.limit, limit)
            for seed in range(40):
                child = QueryGenerator(make_state(), seed).mutate(parent, Phase.VALID)
                self.assertNotEqual(child.query_id, parent.query_id, f"unchanged child for limit={limit} seed={seed}")

    def test_mutate_is_reproducible(self):
        parent = generate(count=1)[0]
        first = QueryGenerator(make_state(), 5).mutate(parent, Phase.VALID).to_dict()
        second = QueryGenerator(make_state(), 5).mutate(parent, Phase.VALID).to_dict()
        self.assertEqual(first, second)

    def test_mutate_uses_the_requested_phase_value_domain(self):
        parent = generate(count=1, phase=Phase.VALID)[0]
        valid_limits = {QueryGenerator(make_state(), seed).mutate(parent, Phase.VALID).limit for seed in range(40)}
        invalid_limits = {QueryGenerator(make_state(), seed).mutate(parent, Phase.INVALID).limit for seed in range(40)}
        self.assertTrue(valid_limits <= {1, 5, 10, 20}, valid_limits)
        self.assertTrue(invalid_limits <= {0, 1, 10000, -1}, invalid_limits)

    def test_filter_mutation_switches_kind_to_filtered_vector(self):
        parent = generate(count=1)[0]
        seen_filter_mutation = False
        generator = QueryGenerator(make_state(), 2)
        for _ in range(80):
            child = generator.mutate(parent, Phase.VALID)
            if child.filter != parent.filter:
                seen_filter_mutation = True
                self.assertIs(child.kind, QueryKind.FILTERED_VECTOR)
        self.assertTrue(seen_filter_mutation, "filter mutation branch was never selected")

    def test_mutation_without_scalar_fields_stays_on_vector_and_limit(self):
        state = make_state(scalar_fields={})
        parent = QueryGenerator(state, 1).generate(1, Phase.VALID).__next__()
        generator = QueryGenerator(state, 4)
        for _ in range(30):
            child = generator.mutate(parent, Phase.VALID)
            self.assertIsNone(child.filter)
            self.assertEqual(child.kind, parent.kind)


class RandomPhaseTests(unittest.TestCase):
    """The ``random`` phase draws its own values and must not consult the axes."""

    def random_generator(self, seed: int = 7, reversed_range_rate: float = 0.0, **state_overrides) -> QueryGenerator:
        """A generator narrowed the way the engine narrows it: no hybrid, no unanswerable kinds.

        The vocabulary is the backend's, because that is what the engine injects before a run;
        without it the drawer would have no ceiling, no parameter pool and no range pair.
        """
        generator = QueryGenerator(
            make_state(**state_overrides),
            seed,
            reversed_range_rate=reversed_range_rate,
            vocabulary=MILVUS_VOCABULARY,
        )
        # Mirrors the engine: every kind the vocabulary offers, minus the ones this schema cannot
        # serve -- both a filtered search and a scalar query need a scalar field.
        generator.supported_kinds = tuple(
            kind
            for kind in MILVUS_VOCABULARY.supported_kinds
            if kind is not QueryKind.HYBRID
            and (kind is QueryKind.VECTOR or bool(generator.state.scalar_fields))
        )
        return generator

    def random_queries(
        self, count: int = 200, seed: int = 7, reversed_range_rate: float = 0.0, **state_overrides
    ) -> list[QuerySpec]:
        return list(
            self.random_generator(seed, reversed_range_rate=reversed_range_rate, **state_overrides).generate(
                count, Phase.RANDOM
            )
        )

    def test_queries_stay_inside_the_observed_schema(self):
        state = make_state()
        for query in self.random_queries(count=300):
            with self.subTest(query=query.query_id):
                self.assertIn(query.vector_field, state.vector_fields)
                self.assertEqual(len(query.vector), state.vector_fields[query.vector_field])
                self.assertEqual(query.collection, state.collection)
                self.assertEqual(query.metric, state.metric)
                self.assertEqual(query.phase, Phase.RANDOM)
                self.assertIn(
                    query.kind,
                    (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR, QueryKind.QUERY),
                )
                if query.filter is not None:
                    self.assertTrue(
                        referenced_fields(query.filter) <= set(state.scalar_fields),
                        referenced_fields(query.filter),
                    )
                # A scalar query is the one family whose whole content is the predicate.
                if query.kind is QueryKind.QUERY:
                    self.assertIsNotNone(query.filter)

    def test_a_narrowed_generator_never_emits_an_unsupported_kind(self):
        # The engine drops hybrid and, without scalar fields, filtered queries. Random mode must
        # respect that narrowing or it would produce queries the adapter refuses to serialize.
        generator = self.random_generator()
        generator.supported_kinds = (QueryKind.VECTOR,)
        kinds = {query.kind for query in generator.generate(200, Phase.RANDOM)}
        self.assertEqual(kinds, {QueryKind.VECTOR})

    def test_filter_support_flag_is_honoured(self):
        generator = self.random_generator()
        generator.supports_filter = False
        for query in generator.generate(200, Phase.RANDOM):
            self.assertIsNone(query.filter)

    def test_a_narrowed_vocabulary_keeps_the_draw_inside_what_the_backend_accepts(self):
        # A backend declares which filter nodes it can express, and the engine narrows the
        # generator accordingly, so a query the serializer would have to refuse is never drawn.
        from dataclasses import replace

        from vdbsmith.adapters.milvus import MilvusAdapter
        from vdbsmith.expressions import FILTER_LIKE, shape

        full = MilvusAdapter()
        drawn = [query.filter for query in self.random_queries(count=300) if query.filter is not None]
        self.assertTrue(any("like" in shape(item) for item in drawn), "no LIKE was drawn at all")

        narrowed_vocabulary = replace(full.vocabulary, filter_features=full.vocabulary.filter_features - {FILTER_LIKE})
        generator = QueryGenerator(make_state(), 7, vocabulary=narrowed_vocabulary)
        generator.supported_kinds = (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR)
        for query in generator.generate(200, Phase.RANDOM):
            if query.filter is None:
                continue
            self.assertNotIn("like", shape(query.filter))

    def test_limits_stay_inside_the_accepted_topk_range(self):
        # A top-k outside [1, 16384] is rejected before any search runs, so the random phase no
        # longer draws one: it tests the validator, not the search path. The ``invalid`` phase
        # owns 0/-1, and the accepted bound itself is still probed (see the next test).
        queries = self.random_queries(count=600)
        limits = [query.limit for query in queries]
        self.assertTrue(all(isinstance(limit, int) for limit in limits), limits)
        # The scalar-query family accepts `limit = 0` (it means every row there); a search does not.
        for query in queries:
            with self.subTest(query=query.query_id):
                if query.kind is QueryKind.QUERY:
                    self.assertTrue(0 <= query.limit <= 16384, query.limit)
                else:
                    self.assertTrue(1 <= query.limit <= 16384, query.limit)
        self.assertTrue(any(query.limit == 0 for query in queries), "no limit=0 was ever drawn")

    def test_limits_still_reach_the_top_of_the_accepted_range(self):
        # The point of the phase: values the deterministic phases never produce, up to and
        # including the largest accepted top-k.
        limits = {query.limit for query in self.random_queries(count=400)}
        self.assertTrue(max(limits) >= 16375, limits)
        self.assertTrue(min(limits) <= 20, limits)
        self.assertTrue(any(limit > 20 for limit in limits), limits)

    def test_kinds_cover_searches_and_scalar_queries(self):
        kinds = collections.Counter(query.kind for query in self.random_queries(count=600))
        self.assertEqual(
            set(kinds),
            {QueryKind.VECTOR, QueryKind.FILTERED_VECTOR, QueryKind.QUERY},
        )
        # The scalar-query share is the configured rate, within sampling noise.
        share = kinds[QueryKind.QUERY] / sum(kinds.values())
        self.assertGreater(share, 0.14)
        self.assertLess(share, 0.26)

    def test_operators_and_shapes_cover_more_than_the_axis_domain(self):
        # The axes only ever emit eq for strings and eq/gt/lt for ints, and never a boolean tree.
        filters = [query.filter for query in self.random_queries(count=400) if query.filter is not None]
        shapes = {filter_shape(item) for item in filters}
        self.assertTrue({">=", "<=", "!="} & shapes, shapes)
        self.assertTrue(any("(" in shape for shape in shapes), f"no compound filter was drawn: {shapes}")

    def test_search_params_are_randomised_per_query(self):
        params = [tuple(sorted(query.search_params.items(), key=str)) for query in self.random_queries(count=100)]
        self.assertGreater(len(set(params)), 1)
        self.assertTrue(any(query.search_params for query in self.random_queries(count=40)))

    def test_dependent_search_params_are_valid_for_the_page(self):
        # Milvus's HNSW rejects ef < k (k = limit + offset) and refine_k < 1; the generator raises
        # both before the query id and the request are built, so no drawn page can be rejected.
        for query in self.random_queries(count=1000):
            params = query.search_params
            top_k = query.limit + (query.offset or 0)
            with self.subTest(query=query.query_id, params=params, top_k=top_k):
                if "ef" in params:
                    self.assertGreaterEqual(params["ef"], 1)
                    self.assertGreaterEqual(params["ef"], top_k)
                if "refine_k" in params:
                    self.assertGreaterEqual(params["refine_k"], 1)

    def test_range_filter_is_paired_with_a_radius_in_the_order_the_metric_accepts(self):
        # Milvus rejects range_filter on its own (code 1100) and rejects a pair whose order does
        # not match the metric, so every drawn pair must be present and satisfiable. Both metric
        # families are covered because the required order is opposite between them.
        for metric in ("COSINE", "L2"):
            pairs = [
                params
                for params in (query.search_params for query in self.random_queries(count=600, metric=metric))
                if "range_filter" in params
            ]
            self.assertTrue(pairs, f"range_filter was never drawn for {metric}")
            for params in pairs:
                with self.subTest(metric=metric, params=params):
                    self.assertIn("radius", params)
                    if metric == "COSINE":
                        self.assertGreater(params["range_filter"], params["radius"])
                    else:
                        self.assertLess(params["range_filter"], params["radius"])

    def test_reversed_range_rate_reintroduces_the_rejected_order(self):
        # The rejection path must stay reachable on request: a run aimed at the validator can
        # turn it back on, and then the pair is exactly the one Milvus refuses.
        pairs = [
            params
            for params in (
                query.search_params for query in self.random_queries(count=300, reversed_range_rate=1.0)
            )
            if "range_filter" in params
        ]
        self.assertTrue(pairs, "range_filter was never drawn")
        self.assertTrue(
            all(params["range_filter"] <= params["radius"] for params in pairs), pairs
        )

    def test_reversed_range_rate_is_off_by_default(self):
        params = [query.search_params for query in self.random_queries(count=400)]
        self.assertEqual(self.random_generator().reversed_range_rate, 0.0)
        self.assertFalse(
            any(
                item.get("range_filter", 0.0) <= item["radius"] for item in params if "range_filter" in item
            ),
            "a rejected range pair was drawn while the rate is zero",
        )

    def test_a_configured_range_pair_is_ordered_for_the_metric_too(self):
        # State search parameters are the base every random query starts from, so a pair the
        # user configured is re-ordered as well -- otherwise every query in the run would be a
        # rejected one. Names the random pool does not own survive untouched (pool names, such
        # as nprobe, are redrawn per query on purpose).
        queries = [
            query
            for query in self.random_queries(
                count=50, search_params={"range_filter": 2.0, "radius": 1.0, "ef_search_hint": 8}
            )
            # A scalar query has no index parameters, so there is no range pair to order.
            if query.kind is not QueryKind.QUERY
        ]
        self.assertTrue(queries)
        for query in queries:
            with self.subTest(query=query.query_id):
                self.assertGreater(query.search_params["range_filter"], query.search_params["radius"])
                self.assertEqual(query.search_params["ef_search_hint"], 8)

    def test_a_drawn_filter_always_comes_with_a_matching_kind(self):
        for query in self.random_queries(count=300):
            if query.kind is QueryKind.QUERY:
                # A scalar query is nothing but its predicate.
                self.assertIsNotNone(query.filter, query.query_id)
            elif query.filter is not None:
                self.assertEqual(query.kind, QueryKind.FILTERED_VECTOR, query.query_id)
            else:
                self.assertEqual(query.kind, QueryKind.VECTOR, query.query_id)

    def test_random_phase_is_reproducible_from_a_seed(self):
        first = [query.to_dict() for query in self.random_queries(seed=11, count=40)]
        second = [query.to_dict() for query in self.random_queries(seed=11, count=40)]
        self.assertEqual(first, second)

    def test_random_phase_never_consults_the_axes(self):
        # The invariant behind "the random phase cannot shift the deterministic stream": it does
        # not go through QueryAxes at all. Sharing the RNG is fine -- consuming RNG values is
        # what any draw does -- but touching the axis set would be a coupling bug.
        generator = self.random_generator(seed=5)
        recorder = _RecordingAxes()
        generator.axes = recorder
        list(generator.generate(30, Phase.RANDOM))
        self.assertEqual(recorder.calls, [])

    def test_deterministic_phases_still_use_the_axes(self):
        # The complement of the test above, so it cannot pass by the axes being unused entirely.
        generator = QueryGenerator(make_state(), 5)
        recorder = _RecordingAxes()
        generator.axes = recorder
        list(generator.generate(3, Phase.VALID))
        self.assertEqual(len(recorder.calls), 3)

    def test_random_phase_serializes_no_filters_without_a_schema(self):
        for query in self.random_queries(count=100, scalar_fields={}):
            self.assertIsNone(query.filter)

    def test_random_queries_are_distinct_within_a_run(self):
        ids = {query.query_id for query in self.random_queries(count=200)}
        self.assertGreater(len(ids), 190)

    def test_mutation_under_random_phase_stays_random_and_records_the_parent(self):
        parent = self.random_queries(seed=3, count=1)[0]
        generator = self.random_generator(seed=3)
        child = generator.mutate(parent, Phase.RANDOM)
        self.assertEqual(child.parent_id, parent.query_id)
        self.assertEqual(child.phase, parent.phase)
        self.assertNotEqual(child.to_dict(), parent.to_dict())


class _RecordingAxes:
    """A stand-in QueryAxes that records every sample, so a test can prove one happened.

    ``sample`` returns a minimal content dict rather than raising: the point is to observe the
    call, and an exception would abort the generator before the assertion runs.
    """

    def __init__(self):
        self.calls: list[tuple] = []

    def names(self) -> list[str]:
        return ["limit", "vector", "filter"]

    def mutable_names(self) -> list[str]:
        return ["limit", "vector", "filter"]

    def by_name(self, name: str):
        raise AssertionError(f"sample should be the only entry point, but {name!r} was looked up")

    def sample(self, rng, state, phase, context):
        self.calls.append((state, phase, context))
        vector_field, dimension = next(iter(state.vector_fields.items()))
        return {
            "kind": context.kind,
            "vector_field": vector_field,
            "vector": [0.0] * dimension,
            "limit": 1,
            "filter": None,
            "text": None,
        }


class TextPredicateTests(unittest.TestCase):
    def state(self) -> StateProfile:
        return make_state(
            text_fields=("text",),
            match_fields=("text",),
            text_profiles={
                "text": TextProfile(
                    field="text",
                    sparse_field="text_sparse",
                    documents=2,
                    token_ids={"wireless": frozenset({1, 2})},
                    id_tokens={1: ("wireless",), 2: ("wireless", "camera")},
                )
            },
        )

    def test_text_match_rate_attaches_a_predicate_on_a_search(self):
        generator = QueryGenerator(
            self.state(),
            2026,
            text_match_rate=1.0,
            scalar_query_rate=0.0,
            group_rate=0.0,
            hybrid_rate=0.0,
            search_agg_rate=0.0,
            fts_rate=0.0,
            analyzer_rate=0.0,
        )
        query = next(generator.generate(1, Phase.RANDOM))
        self.assertIsNotNone(query.text_predicate)
        self.assertEqual(query.text_predicate.field, "text")
        self.assertEqual(query.kind, QueryKind.FILTERED_VECTOR)

    def test_zero_rate_keeps_the_query_unchanged(self):
        generator = QueryGenerator(self.state(), 2026, text_match_rate=0.0)
        query = next(generator.generate(1, Phase.RANDOM))
        self.assertIsNone(query.text_predicate)


class KnownLimitTests(unittest.TestCase):
    """Documents current behaviour that a later step is expected to change."""

    def test_filters_ignore_field_cardinality(self):
        # Filter values come from a fixed pool {0,1,10,100} / {"a","book",""} rather than
        # from the data distribution the preparation step actually inserts.
        values = {query.filter.value for query in generate(count=200, phase=Phase.BOUNDARY)}
        self.assertTrue(values <= {0, 1, 10, 100, "a", "book", "", True, False}, values)

    def test_limit_domain_is_only_four_points(self):
        limits = {query.limit for query in generate(count=200, phase=Phase.VALID)}
        self.assertEqual(limits, {1, 5, 10, 20})


class RequestAxisTests(unittest.TestCase):
    """Offset, batch vectors and scheduler weights in the random phase."""

    def random_generator(self, seed: int = 7, row_count: int | None = None, weights: dict | None = None, **kwargs) -> QueryGenerator:
        overrides = {} if row_count is None else {"row_count": row_count}
        kwargs.setdefault("vocabulary", MILVUS_VOCABULARY)
        generator = QueryGenerator(make_state(**overrides), seed, **kwargs)
        if weights:
            generator.weights.update(weights)
        generator.supported_kinds = (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR)
        return generator

    def queries(self, count: int = 300, seed: int = 7, **kwargs) -> list[QuerySpec]:
        return list(self.random_generator(seed, **kwargs).generate(count, Phase.RANDOM))

    def test_offset_stays_inside_the_backends_combined_bound(self):
        # Milvus rejects offset < 1 and offset + limit > 16384 (verified); the draw is constrained
        # so a pagination query is never rejected instead of searched.
        offsets = [query for query in self.queries() if query.offset is not None]
        self.assertTrue(offsets, "no offset was ever drawn")
        for query in offsets:
            with self.subTest(query=query.query_id):
                self.assertGreaterEqual(query.offset, 1)
                self.assertLessEqual(query.offset + query.limit, 16384)

    def test_batch_vectors_only_appear_when_the_adapter_supports_them(self):
        self.assertFalse([query for query in self.queries(supports_batch=False) if query.extra_vectors])
        batched = [query for query in self.queries(supports_batch=True) if query.extra_vectors]
        self.assertTrue(batched, "no batch request was ever drawn")
        for query in batched:
            with self.subTest(query=query.query_id):
                self.assertGreaterEqual(query.nq(), 2)
                self.assertLessEqual(query.nq(), 5)
                for vector in query.vectors():
                    self.assertEqual(len(vector), DEFAULT_DIMENSION)

    def test_a_decayed_dimension_disappears_from_the_draw(self):
        # Weight 0 is how the scheduler stops funding an axis that produced nothing new.
        queries = self.queries(
            count=200,
            weights={"offset": 0.0, "nq": 0.0, "limit_ceiling": 0.0},
            supports_batch=True,
        )
        self.assertFalse([query for query in queries if query.offset is not None])
        self.assertFalse([query for query in queries if query.extra_vectors])
        self.assertLess(max(query.limit for query in queries), 16375)

    def test_limit_is_drawn_around_the_collection_size(self):
        # row_count is the boundary that means something for the data: a full page, and one more
        # than the collection holds.
        limits = {query.limit for query in self.queries(count=400, row_count=50)}
        self.assertTrue({50, 51} & limits, limits)

    def test_an_unknown_collection_size_still_yields_accepted_limits(self):
        for query in self.queries(count=200):
            self.assertGreaterEqual(query.limit, 0 if query.kind is QueryKind.QUERY else 1)
            self.assertLessEqual(query.limit, 16384)


class ScalarQueryFamilyTests(unittest.TestCase):
    """The random phase draws scalar-only queries at a configurable rate."""

    def queries(
        self, count: int = 400, seed: int = 7, state_overrides: dict | None = None, **kwargs
    ) -> list[QuerySpec]:
        kwargs.setdefault("vocabulary", MILVUS_VOCABULARY)
        generator = QueryGenerator(make_state(**(state_overrides or {})), seed, **kwargs)
        generator.supported_kinds = tuple(
            kind for kind in MILVUS_VOCABULARY.supported_kinds if kind is not QueryKind.HYBRID
        )
        return list(generator.generate(count, Phase.RANDOM))

    def test_the_rate_is_configurable_and_turns_the_family_off_at_zero(self):
        self.assertFalse(
            [query for query in self.queries(scalar_query_rate=0.0) if query.kind is QueryKind.QUERY]
        )
        forced = self.queries(scalar_query_rate=1.0)
        self.assertTrue(all(query.kind is QueryKind.QUERY for query in forced), "rate 1.0 must be all queries")

    def test_a_scalar_query_always_carries_a_predicate(self):
        for query in self.queries(scalar_query_rate=1.0):
            with self.subTest(query=query.query_id):
                self.assertIsNotNone(query.filter)

    def test_a_scalar_query_carries_no_search_parameters_and_no_batch(self):
        for query in self.queries(scalar_query_rate=1.0):
            with self.subTest(query=query.query_id):
                self.assertEqual(query.search_params, {})
                self.assertEqual(query.extra_vectors, ())
                self.assertEqual(query.nq(), 1)

    def test_the_scalar_limit_family_can_draw_zero_meaning_every_row(self):
        limits = [query.limit for query in self.queries(count=600, scalar_query_rate=1.0)]
        self.assertIn(0, limits)
        self.assertTrue(all(0 <= limit <= 16384 for limit in limits), limits)

    def test_offset_respects_the_query_window(self):
        offsets = [
            query
            for query in self.queries(count=400, scalar_query_rate=1.0)
            if query.offset is not None
        ]
        self.assertTrue(offsets)
        for query in offsets:
            with self.subTest(query=query.query_id):
                self.assertLessEqual(query.offset + query.limit, 16384)

    def test_a_schema_without_scalars_never_yields_a_scalar_query(self):
        queries = self.queries(
            count=200, seed=3, scalar_query_rate=1.0, state_overrides={"scalar_fields": {}}
        )
        self.assertFalse([query for query in queries if query.kind is QueryKind.QUERY])

    def test_the_deterministic_phases_never_draw_the_family(self):
        # The axis-based phases have no value domain for a scalar query; it is the random phase's.
        generator = QueryGenerator(make_state(), 5, vocabulary=MILVUS_VOCABULARY)
        for phase in (Phase.VALID, Phase.BOUNDARY, Phase.INVALID):
            with self.subTest(phase=phase.value):
                kinds = {query.kind for query in generator.generate(60, phase)}
                self.assertNotIn(QueryKind.QUERY, kinds)

class ScalarQuerySchemaTests(unittest.TestCase):
    """The schema and vocabulary gate the family, not the rate alone."""

    def generator(self, **state_overrides) -> QueryGenerator:
        generator = QueryGenerator(make_state(**state_overrides), 7, vocabulary=MILVUS_VOCABULARY, scalar_query_rate=1.0)
        generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
        return generator

    def test_no_scalar_fields_means_no_family(self):
        queries = list(self.generator(scalar_fields={}).generate(50, Phase.RANDOM))
        self.assertFalse([query for query in queries if query.kind is QueryKind.QUERY])

    def test_dropping_the_kind_disables_the_family_even_at_rate_one(self):
        generator = self.generator()
        generator.supported_kinds = (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR)
        queries = list(generator.generate(80, Phase.RANDOM))
        self.assertFalse([query for query in queries if query.kind is QueryKind.QUERY])

class GroupingHybridFamilyTests(unittest.TestCase):
    """The random phase's grouping and hybrid families: domains, gating and stream isolation."""

    def multi_state(self) -> StateProfile:
        return StateProfile(
            collection="demo",
            vector_fields={"text_dense": 8, "image_dense": 4},
            metric="COSINE",
            vector_metrics={"text_dense": "IP", "image_dense": "COSINE"},
            text_vector_fields=frozenset({"text_sparse"}),
            scalar_fields={"doc_id": "int", "price": "int", "category": "string"},
            output_fields=("doc_id", "price"),
            row_count=120,
        )

    def generator(self, **kwargs) -> QueryGenerator:
        kwargs.setdefault("vocabulary", MILVUS_VOCABULARY)
        generator = QueryGenerator(self.multi_state(), 7, **kwargs)
        generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
        return generator

    def test_grouped_queries_carry_vocabulary_bounded_axes(self):
        queries = list(self.generator(group_rate=1.0, scalar_query_rate=0.0).generate(60, Phase.RANDOM))
        grouped = [query for query in queries if query.group_by is not None]
        self.assertTrue(grouped, "rate 1.0 must group every search query")
        for query in grouped:
            with self.subTest(query=query.query_id):
                self.assertIn(query.group_by, self.multi_state().scalar_fields)
                self.assertGreaterEqual(query.group_size, 1)
                self.assertLessEqual(query.group_size, 10)
                self.assertGreaterEqual(query.limit, 1)
                if query.offset is not None:
                    self.assertLessEqual(query.offset + query.limit, 16384)

    def test_hybrid_queries_carry_valid_subs_and_reranker(self):
        queries = list(self.generator(hybrid_rate=1.0, scalar_query_rate=0.0).generate(80, Phase.RANDOM))
        hybrid = [query for query in queries if query.kind is QueryKind.HYBRID]
        self.assertTrue(hybrid, "rate 1.0 must make every search query hybrid")
        sources = set(self.multi_state().vector_fields) | set(self.multi_state().text_vector_fields)
        for query in hybrid:
            with self.subTest(query=query.query_id):
                self.assertGreaterEqual(len(query.sub_requests), 2)
                self.assertLessEqual(len(query.sub_requests), 3)
                for sub_request in query.sub_requests:
                    self.assertIn(sub_request.anns_field, sources)
                    self.assertGreaterEqual(sub_request.limit, 1)
                    if "ef" in sub_request.search_params:
                        self.assertGreaterEqual(sub_request.search_params["ef"], sub_request.limit)
                    if "refine_k" in sub_request.search_params:
                        self.assertGreaterEqual(sub_request.search_params["refine_k"], 1)
                self.assertIsNotNone(query.rerank)
                self.assertIn(query.rerank.strategy, {"rrf", "weighted"})
                if query.rerank.strategy == "rrf":
                    self.assertGreaterEqual(query.rerank.params["k"], 1)
                    self.assertLessEqual(query.rerank.params["k"], 16383)
                else:
                    weights = query.rerank.params["weights"]
                    self.assertEqual(len(weights), len(query.sub_requests))
                    self.assertTrue(all(0 <= weight <= 1 for weight in weights))
                union = sum(sub.limit for sub in query.sub_requests)
                self.assertTrue(query.limit == 0 or 1 <= query.limit <= union)

    def test_the_families_stay_off_at_rate_zero(self):
        queries = list(self.generator().generate(120, Phase.RANDOM))
        self.assertFalse([query for query in queries if query.group_by is not None])
        self.assertFalse([query for query in queries if query.kind is QueryKind.HYBRID])

    def test_the_family_draws_cannot_shift_the_legacy_stream(self):
        # The family decisions and their value draws use a separate stream, so the legacy draws
        # (vector, filter, params, extra vectors) must come out identical whether or not the
        # families are enabled.
        plain = list(self.generator().generate(120, Phase.RANDOM))
        mixed = list(self.generator(group_rate=0.5, hybrid_rate=0.5).generate(120, Phase.RANDOM))
        compared = 0
        for left, right in zip(plain, mixed):
            if right.kind is QueryKind.HYBRID:
                continue
            compared += 1
            self.assertEqual(left.vector, right.vector, "vector stream drifted")
            self.assertEqual(left.filter, right.filter, "filter stream drifted")
            # A grouped query deliberately drops a drawn range pair (the backend rejects the
            # combination), so the comparison strips the same keys before checking the stream.
            params = dict(left.search_params)
            right_params = dict(right.search_params)
            if right.group_by is not None:
                range_spec = MILVUS_VOCABULARY.range_search
                params.pop(range_spec.lower, None)
                params.pop(range_spec.upper, None)
            if left.limit != right.limit:
                # ``ef`` is raised to cover the page (limit + offset), and grouping changes the
                # limit a grouped query asks for, so the raised value is page-dependent rather
                # than a pure legacy draw. The draw itself is still covered when the limits match.
                params.pop("ef", None)
                right_params.pop("ef", None)
            self.assertEqual(params, right_params, "params stream drifted")
            self.assertEqual(left.extra_vectors, right.extra_vectors, "nq stream drifted")
            self.assertEqual(left.kind, right.kind, "kind stream drifted")
        self.assertGreater(compared, 20)

    def test_hybrid_never_drawn_with_fewer_than_two_sources(self):
        generator = QueryGenerator(make_state(), 7, vocabulary=MILVUS_VOCABULARY, hybrid_rate=1.0, scalar_query_rate=0.0)
        queries = list(generator.generate(80, Phase.RANDOM))
        self.assertFalse([query for query in queries if query.kind is QueryKind.HYBRID])

    def test_grouping_never_converts_a_scalar_query(self):
        queries = list(
            self.generator(group_rate=1.0, hybrid_rate=1.0, scalar_query_rate=1.0).generate(80, Phase.RANDOM)
        )
        self.assertTrue(all(query.kind is QueryKind.QUERY for query in queries))
        self.assertFalse([query for query in queries if query.group_by is not None])

    def test_the_deterministic_phases_never_draw_hybrid(self):
        generator = self.generator(hybrid_rate=1.0)
        for phase in (Phase.VALID, Phase.BOUNDARY, Phase.INVALID):
            with self.subTest(phase=phase.value):
                kinds = {query.kind for query in generator.generate(60, phase)}
                self.assertNotIn(QueryKind.HYBRID, kinds)

    def test_a_plain_search_carries_its_own_fields_metric(self):
        queries = list(self.generator().generate(200, Phase.RANDOM))
        for query in queries:
            if query.kind in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR):
                with self.subTest(query=query.query_id):
                    expected = self.multi_state().vector_metrics.get(query.vector_field, "COSINE")
                    self.assertEqual(query.metric, expected)

    def test_grouped_queries_never_carry_a_range_pair(self):
        # Measured: range search and grouping cannot combine (1100), so a drawn pair is dropped
        # rather than turning the grouped query into a rejection.
        state = self.multi_state()
        state = replace(state, search_params={"radius": 0.9, "range_filter": 1.0})
        generator = QueryGenerator(state, 7, vocabulary=MILVUS_VOCABULARY, group_rate=1.0, scalar_query_rate=0.0)
        generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
        for query in generator.generate(60, Phase.RANDOM):
            with self.subTest(query=query.query_id):
                self.assertNotIn("radius", query.search_params)
                self.assertNotIn("range_filter", query.search_params)


class QueryAggregationFamilyTests(unittest.TestCase):
    """The random phase's query-side grouping/aggregation family: shapes, gating, stream isolation."""

    def generator(self, **kwargs) -> QueryGenerator:
        kwargs.setdefault("vocabulary", MILVUS_VOCABULARY)
        generator = QueryGenerator(make_state(), 7, **kwargs)
        generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
        return generator

    def queries(self, count: int = 200, **kwargs) -> list[QuerySpec]:
        kwargs.setdefault("scalar_query_rate", 1.0)
        kwargs.setdefault("query_agg_rate", 1.0)
        return list(self.generator(**kwargs).generate(count, Phase.RANDOM))

    def test_the_family_is_off_at_rate_zero(self):
        queries = list(self.generator(scalar_query_rate=1.0).generate(80, Phase.RANDOM))
        self.assertFalse(
            [query for query in queries if query.aggregations or query.group_by_fields or query.order_by]
        )

    def test_rate_one_gives_every_scalar_query_a_query_axis(self):
        for query in self.queries():
            with self.subTest(query=query.query_id):
                self.assertIs(query.kind, QueryKind.QUERY)
                self.assertTrue(query.aggregations or query.group_by_fields or query.order_by)

    def test_every_drawn_shape_obeys_the_measured_rules(self):
        scalar_fields = make_state().scalar_fields
        grouped = aggregated = ordered = 0
        for query in self.queries(count=240):
            with self.subTest(query=query.query_id):
                if query.group_by_fields:
                    grouped += 1
                    self.assertEqual(len(query.group_by_fields), 1)
                    self.assertIn(query.group_by_fields[0], scalar_fields)
                    self.assertIn("count(*)", query.aggregations)
                    self.assertGreaterEqual(query.limit, 0)
                    if query.offset is not None:
                        self.assertLessEqual(query.offset + query.limit, 16384)
                elif query.aggregations:
                    aggregated += 1
                    # An aggregate-only result is one row; nothing to page.
                    self.assertIsNone(query.offset)
                    if "count(*)" in query.aggregations and len(query.aggregations) > 1:
                        # Measured: this shape cannot be paginated.
                        self.assertEqual(query.limit, 0)
                if query.order_by:
                    ordered += 1
                    # Measured: ORDER BY requires an explicit positive limit.
                    self.assertGreater(query.limit, 0)
        self.assertTrue(grouped, "no grouped aggregation was drawn")
        self.assertTrue(aggregated, "no aggregate-only query was drawn")
        self.assertTrue(ordered, "no ordered query was drawn")

    def test_the_aggregation_draws_cannot_shift_the_legacy_stream(self):
        # The aggregation family draws from its own stream, so the legacy draws of the same seed
        # must be identical whether or not it is enabled.
        plain = list(self.generator(scalar_query_rate=1.0).generate(120, Phase.RANDOM))
        aggregated = list(
            self.generator(scalar_query_rate=1.0, query_agg_rate=1.0).generate(120, Phase.RANDOM)
        )
        for left, right in zip(plain, aggregated):
            self.assertEqual(left.vector, right.vector, "vector stream drifted")
            self.assertEqual(left.filter, right.filter, "filter stream drifted")
            self.assertEqual(left.metric, right.metric, "metric stream drifted")
        # And a search-only workload is untouched by the family, because no scalar query is drawn.
        search_only = list(
            self.generator(scalar_query_rate=0.0, group_rate=1.0).generate(80, Phase.RANDOM)
        )
        with_agg = list(
            self.generator(scalar_query_rate=0.0, group_rate=1.0, query_agg_rate=1.0).generate(
                80, Phase.RANDOM
            )
        )
        self.assertEqual([query.query_id for query in search_only], [query.query_id for query in with_agg])

    def test_the_deterministic_phases_never_draw_aggregation(self):
        generator = self.generator(query_agg_rate=1.0)
        for phase in (Phase.VALID, Phase.BOUNDARY, Phase.INVALID):
            with self.subTest(phase=phase.value):
                for query in generator.generate(40, phase):
                    self.assertFalse(query.aggregations)
                    self.assertFalse(query.group_by_fields)


class FilterTemplateFamilyTests(unittest.TestCase):
    """The random phase's exprParams family: slot validity, gating and stream isolation."""

    def generator(self, **kwargs) -> QueryGenerator:
        kwargs.setdefault("vocabulary", MILVUS_VOCABULARY)
        generator = QueryGenerator(make_state(), 7, **kwargs)
        generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
        return generator

    def test_the_family_is_off_at_rate_zero(self):
        queries = list(self.generator().generate(120, Phase.RANDOM))
        self.assertFalse([query for query in queries if query.filter_template is not None])

    def test_rate_one_templates_every_filter_that_has_a_bindable_leaf(self):
        spec = MILVUS_VOCABULARY.filter_template
        for query in self.generator(expr_param_rate=1.0).generate(200, Phase.RANDOM):
            if query.filter is None:
                continue
            leaves = iter_leaves(query.filter)
            bindable = [leaf for leaf in leaves if leaf_capability(leaf) in spec.templatable]
            with self.subTest(query=query.query_id):
                if bindable:
                    self.assertIsNotNone(query.filter_template)
                else:
                    # A tree made only of `is null` leaves has nothing to bind; silence is correct.
                    self.assertTrue(all(isinstance(leaf, IsNull) for leaf in leaves))

    def test_slots_point_into_the_tree_and_are_well_formed(self):
        spec = MILVUS_VOCABULARY.filter_template
        templated = [
            query
            for query in self.generator(expr_param_rate=1.0).generate(200, Phase.RANDOM)
            if query.filter_template is not None
        ]
        self.assertTrue(templated, "rate 1.0 drew no template")
        for query in templated:
            with self.subTest(query=query.query_id):
                leaves = iter_leaves(query.filter)
                slots = query.filter_template.slots
                self.assertTrue(1 <= len(slots) <= 2)
                self.assertEqual(len({slot.leaf_index for slot in slots}), len(slots))
                self.assertEqual(len({slot.name for slot in slots}), len(slots))
                for slot in slots:
                    self.assertLess(slot.leaf_index, len(leaves))
                    self.assertIn(leaf_capability(leaves[slot.leaf_index]), spec.templatable)

    def test_enabling_the_family_cannot_shift_the_legacy_stream(self):
        plain = list(self.generator().generate(160, Phase.RANDOM))
        templated = list(self.generator(expr_param_rate=1.0).generate(160, Phase.RANDOM))
        for left, right in zip(plain, templated):
            self.assertEqual(left.vector, right.vector, "vector stream drifted")
            self.assertEqual(left.filter, right.filter, "filter stream drifted")
            self.assertEqual(left.kind, right.kind, "kind stream drifted")
            self.assertEqual(left.limit, right.limit, "limit stream drifted")
            self.assertEqual(left.offset, right.offset, "offset stream drifted")

    def test_mutating_the_filter_drops_a_template_drawn_for_the_old_tree(self):
        parent = next(
            query
            for query in self.generator(expr_param_rate=1.0).generate(120, Phase.RANDOM)
            if query.filter_template is not None
        )
        for _ in range(40):
            child = self.generator(expr_param_rate=1.0).mutate(parent, Phase.VALID)
            if child.filter != parent.filter:
                self.assertIsNone(child.filter_template)
                return
        self.fail("no filter mutation was drawn")

    def test_the_deterministic_phases_never_draw_templates(self):
        generator = self.generator(expr_param_rate=1.0)
        for phase in (Phase.VALID, Phase.BOUNDARY, Phase.INVALID):
            with self.subTest(phase=phase.value):
                self.assertFalse(
                    [query for query in generator.generate(40, phase) if query.filter_template is not None]
                )


class SearchAggregationFamilyTests(unittest.TestCase):
    """The random phase's faceted-search family: gating, bounds and stream isolation."""

    def generator(self, **kwargs) -> QueryGenerator:
        kwargs.setdefault("vocabulary", MILVUS_VOCABULARY)
        state = kwargs.pop("state", None) or make_state()
        generator = QueryGenerator(state, 7, **kwargs)
        generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
        return generator

    def test_the_family_is_off_at_rate_zero(self):
        queries = list(self.generator().generate(200, Phase.RANDOM))
        self.assertEqual(self.generator().search_agg_rate, 0.0)
        self.assertFalse([query for query in queries if query.kind is QueryKind.SEARCH_AGG])

    def test_an_out_of_range_rate_is_refused(self):
        with self.assertRaisesRegex(ValueError, "search_agg_rate"):
            QueryGenerator(make_state(), 0, vocabulary=MILVUS_VOCABULARY, search_agg_rate=1.5)

    def test_rate_zero_reproduces_the_legacy_stream(self):
        # The family's draw lives on its own stream, so a run that does not ask for it must
        # generate exactly what it generated before the family existed.
        first = [query.to_dict() for query in self.generator().generate(80, Phase.RANDOM)]
        second = [query.to_dict() for query in self.generator(search_agg_rate=0.0).generate(80, Phase.RANDOM)]
        self.assertEqual(first, second)

    def test_turning_it_on_turns_search_queries_into_bucketed_ones(self):
        queries = list(self.generator(search_agg_rate=1.0).generate(200, Phase.RANDOM))
        bucketed = [query for query in queries if query.kind is QueryKind.SEARCH_AGG]
        self.assertTrue(bucketed)
        for query in bucketed:
            self.assertIsNotNone(query.search_aggregation)
            # Measured: offset is refused alongside an aggregation.
            self.assertIsNone(query.offset)
        for query in queries:
            if query.kind is QueryKind.QUERY:
                # The scalar-query family is drawn before the conversion and is never bucketed.
                self.assertIsNone(query.search_aggregation)

    def test_every_drawn_plan_stays_inside_the_measured_bounds(self):
        spec = MILVUS_VOCABULARY.search_aggregation
        types = make_state().scalar_fields
        for query in self.generator(search_agg_rate=1.0).generate(300, Phase.RANDOM):
            plan = query.search_aggregation
            if plan is None:
                continue
            with self.subTest(query=query.query_id):
                self.assertGreaterEqual(plan.size, 1)
                self.assertTrue(plan.fields)
                self.assertLessEqual(plan.entries(query.nq()), spec.entry_budget)
                aliases = {metric.alias for metric in plan.metrics}
                self.assertEqual(len(aliases), len(plan.metrics))
                for metric in plan.metrics:
                    self.assertIn(metric.op, spec.operators)
                    self.assertIn(metric.field, types)
                    if metric.op in spec.numeric_operators:
                        self.assertIn(types[metric.field], ("int", "float"))
                for order in plan.order:
                    self.assertTrue(order.key == spec.key_alias or order.key in aliases)
                    self.assertIn(order.direction, ("asc", "desc"))
                if plan.top_hits is not None:
                    self.assertGreaterEqual(plan.top_hits.size, 1)
                    for sort in plan.top_hits.sort:
                        self.assertIn(sort.field, types)
                if plan.sub is not None:
                    self.assertTrue(set(plan.sub.fields).isdisjoint(plan.fields))

    def test_the_window_follows_the_profiled_group_sizes(self):
        # With a complete profile some draws saturate the biggest group, which is the regime the
        # cross-endpoint recomputation needs; without one the window stays small.
        columns = {
            "category": ColumnProfile(
                field="category", values=("a", "b"), distinct=2, sampled=50, counts={"a": 40, "b": 10}
            )
        }
        windows = [
            query.search_aggregation.hit_limit()
            for query in self.generator(state=make_state(columns=columns), search_agg_rate=1.0).generate(
                200, Phase.RANDOM
            )
            if query.search_aggregation is not None
        ]
        self.assertTrue(windows)
        self.assertTrue(any(window >= 40 for window in windows), windows[:10])

    def test_the_deterministic_phases_never_draw_the_family(self):
        generator = self.generator(search_agg_rate=1.0)
        for phase in (Phase.VALID, Phase.BOUNDARY, Phase.INVALID):
            with self.subTest(phase=phase.value):
                self.assertFalse(
                    [query for query in generator.generate(60, phase) if query.kind is QueryKind.SEARCH_AGG]
                )

    def test_a_bucketed_parent_is_not_mutated_along_a_single_axis(self):
        # The plan owns bounds a one-axis mutation cannot preserve, so the child is a fresh random
        # query that still records its parent (the same rule as the hybrid family).
        parent = next(
            query
            for query in self.generator(search_agg_rate=1.0).generate(120, Phase.RANDOM)
            if query.kind is QueryKind.SEARCH_AGG
        )
        child = self.generator(search_agg_rate=1.0).mutate(parent, Phase.VALID)
        self.assertEqual(child.parent_id, parent.query_id)


class AnalyzerFamilyTests(unittest.TestCase):
    """The analyzer family is opt-in, isolated, and only drawn when the vocabulary offers it."""

    def generator(self, **overrides):
        values = {
            "vocabulary": MILVUS_VOCABULARY,
            "scalar_query_rate": 0.0,
            "group_rate": 0.0,
            "hybrid_rate": 0.0,
            "query_agg_rate": 0.0,
            "expr_param_rate": 0.0,
            "search_agg_rate": 0.0,
        }
        values.update(overrides)
        return QueryGenerator(make_state(text_fields=("text", "text_en")), 4, **values)

    def test_rate_one_produces_only_analyzer_queries(self):
        queries = list(self.generator(analyzer_rate=1.0).generate(30, Phase.RANDOM))
        self.assertEqual({query.kind for query in queries}, {QueryKind.ANALYZER})
        self.assertTrue(all(query.analyzer_texts for query in queries))
        self.assertTrue(any(query.analyzer_field is not None for query in queries))
        self.assertTrue(any(query.analyzer_params is not None for query in queries))

    def test_rate_zero_changes_nothing(self):
        without = [query.to_dict() for query in self.generator().generate(20, Phase.RANDOM)]
        zero = [
            query.to_dict()
            for query in self.generator(analyzer_rate=0.0).generate(20, Phase.RANDOM)
        ]
        self.assertEqual(without, zero)

    def test_a_backend_without_an_analyzer_spec_never_draws_one(self):
        vocabulary = replace(MILVUS_VOCABULARY, analyzer=None)
        queries = list(
            self.generator(vocabulary=vocabulary, analyzer_rate=1.0).generate(20, Phase.RANDOM)
        )
        self.assertFalse(any(query.kind is QueryKind.ANALYZER for query in queries))


class FtsFamilyTests(unittest.TestCase):
    """The BM25 family draws real tokens and a df-shaped limit, and is off at rate 0."""

    def state(self):
        profile = TextProfile(
            field="text",
            sparse_field="text_sparse",
            documents=2,
            token_ids={"wireless": frozenset({1, 2}), "camera": frozenset({2})},
            id_tokens={1: ("wireless",), 2: ("wireless", "camera")},
        )
        return make_state(
            text_fields=("text",),
            text_vector_fields=frozenset({"text_sparse"}),
            text_sources={"text": "text_sparse"},
            text_profiles={"text": profile},
        )

    def generator(self, **overrides):
        values = {
            "vocabulary": MILVUS_VOCABULARY,
            "scalar_query_rate": 0.0,
            "group_rate": 0.0,
            "hybrid_rate": 0.0,
            "query_agg_rate": 0.0,
            "expr_param_rate": 0.0,
            "search_agg_rate": 0.0,
            "analyzer_rate": 0.0,
        }
        values.update(overrides)
        return QueryGenerator(self.state(), 4, **values)

    def test_rate_one_produces_only_fts_queries(self):
        queries = list(self.generator(fts_rate=1.0).generate(20, Phase.RANDOM))
        self.assertEqual({query.kind for query in queries}, {QueryKind.FTS})
        for query in queries:
            self.assertTrue(query.text)
            self.assertEqual(query.vector_field, "text_sparse")
            self.assertEqual(query.text_field, "text")
            self.assertEqual(query.metric, "BM25")
            self.assertGreaterEqual(query.limit, 1)
            self.assertLessEqual(query.limit, 16384)

    def test_rate_zero_changes_nothing(self):
        without = [query.to_dict() for query in self.generator().generate(20, Phase.RANDOM)]
        zero = [query.to_dict() for query in self.generator(fts_rate=0.0).generate(20, Phase.RANDOM)]
        self.assertEqual(without, zero)

    def test_a_backend_without_a_full_text_spec_never_draws_one(self):
        vocabulary = replace(MILVUS_VOCABULARY, full_text_search=None)
        queries = list(self.generator(vocabulary=vocabulary, fts_rate=1.0).generate(10, Phase.RANDOM))
        self.assertFalse(any(query.kind is QueryKind.FTS for query in queries))


if __name__ == "__main__":
    unittest.main()
