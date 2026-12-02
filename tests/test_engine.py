"""Baseline invariants for the generation/execution loop."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace

from support import StubExecutor, make_state

from vdbsmith.adapters import ADAPTERS
from vdbsmith.adapters.base import Adapter, AdapterError, Vocabulary
from vdbsmith.adapters.milvus import MILVUS_VOCABULARY
from vdbsmith.engine import (
    KNOWN_ISSUE_HYBRID_EMPTY_1805,
    KNOWN_ISSUE_QUERY_NEGATIVE_LIMIT,
    FuzzEngine,
    classify_bug,
    expected_rejection,
    known_issue,
)
from vdbsmith.executor import ExecutionResult
from vdbsmith.feedback import CoverageSignal
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import And, Filter, Not, Phase, QueryKind, QuerySpec, Request
from vdbsmith.randomgen import DIMENSION_PARAMS
from vdbsmith.runlog import is_failure
from vdbsmith.state import TextProfile


class VectorOnlyAdapter(Adapter):
    """A backend that declares vector-only support through its vocabulary."""

    vocabulary = Vocabulary(
        name="vector-only",
        supported_kinds=(QueryKind.VECTOR,),
        supports_filter=False,
        filter_features=frozenset(),
        topk_max=100,
    )

    def serialize(self, query: QuerySpec):
        raise AssertionError("VectorOnlyAdapter.serialize should not be called in these tests")


class NarrowBackend(Adapter):
    """A small out-of-tree backend: vector-only, no filters, no batch requests.

    This is the shape a backend outside this package has, so the invariants that used to be
    exercised through the removed Weaviate adapter now exercise the extension point instead.
    """

    vocabulary = Vocabulary(
        name="narrow",
        supported_kinds=(QueryKind.VECTOR,),
        supports_filter=False,
        supports_batch=False,
        filter_features=frozenset(),
        topk_max=64,
    )

    def serialize(self, query: QuerySpec) -> Request:
        if query.filter is not None:
            # A backend refuses what it cannot express instead of dropping the predicate.
            raise AdapterError("narrow backend has no filter support")
        return Request("POST", "/narrow", {"Content-Type": "application/json"}, {"limit": query.limit})


class PrefixStableMilvus(ADAPTERS["milvus"]):
    """Milvus with an exact top-k contract, so the prefix check can be exercised.

    The shipped vocabulary declares the prefix relation unstable because AUTOINDEX is
    approximate; this subclass isolates the checker from that backend fact.
    """

    vocabulary = replace(MILVUS_VOCABULARY, topk_prefix_stable=True)


class EngineWiringTests(unittest.TestCase):
    def test_generator_kinds_are_narrowed_to_adapter_capabilities(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 0), NarrowBackend())
        self.assertEqual(engine.generator.supported_kinds, (QueryKind.VECTOR,))

    def test_filtered_vector_is_dropped_when_state_has_no_scalar_fields(self):
        engine = FuzzEngine(QueryGenerator(make_state(scalar_fields={}), 0), ADAPTERS["milvus"]())
        self.assertEqual(
            engine.generator.supported_kinds,
            (QueryKind.VECTOR, QueryKind.ANALYZER),
        )

    def test_filter_support_follows_the_adapter(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 0), VectorOnlyAdapter())
        self.assertFalse(engine.generator.supports_filter)

    def test_adapter_capability_mutation_is_visible_on_the_generator(self):
        # Documents the current ownership model: the engine rewrites public generator
        # attributes. A later step is expected to inject capabilities at construction.
        generator = QueryGenerator(make_state(), 0)
        FuzzEngine(generator, VectorOnlyAdapter())
        self.assertEqual(generator.supported_kinds, (QueryKind.VECTOR,))
        self.assertFalse(generator.supports_filter)


class RunTests(unittest.TestCase):
    def test_run_returns_one_outcome_per_requested_query(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 1), ADAPTERS["milvus"]())
        outcomes = engine.run(7, Phase.VALID)
        self.assertEqual(len(outcomes), 7)

    def test_outcome_record_shape(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 1), ADAPTERS["milvus"]())
        outcome = engine.run(1, Phase.VALID)[0]
        self.assertEqual(set(outcome), {"query", "request", "result", "adapter_error", "new_coverage_or_feature"})
        self.assertIsNone(outcome["result"])
        self.assertIsNone(outcome["adapter_error"])
        self.assertIsInstance(outcome["new_coverage_or_feature"], bool)

    def test_run_is_reproducible(self):
        first = FuzzEngine(QueryGenerator(make_state(), 4), ADAPTERS["milvus"]()).run(20, Phase.BOUNDARY)
        second = FuzzEngine(QueryGenerator(make_state(), 4), ADAPTERS["milvus"]()).run(20, Phase.BOUNDARY)
        self.assertEqual([item["query"]["query_id"] for item in first], [item["query"]["query_id"] for item in second])
        self.assertEqual([item["request"]["body"] for item in first], [item["request"]["body"] for item in second])

    def test_run_without_executor_produces_no_results_but_serializes_requests(self):
        outcomes = FuzzEngine(QueryGenerator(make_state(), 2), ADAPTERS["milvus"]()).run(3, Phase.VALID)
        self.assertTrue(all(item["result"] is None for item in outcomes))
        self.assertTrue(all(item["request"]["method"] == "POST" for item in outcomes))

    def test_executor_receives_every_serialized_request(self):
        executor = StubExecutor()
        engine = FuzzEngine(QueryGenerator(make_state(), 5), ADAPTERS["milvus"](), executor)
        outcomes = engine.run(6, Phase.VALID)
        self.assertEqual(len(executor.requests), 6)
        self.assertEqual(executor.requests[0].path, outcomes[0]["request"]["path"])

    def test_result_is_attached_and_a_transport_failure_is_not_retained(self):
        executor = StubExecutor(status=503)
        engine = FuzzEngine(QueryGenerator(make_state(), 5), ADAPTERS["milvus"](), executor)
        outcomes = engine.run(4, Phase.VALID)
        self.assertEqual(outcomes[0]["result"]["status"], 503)
        self.assertEqual(outcomes[0]["result"]["elapsed_ms"], 1.5)
        self.assertEqual(outcomes[0]["result"]["response_bytes"], 128)
        # The outcome is reported, but a failed request must not become a mutation seed: the
        # next iteration would then mutate a shape the backend already refused.
        self.assertFalse(outcomes[0]["new_coverage_or_feature"])
        self.assertEqual(engine.corpus.seeds, [])

    def test_transport_error_is_archived_but_not_retained(self):
        executor = StubExecutor(status=None, error="connection refused", response_bytes=0)
        engine = FuzzEngine(QueryGenerator(make_state(), 5), ADAPTERS["milvus"](), executor)
        outcomes = engine.run(3, Phase.VALID)
        self.assertEqual(outcomes[0]["result"]["error"], "connection refused")
        self.assertFalse(outcomes[0]["new_coverage_or_feature"])

    def test_backend_status_code_is_carried_into_the_result(self):
        executor = StubExecutor(status=200, vdb_code=1100, vdb_message="cannot parse expression")
        engine = FuzzEngine(QueryGenerator(make_state(), 5), ADAPTERS["milvus"](), executor)
        outcome = engine.run(1, Phase.VALID)[0]
        self.assertEqual(outcome["result"]["status"], 200)
        self.assertEqual(outcome["result"]["vdb_code"], 1100)
        self.assertEqual(outcome["result"]["vdb_message"], "cannot parse expression")
        self.assertEqual(outcome["result"]["body"], '{"code": 1100, "message": "cannot parse expression"}')

    def test_backend_rejection_reasons_stay_distinguishable(self):
        # Milvus answers 200 for rejected queries, so without the body code every rejection would
        # look identical. The reason is reported on the outcome (and counted by the run summary);
        # it is deliberately not used to retain a seed, because a rejected shape is not a shape
        # worth mutating.
        engine = FuzzEngine(
            QueryGenerator(make_state(), 5),
            ADAPTERS["milvus"](),
            StubExecutor(vdb_code=1100, vdb_message="cannot parse expression"),
        )
        first = engine.run(1, Phase.VALID)[0]
        engine.executor = StubExecutor(vdb_code=1801, vdb_message="cannot find a vector field")
        second = engine.run(1, Phase.VALID)[0]
        self.assertEqual(first["result"]["vdb_code"], 1100)
        self.assertEqual(second["result"]["vdb_code"], 1801)
        self.assertFalse(first["new_coverage_or_feature"])
        self.assertFalse(second["new_coverage_or_feature"])
        self.assertFalse(
            [feature for feature in engine.corpus.seen_features if feature.startswith("vdb_code:")]
        )

    def test_backend_code_is_reported_even_without_a_message(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 5), ADAPTERS["milvus"](), StubExecutor(vdb_code=1100))
        outcome = engine.run(1, Phase.VALID)[0]
        self.assertEqual(outcome["result"]["vdb_code"], 1100)
        self.assertIsNone(outcome["result"]["vdb_message"])

    def test_successful_result_adds_no_vdb_code_feature(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 5), ADAPTERS["milvus"](), StubExecutor(status=200))
        engine.run(2, Phase.VALID)
        self.assertFalse([feature for feature in engine.corpus.seen_features if feature.startswith("vdb_code:")])


class SerializationFailureTests(unittest.TestCase):
    """A query the adapter cannot serialize is a finding, not a reason to abort the run."""

    def flaky_adapter(self, fail_on: int) -> type[Adapter]:
        class FlakyAdapter(Adapter):
            supported_kinds = (QueryKind.VECTOR,)
            calls = 0

            def serialize(self, query):
                type(self).calls += 1
                if type(self).calls == fail_on:
                    raise AdapterError("cannot express this query")
                return ADAPTERS["milvus"]().serialize(query)

        return FlakyAdapter

    def test_run_completes_the_whole_budget_instead_of_raising(self):
        adapter = self.flaky_adapter(fail_on=3)()
        engine = FuzzEngine(QueryGenerator(make_state(), 7), adapter, StubExecutor())
        outcomes = engine.run(6, Phase.VALID)
        self.assertEqual(len(outcomes), 6)
        self.assertEqual(len(engine.executor.requests), 5)

    def test_failure_is_recorded_on_the_outcome(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 7), self.flaky_adapter(fail_on=2)(), StubExecutor())
        failed = [outcome for outcome in engine.run(4, Phase.VALID) if outcome["adapter_error"]]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["adapter_error"]["type"], "AdapterError")
        self.assertEqual(failed[0]["adapter_error"]["message"], "cannot express this query")
        self.assertEqual(failed[0]["adapter_error"]["adapter"], "FlakyAdapter")
        # Nothing was built and nothing was sent for that query.
        self.assertIsNone(failed[0]["request"])
        self.assertIsNone(failed[0]["result"])

    def test_serialization_failure_is_reported_but_never_retained(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 7), self.flaky_adapter(fail_on=1)(), StubExecutor())
        outcomes = engine.run(3, Phase.VALID)
        self.assertTrue(outcomes[0]["adapter_error"])
        self.assertFalse(outcomes[0]["new_coverage_or_feature"])
        self.assertNotIn("adapter_error", engine.corpus.seen_features)

    def test_partial_outcomes_survive_an_executor_that_raises(self):
        class ExplodingExecutor(StubExecutor):
            def execute(self, request):
                if len(self.requests) >= 2:
                    raise KeyboardInterrupt
                return super().execute(request)

        engine = FuzzEngine(QueryGenerator(make_state(), 7), ADAPTERS["milvus"](), ExplodingExecutor())
        with self.assertRaises(KeyboardInterrupt):
            engine.run(5, Phase.VALID)
        # The engine exposes what it produced so the CLI can archive a partial run.
        self.assertEqual(len(engine.outcomes), 2)

    def test_mutation_path_records_parent_links(self):
        # With retention enabled the engine may mutate a corpus seed; every mutated query
        # must still point at its parent.
        engine = FuzzEngine(QueryGenerator(make_state(), 8), ADAPTERS["milvus"]())
        outcomes = engine.run(25, Phase.VALID)
        for item in outcomes:
            query = item["query"]
            if query["parent_id"] is not None:
                self.assertIn(query["parent_id"], {other["query"]["query_id"] for other in outcomes})

    def test_budget_is_exhausted_even_when_corpus_grows(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 13), ADAPTERS["milvus"]())
        self.assertEqual(len(engine.run(40, Phase.INVALID)), 40)
        self.assertGreater(len(engine.corpus.seeds), 0)

    def test_external_edges_are_consumed_by_query_id(self):
        # The engine narrows the generator to the adapter's kinds before generating, which
        # changes the RNG consumption, so the expected id must come from an engine-configured
        # generator created and consumed before any mutation happens.
        probe = FuzzEngine(QueryGenerator(make_state(), 6), ADAPTERS["milvus"]())
        first_query = next(probe.generator.generate(1, Phase.VALID))
        engine = FuzzEngine(QueryGenerator(make_state(), 6), ADAPTERS["milvus"]())
        outcomes = engine.run(12, Phase.VALID, {first_query.query_id: CoverageSignal(edges=frozenset({"module:only-once"}))})
        self.assertEqual(outcomes[0]["query"]["query_id"], first_query.query_id)
        self.assertTrue(outcomes[0]["new_coverage_or_feature"])
        self.assertIn("module:only-once", engine.corpus.seen_edges)

    def test_unsupported_phase_is_rejected(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 0), ADAPTERS["milvus"]())
        with self.assertRaises(ValueError):
            engine.run(1, "not-a-phase")


def narrow_generator(seed: int) -> QueryGenerator:
    """A generator carrying exactly the capabilities the engine gives a narrow backend."""
    generator = QueryGenerator(make_state(), seed)
    generator.supported_kinds = (QueryKind.VECTOR,)
    generator.supports_filter = False
    return generator


class NarrowBackendTests(unittest.TestCase):
    """A backend that declares ``supports_filter = False`` must never receive a filter.

    ``_one()`` attaches filters through ``self.supports_filter``, and ``mutate()`` only offers the
    filter branch when ``supports_filter`` is set, so a serializer that rejects filters stays
    unreachable through the engine. This documents that invariant for any narrow backend.
    """

    def test_generator_support_flags_come_from_the_vocabulary(self):
        engine = FuzzEngine(QueryGenerator(make_state(), 0), NarrowBackend())
        self.assertEqual(engine.generator.supported_kinds, (QueryKind.VECTOR,))
        self.assertFalse(engine.generator.supports_filter)
        self.assertFalse(engine.generator.supports_batch)

    def test_no_phase_ever_produces_a_filter(self):
        adapter = NarrowBackend()
        for phase in (Phase.VALID, Phase.BOUNDARY, Phase.INVALID):
            with self.subTest(phase=phase.value):
                engine = FuzzEngine(QueryGenerator(make_state(), 0), NarrowBackend())
                for query in engine.generator.generate(200, phase):
                    self.assertIsNone(query.filter)
                    self.assertEqual(adapter.serialize(query).method, "POST")

    def test_mutations_never_produce_a_filter(self):
        # The mutation branch set is gated by the same supports_filter flag as generation.
        parent = next(narrow_generator(0).generate(1, Phase.VALID))
        for seed in range(50):
            child = narrow_generator(seed).mutate(parent, Phase.BOUNDARY)
            self.assertIsNone(child.filter, f"seed {seed} produced a filter")
            self.assertIs(child.kind, QueryKind.VECTOR)

    def test_removing_filter_support_does_not_disable_mutation(self):
        parent = next(narrow_generator(0).generate(1, Phase.VALID))
        children = {narrow_generator(seed).mutate(parent, Phase.VALID).query_id for seed in range(20)}
        self.assertGreater(len(children), 1)
        self.assertNotIn(parent.query_id, children)

    def test_engine_run_completes_for_all_phases(self):
        for phase in (Phase.VALID, Phase.BOUNDARY, Phase.INVALID):
            with self.subTest(phase=phase.value):
                engine = FuzzEngine(QueryGenerator(make_state(), 0), NarrowBackend())
                self.assertEqual(len(engine.run(30, phase)), 30)

    def test_serializer_still_rejects_a_manually_built_filtered_query(self):
        # The adapter's guard remains in place for callers that bypass the engine.
        query = replace(narrow_generator(0).generate(1, Phase.VALID).__next__(), filter=Filter("year", "eq", 1))
        with self.assertRaises(Exception):
            NarrowBackend().serialize(query)


class RowExecutor:
    """Answers search requests with rows derived from the request itself.

    ``broken`` reverses the row order (a correct backend never does), and ``shift_ids`` makes the
    ids depend on the requested limit (so a smaller limit is not a prefix of a larger one). Both
    give the oracle something to catch without changing anything else.
    """

    def __init__(self, size: int = 50, broken: bool = False, shift_ids: bool = False):
        self.size = size
        self.broken = broken
        self.shift_ids = shift_ids
        self.requests = []

    def _group(self, limit: int, offset: int, base: int) -> list[dict]:
        available = max(0, self.size - offset)
        return [
            {"id": base + offset + index, "distance": 1.0 - (offset + index) / 100.0}
            for index in range(min(max(limit, 0), available))
        ]

    def execute(self, request):
        self.requests.append(request)
        limit = int(request.body.get("limit", 0))
        offset = int(request.body.get("offset") or 0)
        vectors = request.body.get("data") or [[0.0]]
        params = (request.body.get("searchParams") or {}).get("params") or {}
        if "radius" in params or "range_filter" in params:
            # A range search narrows the population, and these synthetic scores are never inside a
            # random range, so an honest stand-in answers with nothing at all.
            body = json.dumps({"code": 0, "data": []})
            return ExecutionResult(status=200, elapsed_ms=1.0, response_bytes=len(body), body=body, vdb_code=0)
        rows: list[dict] = []
        for group in range(len(vectors)):
            base = (limit * 100 if self.shift_ids else 0) + group * 1000
            rows.extend(self._group(limit, offset, base))
        if self.broken:
            rows = list(reversed(rows))
        body = json.dumps({"code": 0, "data": rows})
        return ExecutionResult(status=200, elapsed_ms=1.0, response_bytes=len(body), body=body, vdb_code=0)


class OracleTests(unittest.TestCase):
    """The engine turns a wrong-but-confident answer into an archived failure."""

    def generator(self, seed: int = 5) -> QueryGenerator:
        generator = QueryGenerator(make_state(), seed)
        return generator

    def test_a_consistent_response_produces_no_report(self):
        engine = FuzzEngine(self.generator(), ADAPTERS["milvus"](), RowExecutor(), oracle_rate=0.0)
        outcomes = engine.run(6, Phase.RANDOM)
        self.assertTrue(all("oracle" not in outcome for outcome in outcomes))
        self.assertFalse([outcome for outcome in outcomes if outcome["result"]["vdb_code"] != 0])

    def test_an_unsorted_response_is_reported_as_a_failure(self):
        engine = FuzzEngine(self.generator(), ADAPTERS["milvus"](), RowExecutor(broken=True), oracle_rate=0.0)
        violated = [outcome for outcome in engine.run(6, Phase.RANDOM) if outcome.get("oracle")]
        self.assertTrue(violated)
        kinds = {violation["kind"] for outcome in violated for violation in outcome["oracle"]["violations"]}
        self.assertIn("ordering", kinds)
        # A violating outcome is a failure even though the backend answered code 0 …
        self.assertTrue(all(not outcome["new_coverage_or_feature"] for outcome in violated))
        # … and the request/result are still archived so the finding is reproducible.
        self.assertEqual(violated[0]["result"]["vdb_code"], 0)
        self.assertEqual(violated[0]["request"]["path"], "/v2/vectordb/entities/search")

    def test_the_companion_budget_follows_the_oracle_rate(self):
        quiet = FuzzEngine(self.generator(), ADAPTERS["milvus"](), RowExecutor(), oracle_rate=0.0)
        quiet.run(8, Phase.RANDOM)
        self.assertEqual(len(quiet.executor.requests), 8)

        loud = FuzzEngine(self.generator(), ADAPTERS["milvus"](), RowExecutor(), oracle_rate=1.0)
        loud.run(8, Phase.RANDOM)
        self.assertGreater(len(loud.executor.requests), 8)

    def test_a_companion_that_is_not_a_prefix_is_reported(self):
        engine = FuzzEngine(
            self.generator(), PrefixStableMilvus(), RowExecutor(shift_ids=True), oracle_rate=1.0
        )
        outcomes = engine.run(6, Phase.RANDOM)
        kinds = {
            violation["kind"]
            for outcome in outcomes
            if outcome.get("oracle")
            for violation in outcome["oracle"]["violations"]
        }
        self.assertIn("prefix", kinds)
        reported = [outcome for outcome in outcomes if outcome.get("oracle", {}).get("companion")]
        self.assertTrue(reported)
        self.assertIn("changed", reported[0]["oracle"]["companion"])

    def test_an_approximate_backend_does_not_report_a_prefix(self):
        # Milvus's default AUTOINDEX is approximate: a different k may explore differently, so
        # the same synthetic response must not be archived as a prefix violation.
        engine = FuzzEngine(
            self.generator(), ADAPTERS["milvus"](), RowExecutor(shift_ids=True), oracle_rate=1.0
        )
        outcomes = engine.run(6, Phase.RANDOM)
        kinds = {
            violation["kind"]
            for outcome in outcomes
            if outcome.get("oracle")
            for violation in outcome["oracle"]["violations"]
        }
        self.assertNotIn("prefix", kinds)

    def test_the_oracle_rate_is_validated(self):
        with self.assertRaises(ValueError):
            FuzzEngine(self.generator(), ADAPTERS["milvus"](), None, oracle_rate=2.0)


class ExpectedRejectionTests(unittest.TestCase):
    """A refusal that follows from the request shape is reported, not counted as a defect.

    Milvus rejects "every row, no limit" when the predicate selects everything (an empty one, or
    one its optimizer folds to a constant) with ``1100 empty expression should be used with limit``.
    The engine tags that case so the run summary can count it apart from real findings.
    """

    REASON = "unbounded_scalar_query_without_predicate"
    REASON_AVG = "empty_result_avg_division_by_zero"
    AVG_MESSAGE = (
        "pipeline [proxy-query-groupby]: node [reduce_by_groups] operator failed: "
        "division by zero: count is 0 at row 0: invalid parameter"
    )

    def query(
        self,
        predicate=None,
        limit: int = 0,
        aggregations: tuple[str, ...] = (),
        group_by_fields: tuple[str, ...] = (),
    ) -> QuerySpec:
        return QuerySpec(
            query_id="q-degenerate",
            kind=QueryKind.QUERY,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="embedding",
            vector=[0.0] * 4,
            limit=limit,
            metric="COSINE",
            filter=predicate,
            output_fields=("year",),
            aggregations=aggregations,
            group_by_fields=group_by_fields,
        )

    def run_one(self, query: QuerySpec, code: int = 1100, message: str | None = None) -> dict:
        engine = FuzzEngine(
            QueryGenerator(make_state(), 0),
            ADAPTERS["milvus"](),
            StubExecutor(
                vdb_code=code,
                vdb_message=message if message is not None else "empty expression should be used with limit",
            ),
        )
        engine.generator.generate = lambda count, phase: iter([query])
        self.engine = engine
        return engine.run(1, Phase.RANDOM)[0]

    def tautology(self):
        return Not(And((Filter("year", ">", 10), Filter("year", "<", 0))))

    def test_a_tautological_filter_at_limit_zero_is_tagged_and_not_a_failure(self):
        outcome = self.run_one(self.query(self.tautology()))
        self.assertEqual(outcome["expected_rejection"], self.REASON)
        self.assertFalse(is_failure(outcome))

    def test_an_absent_filter_at_limit_zero_is_tagged(self):
        outcome = self.run_one(self.query(None))
        self.assertEqual(outcome["expected_rejection"], self.REASON)
        self.assertFalse(is_failure(outcome))

    def test_a_real_predicate_keeps_its_rejection_on_the_record(self):
        outcome = self.run_one(self.query(Filter("year", ">", 10)))
        self.assertNotIn("expected_rejection", outcome)
        self.assertTrue(is_failure(outcome))

    def test_a_tautology_at_a_positive_limit_is_not_excused(self):
        outcome = self.run_one(self.query(self.tautology(), limit=5))
        self.assertNotIn("expected_rejection", outcome)
        self.assertTrue(is_failure(outcome))

    def test_a_successful_degenerate_query_is_not_tagged(self):
        outcome = self.run_one(self.query(self.tautology()), code=0)
        self.assertNotIn("expected_rejection", outcome)
        self.assertFalse(is_failure(outcome))

    def test_an_empty_avg_is_tagged_and_not_a_failure(self):
        query = self.query(
            Filter("year", ">", 10),
            aggregations=("count(*)", "avg(year)"),
        )
        outcome = self.run_one(query, message=self.AVG_MESSAGE)
        self.assertEqual(outcome["expected_rejection"], self.REASON_AVG)
        self.assertFalse(is_failure(outcome))

    def test_empty_avg_at_a_positive_limit_is_not_excused(self):
        query = self.query(
            Filter("year", ">", 10),
            limit=5,
            aggregations=("count(*)", "avg(year)"),
        )
        outcome = self.run_one(query, message=self.AVG_MESSAGE)
        self.assertNotIn("expected_rejection", outcome)
        self.assertTrue(is_failure(outcome))

    def test_grouped_empty_avg_at_a_positive_limit_is_excused(self):
        query = self.query(
            Filter("year", ">", 10),
            limit=5,
            aggregations=("count(*)", "avg(year)"),
            group_by_fields=("year",),
        )
        outcome = self.run_one(query, message=self.AVG_MESSAGE)
        self.assertEqual(outcome["expected_rejection"], self.REASON_AVG)
        self.assertFalse(is_failure(outcome))

    def test_a_division_error_without_avg_is_not_excused(self):
        query = self.query(
            Filter("year", ">", 10),
            aggregations=("count(*)", "sum(year)"),
        )
        outcome = self.run_one(query, message=self.AVG_MESSAGE)
        self.assertNotIn("expected_rejection", outcome)
        self.assertTrue(is_failure(outcome))

    def test_avg_with_a_different_rejection_message_is_not_excused(self):
        query = self.query(
            Filter("year", ">", 10),
            aggregations=("avg(year)",),
        )
        outcome = self.run_one(query, message="some other invalid parameter")
        self.assertNotIn("expected_rejection", outcome)
        self.assertTrue(is_failure(outcome))

    def test_a_successful_avg_is_not_tagged(self):
        query = self.query(
            Filter("year", ">", 10),
            aggregations=("count(*)", "avg(year)"),
        )
        outcome = self.run_one(query, code=0, message=None)
        self.assertNotIn("expected_rejection", outcome)
        self.assertFalse(is_failure(outcome))

    def test_an_expected_rejection_never_becomes_a_mutation_seed(self):
        outcome = self.run_one(self.query(self.tautology()))
        self.assertFalse(outcome["new_coverage_or_feature"])
        self.assertEqual(self.engine.corpus.seeds, [])


class NegativeProbeTests(unittest.TestCase):
    """A negative probe's expected refusal is not a failure; an acceptance or a 5xx is."""

    def query(self) -> QuerySpec:
        return QuerySpec(
            query_id="q-negative",
            kind=QueryKind.FILTERED_VECTOR,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="embedding",
            vector=[0.1, 0.2],
            limit=0,
            metric="COSINE",
            negative="topk_zero",
            expected_codes=(1100,),
        )

    def result(self, code: int, status: int = 200) -> ExecutionResult:
        return ExecutionResult(
            status=status,
            elapsed_ms=1.0,
            response_bytes=20,
            body=json.dumps({"code": code}),
            vdb_code=code,
        )

    def test_an_expected_refusal_is_attributed_not_failed(self):
        result = self.result(1100)
        reason = expected_rejection(self.query(), result)
        self.assertEqual(reason, "negative:topk_zero")
        bug = classify_bug(self.query(), result, None, None, reason)
        self.assertEqual(bug, "expected_negative")
        self.assertFalse(
            is_failure(
                {"result": result.__dict__, "expected_rejection": reason, "bug_class": bug}
            )
        )

    def test_an_accepted_negative_probe_is_unexpected_acceptance(self):
        result = self.result(0)
        reason = expected_rejection(self.query(), result)
        self.assertIsNone(reason)
        bug = classify_bug(self.query(), result, None, None, reason)
        self.assertEqual(bug, "unexpected_acceptance")
        self.assertTrue(is_failure({"result": result.__dict__, "bug_class": bug}))

    def test_an_unexpected_code_is_a_finding(self):
        result = self.result(500)
        reason = expected_rejection(self.query(), result)
        self.assertIsNone(reason)
        bug = classify_bug(self.query(), result, None, None, reason)
        self.assertEqual(bug, "unexpected_error")
        self.assertTrue(is_failure({"result": result.__dict__, "bug_class": bug}))

    def test_a_5xx_is_never_excused_by_an_expected_code(self):
        result = self.result(1100, status=500)
        reason = expected_rejection(self.query(), result)
        self.assertIsNone(reason)
        bug = classify_bug(self.query(), result, None, None, reason)
        self.assertEqual(bug, "server_error")
        self.assertTrue(is_failure({"result": result.__dict__, "bug_class": bug}))

    def test_the_oracle_never_checks_a_negative_probe(self):
        # The refusal is the whole verdict; row/offset checks on an error or accepted probe body
        # would produce false positives such as fts_row_count or offset_window.
        engine = FuzzEngine(QueryGenerator(make_state(), 0), ADAPTERS["milvus"]())
        self.assertIsNone(engine._check(self.query(), self.result(1100)))
        self.assertIsNone(engine._check(self.query(), self.result(0)))


class KnownIssueTests(unittest.TestCase):
    """Tracked upstream issues are recorded apart from new failures."""

    def outcome_result(self, code: int, message: str = "") -> ExecutionResult:
        return ExecutionResult(
            status=200,
            elapsed_ms=1.0,
            response_bytes=20,
            body=json.dumps({"code": code, "message": message}),
            vdb_code=code,
            vdb_message=message,
        )

    def test_hybrid_empty_result_is_tagged(self):
        query = QuerySpec(
            query_id="q-hybrid",
            kind=QueryKind.HYBRID,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="",
            vector=[],
            limit=1,
            metric="",
        )
        result = self.outcome_result(
            1805, "fail to parse search result: the type of primary key(id) is not supported"
        )
        self.assertEqual(known_issue(query, result), KNOWN_ISSUE_HYBRID_EMPTY_1805)
        self.assertFalse(
            is_failure(
                {
                    "result": result.__dict__,
                    "known_issue": KNOWN_ISSUE_HYBRID_EMPTY_1805,
                    "bug_class": "unexpected_rejection",
                }
            )
        )

    def test_query_negative_limit_acceptance_is_tagged(self):
        query = QuerySpec(
            query_id="q-negative-limit",
            kind=QueryKind.QUERY,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="embedding",
            vector=[0.1],
            limit=-1,
            metric="COSINE",
            negative="topk_negative",
            expected_codes=(1100,),
        )
        result = self.outcome_result(0)
        self.assertEqual(known_issue(query, result), KNOWN_ISSUE_QUERY_NEGATIVE_LIMIT)
        self.assertFalse(
            is_failure(
                {
                    "result": result.__dict__,
                    "known_issue": KNOWN_ISSUE_QUERY_NEGATIVE_LIMIT,
                    "bug_class": "unexpected_acceptance",
                }
            )
        )

    def test_a_non_known_query_acceptance_still_fails(self):
        query = QuerySpec(
            query_id="q-negative-zero",
            kind=QueryKind.QUERY,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="embedding",
            vector=[0.1],
            limit=0,
            metric="COSINE",
            negative="topk_zero",
            expected_codes=(1100,),
        )
        self.assertIsNone(known_issue(query, self.outcome_result(0)))


class FtsResponseCheckTests(unittest.TestCase):
    """An empty BM25 page is still checked against the token index."""

    def test_an_unexpectedly_empty_fts_page_is_a_count_violation(self):
        profile = TextProfile(
            field="text",
            sparse_field="text_sparse",
            documents=2,
            token_ids={"wireless": frozenset({1, 2}), "camera": frozenset({2})},
        )
        state = make_state(
            text_fields=("text",),
            text_vector_fields=frozenset({"text_sparse"}),
            text_sources={"text": "text_sparse"},
            text_profiles={"text": profile},
        )
        query = QuerySpec(
            query_id="q-fts",
            kind=QueryKind.FTS,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="text_sparse",
            vector=[],
            limit=2,
            metric="BM25",
            text="wireless camera",
            text_field="text",
            output_fields=("year",),
        )
        result = ExecutionResult(
            status=200,
            elapsed_ms=1.0,
            response_bytes=30,
            body=json.dumps({"code": 0, "data": [], "topks": [0]}),
            vdb_code=0,
        )
        engine = FuzzEngine(QueryGenerator(state, 0), ADAPTERS["milvus"](), None)
        report = engine._check(query, result)
        self.assertIsNotNone(report)
        self.assertIn("fts_row_count", {item["kind"] for item in report["violations"]})


if __name__ == "__main__":
    unittest.main()
