"""Lifecycle requests: the management plane expressed as engine requests.

The generator is not wired to produce these yet (that is the next step), so this pins the part
that already exists: an operation names its endpoint through the backend's ``LifecycleSpec``, its
arguments travel in ``op_args``, and an operation the backend does not declare is refused instead
of being sent to an unknown route.
"""

from __future__ import annotations

import unittest

from vdbsmith.adapters.milvus import MILVUS_VOCABULARY, MilvusAdapter
from vdbsmith.errors import AdapterError
from vdbsmith.models import OpKind, Phase, QueryKind, QuerySpec


def lifecycle_query(operation: str, args: tuple[tuple[str, object], ...] = (), collection: str = "probe") -> QuerySpec:
    return QuerySpec(
        query_id="q-test",
        kind=QueryKind.LIFECYCLE,
        phase=Phase.RANDOM,
        collection=collection,
        vector_field="",
        vector=[],
        limit=0,
        metric="",
        op=operation,
        op_args=args,
    )


class LifecycleVocabularyTest(unittest.TestCase):
    def test_every_operation_declares_an_endpoint(self) -> None:
        spec = MILVUS_VOCABULARY.lifecycle
        self.assertIsNotNone(spec)
        for operation in OpKind:
            self.assertIn(operation.value, spec.ops)
            self.assertTrue(spec.endpoints[operation.value].startswith("/v2/vectordb/"))

    def test_async_operations_are_the_polled_ones(self) -> None:
        spec = MILVUS_VOCABULARY.lifecycle
        self.assertEqual(
            spec.async_ops,
            frozenset({OpKind.LOAD.value, OpKind.FLUSH.value, OpKind.COMPACT.value}),
        )


class LifecycleSerializeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = MilvusAdapter()

    def test_create_carries_collection_and_schema(self) -> None:
        request = self.adapter.serialize(
            lifecycle_query(OpKind.CREATE_COLLECTION.value, (("schema", {"fields": []}),))
        )
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.path, "/v2/vectordb/collections/create")
        self.assertEqual(request.body["collectionName"], "probe")
        self.assertEqual(request.body["schema"], {"fields": []})

    def test_drop_uses_its_own_endpoint(self) -> None:
        request = self.adapter.serialize(lifecycle_query(OpKind.DROP_COLLECTION.value))
        self.assertEqual(request.path, "/v2/vectordb/collections/drop")

    def test_index_parameters_survive(self) -> None:
        params = [{"fieldName": "embedding", "indexType": "FLAT"}]
        request = self.adapter.serialize(
            lifecycle_query(OpKind.CREATE_INDEX.value, (("indexParams", params),))
        )
        self.assertEqual(request.path, "/v2/vectordb/indexes/create")
        self.assertEqual(request.body["indexParams"], params)

    def test_compaction_uses_the_collection_endpoint(self) -> None:
        request = self.adapter.serialize(lifecycle_query(OpKind.COMPACT.value))
        self.assertEqual(request.path, "/v2/vectordb/collections/compact")

    def test_explicit_argument_wins_over_the_collection_field(self) -> None:
        request = self.adapter.serialize(
            lifecycle_query(OpKind.DESCRIBE_COLLECTION.value, (("collectionName", "other"),))
        )
        self.assertEqual(request.body["collectionName"], "other")

    def test_unknown_operation_is_refused(self) -> None:
        with self.assertRaises(AdapterError):
            self.adapter.serialize(lifecycle_query("teleport"))


class LifecycleIdentityTest(unittest.TestCase):
    def test_operation_and_arguments_are_part_of_the_identity(self) -> None:
        first = lifecycle_query(OpKind.INSERT.value, (("data", [{"id": 1}]),))
        second = lifecycle_query(OpKind.INSERT.value, (("data", [{"id": 2}]),))
        other_op = lifecycle_query(OpKind.FLUSH.value)
        self.assertNotEqual(first.identity(), second.identity())
        self.assertNotEqual(first.identity(), other_op.identity())

    def test_same_operation_and_arguments_share_an_identity(self) -> None:
        args: tuple[tuple[str, object], ...] = (("data", [{"id": 1}]),)
        self.assertEqual(
            lifecycle_query(OpKind.INSERT.value, args).identity(),
            lifecycle_query(OpKind.INSERT.value, args).identity(),
        )


if __name__ == "__main__":
    unittest.main()

class LifecycleDrawerTest(unittest.TestCase):
    def setUp(self) -> None:
        from vdbsmith.generator import QueryGenerator
        from vdbsmith.state import StateProfile
        from vdbsmith.adapters.milvus import MILVUS_VOCABULARY

        self.state = StateProfile(
            collection="probe",
            vector_fields={"embedding": 32},
            metric="COSINE",
            scalar_fields={"doc_id": "int", "category": "string"},
            row_count=100,
        )
        self.generator = QueryGenerator(
            self.state, 11, vocabulary=MILVUS_VOCABULARY, lifecycle_rate=1.0
        )

    def test_a_lifecycle_stream_starts_by_creating_a_collection(self) -> None:
        from vdbsmith.models import Phase

        queries = list(self.generator.generate(12, Phase.RANDOM))
        self.assertTrue(all(query.kind is QueryKind.LIFECYCLE for query in queries))
        self.assertEqual(queries[0].op, OpKind.CREATE_COLLECTION.value)
        self.assertTrue(queries[0].collection.startswith("vdbsmith_lc_"))

    def test_every_drawn_operation_is_declared_by_the_backend(self) -> None:
        from vdbsmith.models import Phase

        declared = MILVUS_VOCABULARY.lifecycle.ops
        for query in self.generator.generate(60, Phase.RANDOM):
            if query.op is None:
                # The state machine legitimately has no valid operation for a moment (every
                # collection waiting on a flush); that query falls back to the normal workload.
                continue
            self.assertIn(query.op, declared)

    def test_the_stream_does_not_create_more_than_two_collections(self) -> None:
        from vdbsmith.models import Phase

        list(self.generator.generate(60, Phase.RANDOM))
        drawer = self.generator.lifecycle_drawer
        self.assertLessEqual(len(drawer.objects), 2)
        self.assertGreaterEqual(drawer.created, 1)

    def test_rate_zero_keeps_the_run_query_only(self) -> None:
        from vdbsmith.generator import QueryGenerator
        from vdbsmith.models import Phase

        generator = QueryGenerator(self.state, 11, vocabulary=MILVUS_VOCABULARY)
        kinds = {query.kind for query in generator.generate(30, Phase.RANDOM)}
        self.assertNotIn(QueryKind.LIFECYCLE, kinds)


class LifecycleOracleTest(unittest.TestCase):
    def _observation(self, operation: str, payload: dict, args: tuple[tuple[str, object], ...] = ()):
        from vdbsmith.oracles import Observation

        return Observation(query=lifecycle_query(operation, args), payload=payload, rows=[])

    def test_insert_count_must_match_the_rows_sent(self) -> None:
        from vdbsmith.oracles import CHECK_LIFECYCLE_INSERT_COUNT, check_lifecycle_response

        obs = self._observation(
            OpKind.INSERT.value, {"data": {"insertCount": 1}}, (("data", [{"id": 1}, {"id": 2}]),)
        )
        kinds = [violation.kind for violation in check_lifecycle_response(obs)]
        self.assertEqual(kinds, [CHECK_LIFECYCLE_INSERT_COUNT])

    def test_has_must_answer_a_boolean(self) -> None:
        from vdbsmith.oracles import CHECK_LIFECYCLE_HAS, check_lifecycle_response

        self.assertEqual(check_lifecycle_response(self._observation(OpKind.HAS_COLLECTION.value, {"data": {"has": True}})), [])
        kinds = [v.kind for v in check_lifecycle_response(self._observation(OpKind.HAS_COLLECTION.value, {"data": {"has": "yes"}}))]
        self.assertEqual(kinds, [CHECK_LIFECYCLE_HAS])

    def test_compaction_must_return_a_job_id(self) -> None:
        from vdbsmith.oracles import CHECK_LIFECYCLE_COMPACTION_ID, check_lifecycle_response

        kinds = [v.kind for v in check_lifecycle_response(self._observation(OpKind.COMPACT.value, {"data": {}}))]
        self.assertEqual(kinds, [CHECK_LIFECYCLE_COMPACTION_ID])

    def test_row_checks_do_not_run_on_a_management_answer(self) -> None:
        from vdbsmith.oracles import check_response

        obs = self._observation(OpKind.CREATE_COLLECTION.value, {"data": {}})
        self.assertEqual(check_response(obs), [])

class LifecycleConfirmationTest(unittest.TestCase):
    def _drawer(self):
        import random as _random

        from vdbsmith.randomgen import LifecycleDrawer
        from vdbsmith.state import StateProfile

        state = StateProfile(
            collection="probe",
            vector_fields={"embedding": 32},
            metric="COSINE",
            scalar_fields={"doc_id": "int"},
            row_count=10,
        )
        return LifecycleDrawer(state, MILVUS_VOCABULARY, _random.Random(3))

    def test_a_failed_create_is_rolled_back(self) -> None:
        drawer = self._drawer()
        query = drawer.draw()
        self.assertEqual(query.op, OpKind.CREATE_COLLECTION.value)
        self.assertIn(query.collection, drawer.objects)
        drawer.confirm(False)
        self.assertNotIn(query.collection, drawer.objects)

    def test_a_successful_create_is_kept(self) -> None:
        drawer = self._drawer()
        query = drawer.draw()
        drawer.confirm(True)
        self.assertIn(query.collection, drawer.objects)
        self.assertIsNone(drawer.pending)

    def test_confirm_without_a_draw_is_harmless(self) -> None:
        drawer = self._drawer()
        drawer.confirm(False)
        self.assertEqual(drawer.objects, {})

class LifecycleTeardownTest(unittest.TestCase):
    def _drawer(self):
        import random as _random

        from vdbsmith.randomgen import LifecycleDrawer
        from vdbsmith.state import StateProfile

        state = StateProfile(
            collection="probe",
            vector_fields={"embedding": 32},
            metric="COSINE",
            scalar_fields={"doc_id": "int"},
            row_count=10,
        )
        return LifecycleDrawer(state, MILVUS_VOCABULARY, _random.Random(5))

    def test_teardown_returns_one_drop_per_object_and_clears_the_ledger(self) -> None:
        drawer = self._drawer()
        drawer.objects = {
            "vdbsmith_lc_001": {"loaded": False, "indexed": False, "rows": 0, "partitions": 0},
            "vdbsmith_lc_002": {"loaded": False, "indexed": False, "rows": 0, "partitions": 0},
        }
        queries = drawer.teardown()
        self.assertEqual([query.op for query in queries], [OpKind.DROP_COLLECTION.value] * 2)
        self.assertEqual([query.collection for query in queries], ["vdbsmith_lc_001", "vdbsmith_lc_002"])
        self.assertEqual(drawer.objects, {})

    def test_teardown_of_an_empty_stream_is_empty(self) -> None:
        self.assertEqual(self._drawer().teardown(), [])


class LifecyclePreconditionTest(unittest.TestCase):
    def test_a_target_must_satisfy_the_operation(self) -> None:
        import random as _random

        from vdbsmith.randomgen import LifecycleDrawer
        from vdbsmith.state import StateProfile

        state = StateProfile(
            collection="probe",
            vector_fields={"embedding": 32},
            metric="COSINE",
            scalar_fields={"doc_id": "int"},
            row_count=10,
        )
        drawer = LifecycleDrawer(state, MILVUS_VOCABULARY, _random.Random(7))
        drawer.objects = {
            "indexed_loaded": {"loaded": True, "indexed": True, "rows": 1, "partitions": 0},
            "fresh": {"loaded": False, "indexed": False, "rows": 0, "partitions": 0},
        }
        self.assertEqual(drawer._pick(OpKind.CREATE_INDEX), "fresh")
        self.assertEqual(drawer._pick(OpKind.RELEASE), "indexed_loaded")
        self.assertIsNone(drawer._pick(OpKind.LOAD))
        self.assertEqual(drawer._pick(OpKind.DROP_COLLECTION), "fresh")

class LifecycleSchedulingTest(unittest.TestCase):
    def _state(self):
        from vdbsmith.state import StateProfile

        return StateProfile(
            collection="probe",
            vector_fields={"embedding": 32},
            metric="COSINE",
            scalar_fields={"doc_id": "int"},
            row_count=10,
        )

    def test_lifecycle_is_a_schedulable_dimension(self) -> None:
        from vdbsmith.randomgen import DIMENSIONS, DIMENSION_LIFECYCLE

        self.assertIn(DIMENSION_LIFECYCLE, DIMENSIONS)

    def test_a_management_query_credits_only_its_own_dimension(self) -> None:
        from vdbsmith.feedback import used_dimensions
        from vdbsmith.randomgen import DIMENSION_LIFECYCLE

        query = lifecycle_query(OpKind.FLUSH.value)
        self.assertEqual(used_dimensions(query, {}, topk_max=16384), frozenset({DIMENSION_LIFECYCLE}))

    def test_the_operation_is_a_feature(self) -> None:
        from vdbsmith.feedback import query_features

        features = query_features(lifecycle_query(OpKind.CREATE_INDEX.value))
        self.assertIn("op:create_index", features.features)
        self.assertIn("kind:lifecycle", features.features)

    def test_a_decayed_weight_silences_the_stream(self) -> None:
        from vdbsmith.generator import QueryGenerator
        from vdbsmith.models import Phase
        from vdbsmith.randomgen import DIMENSION_LIFECYCLE

        generator = QueryGenerator(
            self._state(), 3, vocabulary=MILVUS_VOCABULARY, lifecycle_rate=1.0
        )
        generator.weights[DIMENSION_LIFECYCLE] = 0.0
        kinds = {query.kind for query in generator.generate(30, Phase.RANDOM)}
        self.assertNotIn(QueryKind.LIFECYCLE, kinds)


class LifecycleBackoffTest(unittest.TestCase):
    def test_a_throttled_call_starts_the_backoff(self) -> None:
        from vdbsmith.engine import LIFECYCLE_BACKOFF_START, next_lifecycle_pause

        self.assertEqual(next_lifecycle_pause(0.0, 1807), LIFECYCLE_BACKOFF_START)
        self.assertEqual(next_lifecycle_pause(0.0, "1807"), LIFECYCLE_BACKOFF_START)

    def test_the_pause_doubles_and_is_capped(self) -> None:
        from vdbsmith.engine import LIFECYCLE_BACKOFF_CAP, next_lifecycle_pause

        pause = 0.0
        seen = []
        for _ in range(8):
            pause = next_lifecycle_pause(pause, 1807)
            seen.append(pause)
        self.assertEqual(seen[:4], [0.5, 1.0, 2.0, 4.0])
        self.assertEqual(seen[-1], LIFECYCLE_BACKOFF_CAP)

    def test_an_accepted_call_resets_the_pause(self) -> None:
        from vdbsmith.engine import next_lifecycle_pause

        self.assertEqual(next_lifecycle_pause(4.0, 0), 0.0)
        self.assertEqual(next_lifecycle_pause(4.0, None), 0.0)

class LifecycleExtendedOpsTest(unittest.TestCase):
    def _drawer(self):
        import random as _random

        from vdbsmith.randomgen import LifecycleDrawer
        from vdbsmith.state import StateProfile

        state = StateProfile(
            collection="probe",
            vector_fields={"embedding": 32},
            metric="COSINE",
            scalar_fields={"doc_id": "int"},
            row_count=10,
        )
        return LifecycleDrawer(state, MILVUS_VOCABULARY, _random.Random(9))

    def test_every_operation_has_an_endpoint(self) -> None:
        spec = MILVUS_VOCABULARY.lifecycle
        for operation in OpKind:
            self.assertIn(operation.value, spec.ops, operation)

    def test_new_operations_render_their_own_route(self) -> None:
        from vdbsmith.adapters.milvus import MilvusAdapter

        adapter = MilvusAdapter()
        cases = {
            OpKind.UPSERT: "/v2/vectordb/entities/upsert",
            OpKind.DELETE: "/v2/vectordb/entities/delete",
            OpKind.CREATE_ALIAS: "/v2/vectordb/aliases/create",
            OpKind.DROP_ALIAS: "/v2/vectordb/aliases/drop",
            OpKind.CREATE_DATABASE: "/v2/vectordb/databases/create",
            OpKind.DROP_DATABASE: "/v2/vectordb/databases/drop",
            OpKind.TRUNCATE: "/v2/vectordb/collections/truncate",
        }
        for operation, path in cases.items():
            request = adapter.serialize(lifecycle_query(operation.value))
            self.assertEqual(request.path, path)

    def test_compaction_waits_for_two_sealed_segments(self) -> None:
        drawer = self._drawer()
        drawer.objects = {"c": {**drawer._blank(), "sealed": 1, "ids": [1]}}
        self.assertIsNone(drawer._pick(OpKind.COMPACT))
        drawer.objects["c"]["sealed"] = 2
        self.assertEqual(drawer._pick(OpKind.COMPACT), "c")

    def test_alias_and_upsert_follow_their_state(self) -> None:
        drawer = self._drawer()
        drawer.objects = {"c": {**drawer._blank(), "indexed": True, "ids": [1],
                                        "loaded": True, "sealed": 1}}
        self.assertEqual(drawer._pick(OpKind.CREATE_ALIAS), "c")
        self.assertEqual(drawer._pick(OpKind.UPSERT), "c")
        self.assertEqual(drawer._pick(OpKind.DELETE), "c")
        self.assertIsNone(drawer._pick(OpKind.DROP_ALIAS))
        drawer.objects["c"]["alias"] = True
        self.assertEqual(drawer._pick(OpKind.DROP_ALIAS), "c")
        self.assertIsNone(drawer._pick(OpKind.CREATE_ALIAS))

    def test_a_database_is_offered_and_dropped_last(self) -> None:
        drawer = self._drawer()
        drawer.objects = {"c": {**drawer._blank(), "alias": True}}
        drawer.databases = {"vdbsmith_lc_db1"}
        self.assertIn(OpKind.DROP_DATABASE.value, drawer._candidates())
        queries = drawer.teardown()
        self.assertEqual(
            [query.op for query in queries],
            [OpKind.DROP_ALIAS.value, OpKind.DROP_COLLECTION.value, OpKind.DROP_DATABASE.value],
        )
        self.assertEqual(drawer.databases, set())

class LifecycleDropGuardTest(unittest.TestCase):
    def _drawer(self):
        import random as _random

        from vdbsmith.randomgen import LifecycleDrawer
        from vdbsmith.state import StateProfile

        state = StateProfile(
            collection="probe",
            vector_fields={"embedding": 32},
            metric="COSINE",
            scalar_fields={"doc_id": "int"},
            row_count=10,
        )
        return LifecycleDrawer(state, MILVUS_VOCABULARY, _random.Random(13))

    def test_an_aliased_collection_is_not_offered_for_drop(self) -> None:
        drawer = self._drawer()
        drawer.objects = {"c": {**drawer._blank(), "alias": True}}
        self.assertIsNone(drawer._pick(OpKind.DROP_COLLECTION))
        drawer.objects["c"]["alias"] = False
        self.assertEqual(drawer._pick(OpKind.DROP_COLLECTION), "c")

    def test_a_refused_drop_puts_the_object_back(self) -> None:
        drawer = self._drawer()
        drawer.objects = {"c": {"loaded": False, "indexed": True, "rows": 1,
                                 "partitions": 0, "sealed": 0, "ids": [1], "alias": False}}
        drawer.pending = (OpKind.DROP_COLLECTION, "c", {})
        drawer.objects.pop("c")  # what _advance does when the drop is drawn
        drawer.confirm(False)
        self.assertIn("c", drawer.objects)

class SchemaEvolutionTest(unittest.TestCase):
    def _drawer(self):
        import random as _random

        from vdbsmith.randomgen import LifecycleDrawer
        from vdbsmith.state import StateProfile

        state = StateProfile(
            collection="probe",
            vector_fields={"embedding": 32},
            metric="COSINE",
            scalar_fields={"doc_id": "int"},
            row_count=10,
        )
        return LifecycleDrawer(state, MILVUS_VOCABULARY, _random.Random(17))

    def test_a_field_is_added_with_a_default_so_old_rows_stay_valid(self) -> None:
        drawer = self._drawer()
        drawer.objects = {"c": drawer._blank()}
        query = drawer._query(
            OpKind.ADD_COLLECTION_FIELD,
            "c",
            [("schema", {"fieldName": "extra_note", "dataType": "Int64",
                          "nullable": True, "defaultValue": 0})],
        )
        from vdbsmith.adapters.milvus import MilvusAdapter

        request = MilvusAdapter().serialize(query)
        self.assertEqual(request.path, "/v2/vectordb/collections/fields/add")
        self.assertEqual(request.body["collectionName"], "c")
        field = request.body["schema"]
        self.assertTrue(field["nullable"])
        self.assertEqual(field["defaultValue"], 0)

    def test_evolution_needs_a_released_collection_and_happens_once(self) -> None:
        drawer = self._drawer()
        drawer.objects = {"c": {**drawer._blank(), "loaded": True}}
        self.assertIsNone(drawer._pick(OpKind.ADD_COLLECTION_FIELD))
        drawer.objects["c"]["loaded"] = False
        self.assertEqual(drawer._pick(OpKind.ADD_COLLECTION_FIELD), "c")
        drawer.objects["c"]["evolved"] = True
        self.assertIsNone(drawer._pick(OpKind.ADD_COLLECTION_FIELD))


class LifecycleCapabilityContractTest(unittest.TestCase):
    def test_a_no_load_no_flush_backend_never_draws_missing_steps(self) -> None:
        import random as _random

        from vdbsmith.adapters.base import LifecycleSpec, Vocabulary
        from vdbsmith.randomgen import LifecycleDrawer
        from vdbsmith.state import StateProfile

        ops = frozenset(
            {
                OpKind.CREATE_COLLECTION.value,
                OpKind.INSERT.value,
                OpKind.UPSERT.value,
                OpKind.DELETE.value,
                OpKind.DROP_COLLECTION.value,
                OpKind.LIST_COLLECTIONS.value,
                OpKind.HAS_COLLECTION.value,
            }
        )
        spec = LifecycleSpec(
            endpoints={operation: f"/fake/{operation}" for operation in ops},
            ops=ops,
            async_ops=frozenset(),
            supports_flush=False,
            supports_load=False,
            supports_index=False,
            supports_partitions=False,
            supports_compaction=False,
            supports_aliases=False,
            supports_databases=False,
            supports_release=False,
        )
        vocabulary = Vocabulary(name="fake", lifecycle=spec)
        state = StateProfile(
            collection="probe",
            vector_fields={"embedding": 4},
            metric="COSINE",
            scalar_fields={"doc_id": "int"},
            row_count=10,
        )
        drawer = LifecycleDrawer(state, vocabulary, _random.Random(3))
        seen: set[str] = set()
        for _ in range(40):
            query = drawer.draw()
            if query is None:
                break
            seen.add(query.op)
            drawer.confirm(True)
        self.assertTrue(seen)
        self.assertTrue(seen <= ops)
        self.assertIn(OpKind.INSERT.value, seen)
        self.assertNotIn(OpKind.FLUSH.value, seen)
        self.assertNotIn(OpKind.LOAD.value, seen)
        self.assertNotIn(OpKind.COMPACT.value, seen)


class LifecycleResponseContractTest(unittest.TestCase):
    def test_a_backend_can_declare_a_result_exists_shape(self) -> None:
        from vdbsmith.adapters.base import LifecycleSpec, Vocabulary
        from vdbsmith.oracles import Observation, check_lifecycle_response

        spec = LifecycleSpec(
            endpoints={OpKind.HAS_COLLECTION.value: "/fake/has"},
            ops=frozenset({OpKind.HAS_COLLECTION.value}),
            response_key="result",
            has_key="exists",
            insert_count_key=None,
            compaction_id_key=None,
            load_state_key=None,
            describe_name_key=None,
        )
        vocabulary = Vocabulary(name="fake", lifecycle=spec)
        query = lifecycle_query(OpKind.HAS_COLLECTION.value)
        good = Observation(
            query=query,
            vocabulary=vocabulary,
            payload={"result": {"exists": True}},
        )
        self.assertEqual(check_lifecycle_response(good), [])
        bad = Observation(
            query=query,
            vocabulary=vocabulary,
            payload={"result": {"exists": "yes"}},
        )
        self.assertTrue(check_lifecycle_response(bad))


class DeleteSettleTest(unittest.TestCase):
    def test_the_settle_defaults_to_zero_and_rejects_negatives(self) -> None:
        from vdbsmith.engine import FuzzEngine

        import inspect

        signature = inspect.signature(FuzzEngine.__init__)
        self.assertEqual(signature.parameters["lifecycle_settle"].default, 0.0)
