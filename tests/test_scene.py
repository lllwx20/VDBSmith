"""The scene's setup is a sequence of management requests, not a function call.

The behaviour is the same as the preparer's loop; what changes is that every step is a request the
adapter renders and the executor sends, so the archive can show what a scene actually did before
it fuzzed.
"""

from __future__ import annotations

import unittest

from vdbsmith.adapters.milvus import MilvusAdapter
from vdbsmith.milvus_setup import MilvusSetupConfig
from vdbsmith.models import OpKind
from vdbsmith.scene import execute_ops, setup_ops, summarize_ops


def config(row_count: int = 4, batch: int = 2, flush: bool = False) -> MilvusSetupConfig:
    return MilvusSetupConfig.from_dict(
        {
            "connection": {"uri": "http://127.0.0.1:19530", "token": "", "database": "default"},
            "dataset": {
                "collection": "scene_probe",
                "primary_field": "id",
                "vector_fields": [{"name": "embedding", "dimension": 4, "metric": "COSINE"}],
                "row_count": row_count,
                "batch_size": batch,
                "seed": 3,
                "scalar_fields": {"doc_id": "int", "category": "string"},
                "flush_batches": flush,
            },
        }
    )


class _Result:
    def __init__(self, ok: bool) -> None:
        self.succeeded = ok
        self.vdb_code = 0 if ok else 1100


class _Executor:
    def __init__(self, fail_at: int | None = None) -> None:
        self.calls = 0
        self.fail_at = fail_at
        self.requests: list = []

    def execute(self, request):
        self.calls += 1
        self.requests.append(request)
        return _Result(self.calls != self.fail_at)


class SetupOpsTest(unittest.TestCase):
    def test_setup_is_create_then_inserts_then_load(self) -> None:
        ops = setup_ops(config())
        self.assertEqual(
            [op.op for op in ops],
            [OpKind.CREATE_COLLECTION.value, OpKind.INSERT.value, OpKind.INSERT.value, OpKind.LOAD.value],
        )
        self.assertTrue(all(op.collection == "scene_probe" for op in ops))

    def test_each_insert_carries_one_batch(self) -> None:
        ops = setup_ops(config(row_count=5, batch=2))
        inserts = [op for op in ops if op.op == OpKind.INSERT.value]
        self.assertEqual([len(dict(op.op_args)["data"]) for op in inserts], [2, 2, 1])

    def test_flush_between_batches_when_requested(self) -> None:
        ops = setup_ops(config(flush=True))
        self.assertEqual(
            [op.op for op in ops],
            [
                OpKind.CREATE_COLLECTION.value,
                OpKind.INSERT.value,
                OpKind.FLUSH.value,
                OpKind.INSERT.value,
                OpKind.LOAD.value,
            ],
        )

    def test_the_create_body_carries_the_index_parameters(self) -> None:
        create = setup_ops(config())[0]
        body = dict(create.op_args)
        # The operation carries the request body itself (the preparer's payload is already one),
        # so the index parameters travel with the create instead of a separate index call.
        self.assertIn("indexParams", body)
        self.assertTrue(body["indexParams"])
        self.assertEqual(body["collectionName"], "scene_probe")


class ExecuteOpsTest(unittest.TestCase):
    def test_a_successful_setup_runs_every_request(self) -> None:
        executor = _Executor()
        records = execute_ops(MilvusAdapter(), executor, setup_ops(config()))
        self.assertEqual(len(records), 4)
        self.assertTrue(all(record["ok"] for record in records))
        self.assertEqual([record["op"] for record in records],
                         [OpKind.CREATE_COLLECTION.value, OpKind.INSERT.value,
                          OpKind.INSERT.value, OpKind.LOAD.value])

    def test_the_setup_stops_at_the_first_refusal(self) -> None:
        executor = _Executor(fail_at=2)
        records = execute_ops(MilvusAdapter(), executor, setup_ops(config()))
        self.assertEqual(len(records), 2)
        self.assertFalse(records[-1]["ok"])
        self.assertEqual(executor.calls, 2)

    def test_summary_counts_operations_and_reports_failures(self) -> None:
        records = execute_ops(MilvusAdapter(), _Executor(fail_at=2), setup_ops(config()))
        summary = summarize_ops(records)
        self.assertEqual(summary["attempted"], 2)
        self.assertEqual(summary["ok"], 1)
        self.assertEqual(summary["ops"], {OpKind.CREATE_COLLECTION.value: 1, OpKind.INSERT.value: 1})
        self.assertEqual(len(summary["failed"]), 1)


if __name__ == "__main__":
    unittest.main()
