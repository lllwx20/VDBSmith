"""Model check of the lifecycle state machine, without a server.

The drawer decides the order of management operations before any request is sent, so the ordering
rules can be checked by replaying the draws: a compaction only after two flushes on the same
collection, a load only after the index, one index per collection, an alias drop only after its
create, and never more than one scratch database. This is what a live run would exercise; running
it here keeps the check available when the server is not.
"""

from __future__ import annotations

import random
import unittest

from vdbsmith.adapters.milvus import MILVUS_VOCABULARY
from vdbsmith.models import OpKind
from vdbsmith.randomgen import LifecycleDrawer
from vdbsmith.state import StateProfile


def drawer(seed: int = 1) -> LifecycleDrawer:
    state = StateProfile(
        collection="probe",
        vector_fields={"embedding": 32},
        metric="COSINE",
        scalar_fields={"doc_id": "int", "category": "string"},
        row_count=100,
    )
    return LifecycleDrawer(state, MILVUS_VOCABULARY, random.Random(seed))


class LifecycleOrderingTest(unittest.TestCase):
    def test_a_replayed_stream_never_violates_a_precondition(self) -> None:
        for seed in range(5):
            machine = drawer(seed)
            sealed: dict[str, int] = {}
            indexed: set[str] = set()
            loaded: set[str] = set()
            aliased: set[str] = set()
            databases: set[str] = set()
            for _ in range(300):
                query = machine.draw()
                if query is None:
                    break
                operation = OpKind(query.op)
                name = query.collection
                if operation is OpKind.COMPACT:
                    self.assertGreaterEqual(
                        sealed.get(name, 0), 2, f"compaction on {name} with one segment"
                    )
                elif operation is OpKind.CREATE_INDEX:
                    self.assertNotIn(name, indexed, f"second index on {name}")
                    indexed.add(name)
                elif operation is OpKind.LOAD:
                    self.assertIn(name, indexed, f"load on unindexed {name}")
                    loaded.add(name)
                elif operation is OpKind.RELEASE:
                    loaded.discard(name)
                elif operation is OpKind.FLUSH:
                    sealed[name] = sealed.get(name, 0) + 1
                elif operation is OpKind.DROP_INDEX:
                    # Dropping the index makes the collection indexable again; the replay has to
                    # follow that, or a legitimate re-create reads as a duplicate.
                    indexed.discard(name)
                elif operation is OpKind.CREATE_ALIAS:
                    self.assertNotIn(name, aliased)
                    aliased.add(name)
                elif operation is OpKind.DROP_ALIAS:
                    self.assertIn(name, aliased)
                    aliased.discard(name)
                elif operation is OpKind.CREATE_DATABASE:
                    self.assertLessEqual(len(databases), 1)
                    databases.add(str(dict(query.op_args)["dbName"]))
                elif operation is OpKind.DROP_DATABASE:
                    self.assertTrue(databases)
                    databases.discard(str(dict(query.op_args)["dbName"]))
                elif operation is OpKind.RENAME_COLLECTION:
                    # A rename moves the ledger entry: everything known about the collection has
                    # to follow the new name, in the drawer and in this replay alike.
                    new = str(dict(query.op_args)["newCollectionName"])
                    if name in sealed:
                        sealed[new] = sealed.pop(name)
                    for names in (indexed, loaded, aliased):
                        if name in names:
                            names.discard(name)
                            names.add(new)
                elif operation is OpKind.DROP_COLLECTION:
                    self.assertNotIn(name, loaded, "dropped a loaded collection")
                    sealed.pop(name, None)
                    indexed.discard(name)

    def test_the_stream_reaches_every_management_operation(self) -> None:
        seen: set[str] = set()
        machine = drawer(11)
        for _ in range(900):
            query = machine.draw()
            if query is None:
                # The state machine legitimately has no valid candidate for a moment (every
                # object busy); that is not the end of the stream.
                continue
            seen.add(query.op)
        # The staged lifecycle must appear in full; the free-read half is state dependent, so it
        # is checked by variety rather than by an exact set (a released collection is the only one
        # that can take an alter-properties call, for instance).
        staged = {
            OpKind.CREATE_COLLECTION.value,
            OpKind.INSERT.value,
            OpKind.FLUSH.value,
            OpKind.CREATE_INDEX.value,
            OpKind.LOAD.value,
            OpKind.UPSERT.value,
            OpKind.DELETE.value,
            OpKind.COMPACT.value,
            OpKind.RELEASE.value,
            OpKind.DROP_COLLECTION.value,
            OpKind.CREATE_PARTITION.value,
            OpKind.LOAD_PARTITION.value,
            OpKind.RELEASE_PARTITION.value,
            OpKind.DROP_PARTITION.value,
        }
        self.assertTrue(staged <= seen, f"lifecycle incomplete: {sorted(staged - seen)}")
        self.assertGreaterEqual(len(seen), 20, f"only {len(seen)} kinds drawn: {sorted(seen)}")

    def test_teardown_leaves_nothing_behind(self) -> None:
        machine = drawer(3)
        for _ in range(200):
            if machine.draw() is None:
                break
        queries = machine.teardown()
        self.assertTrue(queries)
        self.assertEqual(machine.objects, {})
        self.assertEqual(machine.databases, set())
        self.assertIsNone(machine.pending)


if __name__ == "__main__":
    unittest.main()
