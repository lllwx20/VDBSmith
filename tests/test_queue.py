"""Unit tests for the FIFO sent-query queue."""

from __future__ import annotations

import unittest
from dataclasses import replace

from vdbsmith.models import Phase, QueryKind, QuerySpec
from vdbsmith.queue import SentQueryQueue


def query(query_id: str, limit: int = 5) -> QuerySpec:
    return QuerySpec(
        query_id=query_id,
        kind=QueryKind.VECTOR,
        phase=Phase.RANDOM,
        collection="demo",
        vector_field="embedding",
        vector=[0.1, 0.2],
        limit=limit,
        metric="COSINE",
    )


class FakeResult:
    def __init__(self, code=0, succeeded=True):
        self.vdb_code = code
        self.succeeded = succeeded


class SentQueryQueueTests(unittest.TestCase):
    def test_empty_queue_has_no_choice(self):
        queue = SentQueryQueue()
        self.assertEqual(len(queue), 0)
        self.assertIsNone(queue.choose())
        self.assertEqual(queue.stats()["size"], 0)

    def test_records_every_sent_query_and_rotates_in_fifo_order(self):
        queue = SentQueryQueue()
        for index in range(3):
            self.assertTrue(queue.record(query(f"q-{index}")))
        self.assertEqual(len(queue), 3)
        self.assertEqual([queue.choose().query.query_id for _ in range(4)], ["q-0", "q-1", "q-2", "q-0"])
        self.assertEqual(
            {entry.query.query_id: entry.picks for entry in queue.entries},
            {"q-0": 2, "q-1": 1, "q-2": 1},
        )

    def test_a_repeated_query_keeps_its_position_and_updates_counters(self):
        queue = SentQueryQueue()
        queue.record(query("q-a"), FakeResult(code=0))
        queue.record(query("q-b"), FakeResult(code=1100, succeeded=False))
        self.assertFalse(queue.record(query("q-a"), FakeResult(code=1100, succeeded=False)))
        self.assertEqual(len(queue), 2)
        self.assertEqual(queue.repeats, 1)
        first = queue.entries[0]
        self.assertEqual(first.query.query_id, "q-a")
        self.assertEqual(first.sends, 2)
        self.assertEqual(first.last_code, 1100)
        self.assertFalse(first.accepted)

    def test_max_size_evicts_the_oldest_entry(self):
        queue = SentQueryQueue(max_size=2)
        for index in range(3):
            queue.record(query(f"q-{index}"))
        self.assertEqual(len(queue), 2)
        self.assertNotIn("q-0", queue)
        self.assertIn("q-1", queue)
        self.assertEqual(queue.evictions, 1)
        self.assertEqual(queue.stats()["recorded"], 3)
        self.assertEqual(queue.stats()["unique"], 2)

    def test_a_query_without_an_id_is_refused(self):
        with self.assertRaisesRegex(ValueError, "query_id"):
            SentQueryQueue().record(query(""))

    def test_a_predicate_skips_ineligible_entries_and_preserves_order(self):
        queue = SentQueryQueue()
        queue.record(query("q-normal"))
        queue.record(
            replace(
                query("q-negative"),
                negative="rrf_k_zero",
                expected_status=(422,),
                expected_message="rrf",
            )
        )
        queue.record(query("q-later"))
        self.assertEqual(
            queue.choose(lambda entry: entry.query.negative is None).query.query_id,
            "q-normal",
        )
        self.assertEqual(
            queue.choose(lambda entry: entry.query.negative is None).query.query_id,
            "q-later",
        )
        self.assertEqual(
            queue.choose(lambda entry: entry.query.negative is None).query.query_id,
            "q-normal",
        )

    def test_a_queue_with_only_ineligible_entries_chooses_nothing(self):
        queue = SentQueryQueue()
        queue.record(replace(query("q-negative"), negative="rrf_k_zero"))
        self.assertIsNone(queue.choose(lambda entry: entry.query.negative is None))
        self.assertEqual(queue.stats()["size"], 1)

    def test_stats_track_recorded_repeats_and_evictions(self):
        queue = SentQueryQueue(max_size=1)
        queue.record(query("q-a"))
        queue.record(query("q-a"))
        queue.record(query("q-b"))
        self.assertEqual(
            queue.stats(),
            {"size": 1, "recorded": 2, "unique": 1, "repeats": 1, "evictions": 1},
        )


if __name__ == "__main__":
    unittest.main()
