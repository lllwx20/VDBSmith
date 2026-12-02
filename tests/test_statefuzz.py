"""Unit tests for the state ledger (the live loop is exercised by scripts/state_fuzz.py)."""

from __future__ import annotations

import random
import unittest

from vdbsmith.statefuzz import (
    ReadSnapshot,
    StateLedger,
    StateRecord,
    check_mixed_reads,
    check_read_snapshots,
    record_matches,
)


class StateLedgerTests(unittest.TestCase):
    def test_rows_become_records_and_next_id(self):
        ledger = StateLedger.from_rows(
            [
                {"id": 2, "embedding": [0.1, 0.2], "doc_id": 1, "price": 10, "category": "a"},
                {"id": 5, "embedding": [0.3, 0.4], "doc_id": 2, "price": 20, "category": "b"},
            ]
        )
        self.assertEqual(ledger.alive_ids(), [2, 5])
        self.assertEqual(ledger.next_id, 6)
        self.assertEqual(ledger.records[2].category, "a")

    def test_add_remove_and_choose(self):
        ledger = StateLedger.from_rows(
            [{"id": 0, "embedding": [0.0], "doc_id": 0, "price": 0, "category": "a"}]
        )
        record = StateRecord(1, (0.5,), 2, 30, "b")
        ledger.add(record)
        self.assertEqual(ledger.next_id, 2)
        self.assertEqual(set(ledger.choose(random.Random(1), 2)), {0, 1})
        ledger.remove([0])
        self.assertEqual(ledger.alive_ids(), [1])
        self.assertEqual(set(ledger.choose(random.Random(1), 5)), {1})

    def test_record_payload_contains_only_wire_fields(self):
        payload = StateRecord(7, (0.1, 0.2), 1, 10, "x").payload()
        self.assertEqual(set(payload), {"id", "embedding", "doc_id", "price", "category"})

    def test_record_matches_every_field_and_tolerates_float_noise(self):
        record = StateRecord(7, (0.1, 0.2), 1, 10, "x")
        row = {
            "id": 7,
            "embedding": [0.1 + 1e-7, 0.2 - 1e-7],
            "doc_id": 1,
            "price": 10,
            "category": "x",
        }
        self.assertTrue(record_matches(record, row))
        row["price"] = 11
        self.assertFalse(record_matches(record, row))

    def test_read_snapshot_requires_only_writes_acked_before_the_read(self):
        initial = {1}
        acked = {2: 100}
        snapshots = [
            ReadSnapshot(start_ns=50, end_ns=60, ids=frozenset({1})),
            ReadSnapshot(start_ns=150, end_ns=160, ids=frozenset({1, 2})),
        ]
        self.assertEqual(check_read_snapshots(snapshots, initial, acked), [])

    def test_read_snapshot_missing_acked_id_is_a_violation(self):
        violations = check_read_snapshots(
            [ReadSnapshot(start_ns=200, end_ns=210, ids=frozenset({1}))],
            {1},
            {2: 100},
        )
        self.assertTrue(any("missed" in violation for violation in violations))

    def test_read_snapshot_phantom_and_backwards_count_are_violations(self):
        backwards = check_read_snapshots(
            [
                ReadSnapshot(start_ns=10, end_ns=15, ids=frozenset({1, 2})),
                ReadSnapshot(start_ns=20, end_ns=25, ids=frozenset({1})),
            ],
            {1},
            {2: 5},
        )
        self.assertTrue(any("backwards" in violation for violation in backwards))
        phantom = check_read_snapshots(
            [ReadSnapshot(start_ns=10, end_ns=15, ids=frozenset({1, 3}))],
            {1},
            {2: 5},
        )
        self.assertTrue(any("unacknowledged" in violation for violation in phantom))

    def test_mixed_read_accepts_before_or_after_an_overlapping_write(self):
        initial = {1: (1, 10, "a")}
        after = {**initial, 2: (2, 20, "b")}
        event = (100, 200)
        snapshots = [
            ReadSnapshot(start_ns=50, end_ns=150, ids=frozenset({1}), rows=initial),
            ReadSnapshot(start_ns=50, end_ns=150, ids=frozenset({1, 2}), rows=after),
        ]
        self.assertEqual(check_mixed_reads(snapshots, [initial, after], [event]), [])

    def test_mixed_read_before_a_completed_write_is_a_violation(self):
        initial = {1: (1, 10, "a")}
        after = {**initial, 2: (2, 20, "b")}
        violations = check_mixed_reads(
            [ReadSnapshot(start_ns=250, end_ns=300, ids=frozenset({1}), rows=initial)],
            [initial, after],
            [(100, 200)],
        )
        self.assertTrue(any("matched none" in violation for violation in violations))


if __name__ == "__main__":
    unittest.main()
