"""Unit tests for the deterministic schema/data matrix distributions."""

from __future__ import annotations

import unittest

from vdbsmith.schema_matrix import VARIANTS, build_rows


class SchemaMatrixRowsTests(unittest.TestCase):
    def test_empty_and_one(self):
        self.assertEqual(build_rows(VARIANTS["empty"]), [])
        rows = build_rows(VARIANTS["one"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], 0)

    def test_ties_share_vector_and_scalars(self):
        rows = build_rows(VARIANTS["ties"])
        self.assertEqual(len(rows), 1200)
        self.assertEqual(len({tuple(row["embedding"]) for row in rows}), 1)
        self.assertEqual(len({(row["doc_id"], row["price"], row["category"]) for row in rows}), 1)
        self.assertEqual(len({row["id"] for row in rows}), 1200)

    def test_high_cardinality_is_unique_and_multi_segment_uses_it(self):
        rows = build_rows(VARIANTS["high_card"])
        self.assertEqual(len({(row["doc_id"], row["price"], row["category"]) for row in rows}), 1200)
        multi = build_rows(VARIANTS["multi_segment"])
        self.assertEqual(len(multi), 1200)
        self.assertEqual([row["id"] for row in multi], [row["id"] for row in rows])


    def test_nulls_are_half_null_and_high_card_has_no_nulls(self):
        nulls = build_rows(VARIANTS["nulls"])
        self.assertEqual(sum(row["nullable_price"] is None for row in nulls), 600)
        high = build_rows(VARIANTS["high_card"])
        self.assertTrue(all(row["nullable_price"] is not None for row in high))


if __name__ == "__main__":
    unittest.main()
