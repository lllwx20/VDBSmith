"""Qdrant BM25 full-text search wire format."""

from __future__ import annotations

import unittest

from vdbsmith.adapters.qdrant import QDRANT_VOCABULARY, QdrantAdapter
from vdbsmith.models import Phase, QueryKind, QuerySpec


def fts_query(**overrides) -> QuerySpec:
    values = {
        "query_id": "q-fts",
        "kind": QueryKind.FTS,
        "phase": Phase.RANDOM,
        "collection": "demo",
        "vector_field": "",
        "vector": [],
        "limit": 10,
        "metric": "BM25",
        "text": "time travel",
        "text_field": "title",
        "output_fields": ("id", "doc_id"),
    }
    values.update(overrides)
    return QuerySpec(**values)


class QdrantFtsTests(unittest.TestCase):
    def test_the_vocabulary_declares_bm25_on_the_payload_field(self) -> None:
        spec = QDRANT_VOCABULARY.full_text_search
        self.assertIsNotNone(spec)
        self.assertTrue(spec.source_is_field)
        self.assertFalse(QDRANT_VOCABULARY.supports_text_match)
        self.assertTrue(QDRANT_VOCABULARY.similarity("BM25"))
        self.assertIn(QueryKind.FTS, QDRANT_VOCABULARY.supported_kinds)

    def test_serialize_uses_a_text_query_and_using_field(self) -> None:
        request = QdrantAdapter().serialize(fts_query())
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.path, "/collections/demo/points/query")
        self.assertEqual(request.body["query"], {"text": "time travel"})
        self.assertEqual(request.body["using"], "title")
        self.assertEqual(request.body["limit"], 10)
        self.assertEqual(request.body["with_payload"], ["id", "doc_id"])

    def test_offset_and_filter_are_carried(self) -> None:
        from vdbsmith.models import Filter

        request = QdrantAdapter().serialize(
            fts_query(offset=2, filter=Filter("doc_id", "gt", 3))
        )
        self.assertEqual(request.body["offset"], 2)
        self.assertEqual(
            request.body["filter"], {"must": [{"key": "doc_id", "range": {"gt": 3}}]}
        )


if __name__ == "__main__":
    unittest.main()
