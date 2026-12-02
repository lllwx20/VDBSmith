"""Baseline invariants for coverage-signal ingestion and corpus scheduling."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from support import make_state

from vdbsmith.feedback import (
    CoverageSignal,
    JsonlCoverageCollector,
    SeedCorpus,
    query_features,
)
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import Filter, Phase, QueryKind, QuerySpec


def spec(**overrides) -> QuerySpec:
    values = {
        "query_id": "q-1",
        "kind": QueryKind.VECTOR,
        "phase": Phase.VALID,
        "collection": "demo",
        "vector_field": "embedding",
        "vector": [0.1],
        "limit": 5,
        "metric": "COSINE",
    }
    values.update(overrides)
    return QuerySpec(**values)


class CoverageSignalTests(unittest.TestCase):
    def test_defaults_are_empty_frozensets(self):
        signal = CoverageSignal()
        self.assertEqual(signal.edges, frozenset())
        self.assertEqual(signal.features, frozenset())

    def test_is_frozen(self):
        signal = CoverageSignal()
        with self.assertRaises(Exception):
            signal.edges = frozenset({"a"})  # type: ignore[misc]

    def test_set_operations_drive_novelty(self):
        seen = frozenset({"module:a"})
        self.assertFalse(CoverageSignal(edges=frozenset({"module:a"})).edges - seen)
        self.assertTrue(CoverageSignal(edges=frozenset({"module:b"})).edges - seen)


class SeedCorpusTests(unittest.TestCase):
    def test_empty_corpus_has_no_seed(self):
        self.assertIsNone(SeedCorpus().choose(0))

    def test_first_signal_is_always_novel(self):
        corpus = SeedCorpus()
        self.assertTrue(corpus.consider(spec(), CoverageSignal(features=frozenset({"phase:valid"}))))
        self.assertEqual(len(corpus.seeds), 1)

    def test_repeated_identical_signal_is_not_retained(self):
        corpus = SeedCorpus()
        signal = CoverageSignal(edges=frozenset({"module:a"}), features=frozenset({"phase:valid"}))
        self.assertTrue(corpus.consider(spec(), signal))
        self.assertFalse(corpus.consider(spec(), signal))
        self.assertEqual(len(corpus.seeds), 1)

    def test_one_new_feature_is_enough_to_retain(self):
        corpus = SeedCorpus()
        corpus.consider(spec(), CoverageSignal(edges=frozenset({"module:a"})))
        self.assertTrue(corpus.consider(spec(), CoverageSignal(edges=frozenset({"module:a", "module:b"}))))
        self.assertEqual(len(corpus.seeds), 2)

    def test_seen_sets_accumulate(self):
        corpus = SeedCorpus()
        corpus.consider(spec(), CoverageSignal(edges=frozenset({"module:a"}), features=frozenset({"f:1"})))
        self.assertEqual(corpus.seen_edges, {"module:a"})
        self.assertEqual(corpus.seen_features, {"f:1"})

    def test_choose_rotates_and_wraps(self):
        corpus = SeedCorpus()
        first = spec(query_id="q-a")
        second = spec(query_id="q-b")
        corpus.consider(first, CoverageSignal(edges=frozenset({"module:a"})))
        corpus.consider(second, CoverageSignal(edges=frozenset({"module:b"})))
        self.assertEqual(corpus.choose(0).query.query_id, "q-a")
        self.assertEqual(corpus.choose(1).query.query_id, "q-b")
        self.assertEqual(corpus.choose(2).query.query_id, "q-a")
        self.assertEqual(corpus.choose(7).query.query_id, "q-b")

    def test_known_limit_duplicate_query_ids_are_retained_separately(self):
        # Guard-rail: consider() keys novelty on signals only, so the same query can be
        # stored as several seeds. A later step is expected to add id/structure dedup.
        corpus = SeedCorpus()
        corpus.consider(spec(query_id="q-same"), CoverageSignal(edges=frozenset({"module:a"})))
        corpus.consider(spec(query_id="q-same"), CoverageSignal(edges=frozenset({"module:b"})))
        self.assertEqual([seed.query.query_id for seed in corpus.seeds], ["q-same", "q-same"])


class JsonlCoverageCollectorTests(unittest.TestCase):
    """Fixtures are written next to this module: the sandbox denies writes in fresh temp dirs."""

    def setUp(self):
        self.path = Path(__file__).resolve().parent / "_coverage_fixture.jsonl"

    def tearDown(self):
        self.path.unlink(missing_ok=True)

    def _write(self, lines: list[str]) -> Path:
        self.path.write_text("\n".join(lines), encoding="utf-8")
        return self.path

    def test_missing_file_returns_empty_mapping(self):
        self.assertFalse(self.path.exists())
        self.assertEqual(JsonlCoverageCollector(self.path).load(), {})

    def test_reads_query_id_to_edges(self):
        path = self._write(
            [
                json.dumps({"query_id": "q-1", "edges": ["module:a", "module:b"]}),
                "",
                json.dumps({"query_id": "q-2", "edges": []}),
            ]
        )
        signals = JsonlCoverageCollector(path).load()
        self.assertEqual(set(signals), {"q-1", "q-2"})
        self.assertEqual(signals["q-1"].edges, frozenset({"module:a", "module:b"}))
        self.assertEqual(signals["q-2"].edges, frozenset())
        self.assertEqual(signals["q-2"].features, frozenset())

    def test_later_record_overwrites_earlier_one(self):
        path = self._write(
            [
                json.dumps({"query_id": "q-1", "edges": ["old"]}),
                json.dumps({"query_id": "q-1", "edges": ["new"]}),
            ]
        )
        signals = JsonlCoverageCollector(path).load()
        self.assertEqual(signals["q-1"].edges, frozenset({"new"}))

    def test_accepts_a_plain_string_path(self):
        # The CLI passes --coverage-file straight through as a str.
        path = self._write([json.dumps({"query_id": "q-1", "edges": ["a"]})])
        self.assertEqual(set(JsonlCoverageCollector(str(path)).load()), {"q-1"})


class QueryFeatureTests(unittest.TestCase):
    def test_features_cover_kind_phase_metric_filter_and_limit_bucket(self):
        signal = query_features(spec(kind=QueryKind.FILTERED_VECTOR, phase=Phase.BOUNDARY, filter=Filter("year", "gt", 1), limit=5))
        self.assertEqual(
            signal.features,
            frozenset({"kind:filtered_vector", "phase:boundary", "metric:COSINE", "filter:gt", "limit_bucket:small"}),
        )

    def test_no_filter_feature(self):
        self.assertIn("filter:none", query_features(spec()).features)

    def test_limit_bucket_boundary_at_ten(self):
        small = query_features(spec(limit=10)).features
        large = query_features(spec(limit=11)).features
        self.assertIn("limit_bucket:small", small)
        self.assertIn("limit_bucket:large", large)

    def test_features_do_not_depend_on_vector_values(self):
        # The vector is intentionally absent from the feature set; queries that differ only
        # in vector values are indistinguishable to the scheduler today.
        first = query_features(spec(vector=[0.1, 0.2])).features
        second = query_features(spec(vector=[9.9, -9.9])).features
        self.assertEqual(first, second)

    def test_features_are_bounded_for_a_fixed_state(self):
        generator = QueryGenerator(make_state(), 3)
        seen = set()
        for query in generator.generate(300, Phase.BOUNDARY):
            seen |= query_features(query).features
        self.assertLessEqual(len(seen), 20, f"feature space unexpectedly large: {sorted(seen)}")


if __name__ == "__main__":
    unittest.main()
