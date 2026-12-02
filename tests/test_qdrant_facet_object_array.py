"""Qdrant object-array facet keys (``items[].kind``)."""

from __future__ import annotations

import unittest

from vdbsmith.adapters.qdrant import QDRANT_VOCABULARY, QdrantAdapter
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import FacetRequest, Phase, QueryKind, QuerySpec
from vdbsmith.oracles import Observation, check_facet_response
from vdbsmith.qdrant_setup import QdrantProfiler, QdrantSetupConfig
from vdbsmith.state import ColumnProfile, StateProfile


class ObjectArrayProfile:
    @staticmethod
    def config() -> QdrantSetupConfig:
        return QdrantSetupConfig.from_dict(
            {
                "connection": {"uri": "http://127.0.0.1:6333"},
                "dataset": {
                    "collection": "objarray",
                    "primary_field": "id",
                    "vector_fields": [{"name": "embedding", "dimension": 4}],
                    "scalar_fields": {"doc_id": "int"},
                    "object_array_fields": {"items": {"kind": "string", "n": "int"}},
                    "row_count": 2,
                    "batch_size": 1,
                    "seed": 1,
                },
            }
        )


class ObjectArrayConfigTests(unittest.TestCase):
    def test_object_array_config_is_kept(self):
        config = ObjectArrayProfile.config()
        self.assertEqual(config.object_array_fields, {"items": {"kind": "string", "n": "int"}})


class ObjectArrayProfilerTests(unittest.TestCase):
    def test_object_array_paths_are_element_multisets(self):
        from test_qdrant_setup import FakeClient

        config = ObjectArrayProfile.config()
        profiler = QdrantProfiler(config)
        profiler.client = FakeClient(
            {
                ("POST", "/collections/objarray/points/count"): {"result": {"count": 2}},
                ("POST", "/collections/objarray/points/scroll"): {
                    "result": {
                        "points": [
                            {"id": 0, "payload": {"items": [
                                {"kind": "a", "n": 1}, {"kind": "b", "n": 2}
                            ]}},
                            {"id": 1, "payload": {"items": [
                                {"kind": "a", "n": 3}
                            ]}},
                        ],
                        "next_page_offset": None,
                    }
                },
            }
        )
        _, columns = profiler.profile()
        self.assertTrue(columns["items[].kind"].array)
        self.assertEqual(columns["items[].kind"].counts, {"a": 2, "b": 1})
        self.assertEqual(columns["items[].n"].counts, {1: 1, 2: 1, 3: 1})


def state() -> StateProfile:
    return StateProfile(
        collection="demo",
        vector_fields={"embedding": 4},
        metric="COSINE",
        scalar_fields={"doc_id": "int"},
        object_array_paths={"items[].kind": "string", "items[].n": "int"},
        row_count=4,
        columns={
            "items[].kind": ColumnProfile(
                field="items[].kind", values=("a", "b"), sampled=4,
                counts={"a": 6, "b": 2}, array=True,
            ),
        },
    )


class ObjectArrayFacetTests(unittest.TestCase):
    def test_generator_draws_object_array_facet_keys(self):
        generator = QueryGenerator(
            state(),
            seed=11,
            vocabulary=QDRANT_VOCABULARY,
            facet_rate=1.0,
            facet_filter_rate=0.0,
            scalar_query_rate=0.0,
        )
        queries = list(generator.generate(40, Phase.RANDOM))
        fields = {query.facet.field for query in queries if query.facet}
        self.assertTrue(fields & {"items[].kind", "items[].n"})
        for query in queries:
            if query.facet and query.facet.field.startswith("items[]"):
                self.assertIsNone(query.filter)
                QdrantAdapter().serialize(query)

    def test_object_array_facet_counts_are_exact(self):
        query = QuerySpec(
            query_id="q-obj-facet",
            kind=QueryKind.FACET,
            phase=Phase.RANDOM,
            collection="demo",
            vector_field="",
            vector=[],
            limit=10,
            metric="",
            facet=FacetRequest("items[].kind"),
        )
        obs = Observation(
            query=query,
            vocabulary=QDRANT_VOCABULARY,
            collection_rows=4,
            columns=state().columns,
            payload={"result": {"hits": [
                {"value": "a", "count": 6},
                {"value": "b", "count": 2},
            ]}},
        )
        self.assertEqual(check_facet_response(obs), [])


if __name__ == "__main__":
    unittest.main()
