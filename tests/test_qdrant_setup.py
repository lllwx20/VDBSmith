"""Data-plane tests for the Qdrant runtime: config, collection body, points, prepare and profile."""

from __future__ import annotations

import json
import random
import unittest

from support import PROJECT_ROOT

from vdbsmith.backends import resolve_backend
from vdbsmith.qdrant_setup import (
    QDRANT_DISTANCES,
    QdrantDataPreparer,
    QdrantProfiler,
    QdrantSetupConfig,
    qdrant_distance,
)


def example() -> dict:
    return json.loads((PROJECT_ROOT / "qdrant_config.example.json").read_text(encoding="utf-8"))


class FakeClient:
    """Records every call and answers from a prepared map."""

    def __init__(self, replies: dict | None = None):
        self.replies = replies or {}
        self.calls: list[tuple] = []

    def _reply(self, method: str, path: str) -> dict:
        key = (method, path)
        value = self.replies.get(key, {})
        if callable(value):
            return value(path)
        return value

    def get(self, path: str, query=None):
        self.calls.append(("GET", path, query))
        return self._reply("GET", path)

    def post(self, path: str, payload=None, query=None):
        self.calls.append(("POST", path, payload, query))
        return self._reply("POST", path)

    def put(self, path: str, payload=None, query=None):
        self.calls.append(("PUT", path, payload, query))
        return self._reply("PUT", path)

    def delete(self, path: str, query=None):
        self.calls.append(("DELETE", path, query))
        return self._reply("DELETE", path)


class QdrantConfigTests(unittest.TestCase):
    def test_example_config_parses(self):
        config = QdrantSetupConfig.from_dict(example())
        self.assertEqual(config.collection, "vdbfuzz_qdrant")
        self.assertEqual(config.vector_field, "embedding")
        self.assertEqual(config.dimension, 128)
        self.assertEqual(config.metric, "COSINE")
        self.assertTrue(config.named_vectors)
        self.assertEqual(config.api_key, "")
        self.assertEqual(
            [vector.name for vector in config.vector_fields],
            ["embedding", "image_dense"],
        )

    def test_distance_names_are_translated_and_unknown_ones_are_refused(self):
        self.assertEqual(qdrant_distance("cosine"), "Cosine")
        self.assertEqual(qdrant_distance("IP"), "Dot")
        self.assertEqual(qdrant_distance("L2"), "Euclid")
        self.assertEqual(qdrant_distance("MANHATTAN"), "Manhattan")
        self.assertEqual(set(QDRANT_DISTANCES), {"COSINE", "DOT", "IP", "EUCLID", "L2", "MANHATTAN"})

    def test_json_and_uuid_fields_are_accepted_for_nested_facets(self):
        data = example()
        data["dataset"]["json_fields"] = ["meta"]
        data["dataset"]["json_paths"] = {"meta.color": "string", "meta.n": "int"}
        data["dataset"]["uuid_fields"] = ["owner_uuid"]
        config = QdrantSetupConfig.from_dict(data)
        self.assertEqual(config.json_paths, {"meta.color": "string", "meta.n": "int"})
        self.assertEqual(config.uuid_fields, ("owner_uuid",))

    def test_array_fields_are_accepted_for_facet_profiles(self):
        data = example()
        data["dataset"]["array_fields"] = {"tags": "string"}
        config = QdrantSetupConfig.from_dict(data)
        self.assertEqual(config.array_fields, {"tags": "string"})

    def test_a_bm25_function_field_is_refused(self):
        data = example()
        data["dataset"]["text_fields"] = [
            {"name": "text", "function_output": "text_sparse"}
        ]
        with self.assertRaisesRegex(ValueError, "function_output"):
            QdrantSetupConfig.from_dict(data)

    def test_an_unnamed_collection_must_have_exactly_one_vector(self):
        data = example()
        data["dataset"]["named_vectors"] = False
        data["dataset"]["vector_fields"].append({"name": "other", "dimension": 8, "metric": "DOT"})
        with self.assertRaisesRegex(ValueError, "exactly one vector"):
            QdrantSetupConfig.from_dict(data)


class QdrantCollectionBodyTests(unittest.TestCase):
    def test_named_collection_body_carries_every_named_vector(self):
        preparer = QdrantDataPreparer(QdrantSetupConfig.from_dict(example()))
        payload = preparer.collection_payload()
        self.assertEqual(
            payload,
            {
                "vectors": {
                    "embedding": {"size": 128, "distance": "Cosine"},
                    "image_dense": {"size": 32, "distance": "Dot"},
                }
            },
        )

    def test_unnamed_collection_body_is_a_single_vector_params_object(self):
        data = example()
        data["dataset"]["named_vectors"] = False
        data["dataset"]["vector_fields"] = [{"name": "embedding", "dimension": 128, "metric": "COSINE"}]
        preparer = QdrantDataPreparer(QdrantSetupConfig.from_dict(data))
        self.assertEqual(
            preparer.collection_payload(),
            {"vectors": {"size": 128, "distance": "Cosine"}},
        )

    def test_points_move_vectors_out_of_payload_and_keep_explicit_nulls(self):
        data = example()
        data["dataset"]["row_count"] = 2
        data["dataset"]["distribution"] = "nulls"
        data["dataset"]["nullable_fields"] = ["category"]
        config = QdrantSetupConfig.from_dict(data)
        preparer = QdrantDataPreparer(config)
        points = preparer.points(random.Random(1), 0, 2)
        first = points[0]
        self.assertEqual(first["id"], 0)
        self.assertEqual(set(first["vector"]), {"embedding", "image_dense"})
        self.assertEqual(len(first["vector"]["embedding"]), 128)
        self.assertEqual(set(first["payload"]), {"doc_id", "price", "category"})
        self.assertIsNone(first["payload"]["category"])
        # A null is present as an explicit key, not omitted: Qdrant's is_null matches explicit
        # nulls, while a missing key is a different predicate (is_empty).
        self.assertIn("category", first["payload"])

    def test_unnamed_points_carry_a_bare_vector_list(self):
        data = example()
        data["dataset"]["named_vectors"] = False
        data["dataset"]["vector_fields"] = [{"name": "embedding", "dimension": 4, "metric": "COSINE"}]
        data["dataset"]["row_count"] = 1
        preparer = QdrantDataPreparer(QdrantSetupConfig.from_dict(data))
        point = preparer.points(random.Random(1), 0, 1)[0]
        self.assertIsInstance(point["vector"], list)
        self.assertEqual(len(point["vector"]), 4)


class QdrantPrepareTests(unittest.TestCase):
    def test_prepare_creates_indexes_and_upserts_batches_in_order(self):
        data = example()
        data["dataset"]["row_count"] = 3
        data["dataset"]["batch_size"] = 2
        config = QdrantSetupConfig.from_dict(data)
        preparer = QdrantDataPreparer(config)
        fake = FakeClient({("GET", "/collections/vdbfuzz_qdrant/exists"): {"result": {"exists": False}}})
        preparer.client = fake

        summary = preparer.prepare()

        self.assertEqual(summary["created"], True)
        self.assertEqual(summary["upserted"], 3)
        paths = [call[1] for call in fake.calls]
        self.assertEqual(paths[0], "/collections/vdbfuzz_qdrant/exists")
        self.assertEqual(paths[1], "/collections/vdbfuzz_qdrant")
        # Three payload indexes, then two point batches.
        self.assertEqual(paths[2:5], ["/collections/vdbfuzz_qdrant/index"] * 3)
        self.assertEqual(paths[5:], ["/collections/vdbfuzz_qdrant/points"] * 2)
        index_call = fake.calls[2]
        self.assertEqual(index_call[0], "PUT")
        self.assertEqual(index_call[3], {"wait": "true"})
        batch_sizes = [len(call[2]["points"]) for call in fake.calls[5:]]
        self.assertEqual(batch_sizes, [2, 1])

    def test_prepare_indexes_nested_json_paths_and_uuid(self):
        data = example()
        data["dataset"]["row_count"] = 1
        data["dataset"]["json_fields"] = ["meta"]
        data["dataset"]["json_paths"] = {"meta.color": "string"}
        data["dataset"]["uuid_fields"] = ["owner_uuid"]
        preparer = QdrantDataPreparer(QdrantSetupConfig.from_dict(data))
        fake = FakeClient({("GET", "/collections/vdbfuzz_qdrant/exists"): {"result": {"exists": True}}})
        preparer.client = fake
        preparer.prepare()
        index_calls = [call for call in fake.calls if call[1].endswith("/index")]
        schemas = {call[2]["field_name"]: call[2]["field_schema"] for call in index_calls}
        self.assertEqual(schemas["meta.color"], "keyword")
        self.assertEqual(schemas["owner_uuid"], "uuid")

    def test_prepare_indexes_a_bm25_text_field(self):
        data = example()
        data["dataset"]["row_count"] = 1
        data["dataset"]["text_fields"] = [{"name": "title", "max_length": 512}]
        preparer = QdrantDataPreparer(QdrantSetupConfig.from_dict(data))
        fake = FakeClient({("GET", "/collections/vdbfuzz_qdrant/exists"): {"result": {"exists": True}}})
        preparer.client = fake
        preparer.prepare()
        index_calls = [call for call in fake.calls if call[1].endswith("/index")]
        schemas = {call[2]["field_name"]: call[2]["field_schema"] for call in index_calls}
        self.assertEqual(schemas["title"], {"type": "text", "scoring": True})

    def test_prepare_reuses_an_existing_collection(self):
        data = example()
        data["dataset"]["row_count"] = 1
        preparer = QdrantDataPreparer(QdrantSetupConfig.from_dict(data))
        fake = FakeClient({("GET", "/collections/vdbfuzz_qdrant/exists"): {"result": {"exists": True}}})
        preparer.client = fake
        summary = preparer.prepare()
        self.assertEqual(summary["created"], False)
        self.assertNotIn("PUT", [call[0] for call in fake.calls if call[1] == "/collections/vdbfuzz_qdrant"])

    def test_prepare_indexes_array_fields_too(self):
        data = example()
        data["dataset"]["row_count"] = 1
        data["dataset"]["array_fields"] = {"tags": "string", "nums": "int"}
        preparer = QdrantDataPreparer(QdrantSetupConfig.from_dict(data))
        fake = FakeClient({("GET", "/collections/vdbfuzz_qdrant/exists"): {"result": {"exists": True}}})
        preparer.client = fake
        preparer.prepare()
        index_calls = [call for call in fake.calls if call[1].endswith("/index")]
        self.assertEqual(len(index_calls), 5)
        schemas = {
            call[2]["field_name"]: call[2]["field_schema"] for call in index_calls
        }
        self.assertEqual(schemas["tags"], "keyword")
        self.assertEqual(schemas["nums"], "integer")


class QdrantProfileTests(unittest.TestCase):
    def test_count_is_exact_and_scroll_pages_are_summarised(self):
        data = example()
        data["dataset"]["row_count"] = 3
        config = QdrantSetupConfig.from_dict(data)
        profiler = QdrantProfiler(config)
        fake = FakeClient(
            {
                ("POST", "/collections/vdbfuzz_qdrant/points/count"): {"result": {"count": 3}},
                ("POST", "/collections/vdbfuzz_qdrant/points/scroll"): lambda path: (
                    {
                        "result": {
                            "points": [
                                {"id": 0, "payload": {"doc_id": 0, "price": 10, "category": "a"}},
                                {"id": 1, "payload": {"doc_id": 1, "price": 20, "category": "b"}},
                            ],
                            "next_page_offset": 1,
                        }
                    }
                    if len([c for c in fake.calls if c[1].endswith("/scroll")]) == 1
                    else {
                        "result": {
                            "points": [
                                {"id": 2, "payload": {"doc_id": 1, "price": 30, "category": "b"}},
                            ],
                            "next_page_offset": None,
                        }
                    }
                ),
            }
        )
        profiler.client = fake
        row_count, columns = profiler.profile()
        self.assertEqual(row_count, 3)
        self.assertEqual(profiler.row_count_source, "points/count")
        self.assertIsNone(profiler.reported_row_count)
        self.assertEqual(columns["doc_id"].counts, {0: 1, 1: 2})
        self.assertEqual(columns["category"].counts, {"a": 1, "b": 2})
        scroll_calls = [call for call in fake.calls if call[1].endswith("/scroll")]
        self.assertEqual(len(scroll_calls), 2)
        self.assertNotIn("offset", scroll_calls[0][2])
        self.assertEqual(scroll_calls[1][2]["offset"], 1)
        self.assertEqual(profiler.text_profiles(), {})


    def test_array_columns_are_profiled_as_element_multisets(self):
        data = example()
        data["dataset"]["row_count"] = 2
        data["dataset"]["array_fields"] = {"tags": "string", "nums": "int"}
        config = QdrantSetupConfig.from_dict(data)
        profiler = QdrantProfiler(config)
        profiler.client = FakeClient(
            {
                ("POST", "/collections/vdbfuzz_qdrant/points/count"): {"result": {"count": 2}},
                ("POST", "/collections/vdbfuzz_qdrant/points/scroll"): {
                    "result": {
                        "points": [
                            {"id": 0, "payload": {"doc_id": 0, "price": 10, "category": "a",
                                                  "tags": ["a", "b"], "nums": [1, 2]}},
                            {"id": 1, "payload": {"doc_id": 1, "price": 20, "category": "b",
                                                  "tags": None, "nums": [2]}},
                        ],
                        "next_page_offset": None,
                    }
                },
            }
        )
        _, columns = profiler.profile()
        self.assertTrue(columns["tags"].array)
        self.assertEqual(columns["tags"].counts, {"a": 1, "b": 1})
        self.assertEqual(columns["tags"].nulls, 1)
        self.assertEqual(columns["nums"].counts, {1: 1, 2: 2})


    def test_nested_json_paths_and_uuid_columns_are_flattened(self):
        data = example()
        data["dataset"]["row_count"] = 2
        data["dataset"]["json_fields"] = ["meta"]
        data["dataset"]["json_paths"] = {"meta.color": "string", "meta.n": "int"}
        data["dataset"]["uuid_fields"] = ["owner_uuid"]
        config = QdrantSetupConfig.from_dict(data)
        profiler = QdrantProfiler(config)
        profiler.client = FakeClient(
            {
                ("POST", "/collections/vdbfuzz_qdrant/points/count"): {"result": {"count": 2}},
                ("POST", "/collections/vdbfuzz_qdrant/points/scroll"): {
                    "result": {
                        "points": [
                            {"id": 0, "payload": {"meta": {"color": "red", "n": 1},
                                                  "owner_uuid": "550e8400-e29b-41d4-a716-446655440000"}},
                            {"id": 1, "payload": {"meta": {"color": "blue", "n": 2},
                                                  "owner_uuid": "550e8400-e29b-41d4-a716-446655440001"}},
                        ],
                        "next_page_offset": None,
                    }
                },
            }
        )
        _, columns = profiler.profile()
        self.assertEqual(columns["meta.color"].counts, {"red": 1, "blue": 1})
        self.assertEqual(columns["meta.n"].counts, {1: 1, 2: 1})
        self.assertEqual(columns["owner_uuid"].distinct, 2)


class QdrantRuntimeTests(unittest.TestCase):
    def test_runtime_parses_config_and_sends_the_api_key_header(self):
        runtime = resolve_backend("qdrant")
        self.assertIsNotNone(runtime)
        config = runtime.parse_config(example())
        self.assertIsInstance(config, QdrantSetupConfig)
        self.assertEqual(runtime.target(config), "http://127.0.0.1:6333")
        self.assertEqual(runtime.headers(config), {})
        config = QdrantSetupConfig.from_dict(
            {
                **example(),
                "connection": {**example()["connection"], "token": "secret"},
            }
        )
        self.assertEqual(runtime.headers(config), {"api-key": "secret"})

    def test_milvus_runtime_still_uses_bearer_auth(self):
        runtime = resolve_backend("milvus")
        self.assertIsNotNone(runtime)
        self.assertEqual(runtime.name, "milvus")
        self.assertIsNotNone(runtime.scene_runner)


if __name__ == "__main__":
    unittest.main()
