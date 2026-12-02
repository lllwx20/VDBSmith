"""Qdrant's scene is a distinct shape from Milvus's: no load/flush, payload indexes instead of a
vector index, and a reduced set of supported schema variants."""

from __future__ import annotations

import argparse
import unittest

from vdbsmith.qdrant_scene import DEFAULT_QDRANT_CONNECTION, build_dataset
from vdbsmith.qdrant_setup import QdrantSetupConfig


def args(**overrides) -> argparse.Namespace:
    values = {
        "config": None,
        "schema_variant": "dense_text",
        "seed": 7,
        "scene_rows": 20,
        "scene_batch": 5,
        "scene_prefix": "vdbsmith_s_",
        "scene_keep": False,
        "scene_sweep": False,
        "scene_flush_batches": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class QdrantSceneDatasetTests(unittest.TestCase):
    def test_the_default_milvus_variant_maps_to_qdrant_dense(self):
        document = build_dataset(args(), dict(DEFAULT_QDRANT_CONNECTION))
        setup = QdrantSetupConfig.from_dict(document)
        self.assertEqual(setup.collection, "vdbsmith_s_00000007")
        self.assertEqual(setup.row_count, 20)
        self.assertEqual(setup.batch_size, 5)
        self.assertEqual(setup.text_fields, ())
        self.assertEqual(len(setup.vector_fields), 2)
        self.assertTrue(setup.named_vectors)

    def test_a_distribution_variant_is_applied(self):
        document = build_dataset(args(schema_variant="high_card"), dict(DEFAULT_QDRANT_CONNECTION))
        setup = QdrantSetupConfig.from_dict(document)
        self.assertEqual(setup.distribution, "high_card")

    def test_a_config_file_keeps_its_vector_schema(self):
        document = build_dataset(
            args(config="qdrant_config.example.json"), dict(DEFAULT_QDRANT_CONNECTION)
        )
        setup = QdrantSetupConfig.from_dict(document)
        self.assertEqual([vector.name for vector in setup.vector_fields], ["embedding", "image_dense"])
        self.assertEqual(setup.collection, "vdbsmith_s_00000007")

    def test_an_unsupported_qdrant_variant_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unsupported Qdrant schema variant"):
            build_dataset(args(schema_variant="json_array"), dict(DEFAULT_QDRANT_CONNECTION))


if __name__ == "__main__":
    unittest.main()
