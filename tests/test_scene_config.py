"""A scene run is declared in one file, like every other run.

The scene block carries the settings that only a scene has -- schema variant, seeding shape,
collection prefix -- so the command line stays a single flag and the workload is reproducible from
the file alone.
"""

from __future__ import annotations

import argparse
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vdbsmith.cli import apply_scene_config
from vdbsmith.runconfig import RunConfig


def scene_args(**overrides) -> argparse.Namespace:
    values = {
        "schema_variant": "dense_text",
        "scene_rows": None,
        "scene_batch": None,
        "scene_prefix": "vdbsmith_s_",
        "scene_keep": False,
        "scene_sweep": False,
        "scene_flush_batches": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class SceneConfigTest(unittest.TestCase):
    def test_the_scene_block_is_read_from_the_run_config(self) -> None:
        config = RunConfig.from_dict(
            {
                "config": "milvus_config_vdbsmith.json",
                "count": 20,
                "scene": {"schema_variant": "json_array", "rows": 40, "batch": 20},
            }
        )
        args = scene_args()
        changed = apply_scene_config(args, config)
        self.assertEqual(args.schema_variant, "json_array")
        self.assertEqual(args.scene_rows, 40)
        self.assertEqual(args.scene_batch, 20)
        self.assertEqual(args.scene_prefix, "vdbsmith_s_")
        self.assertEqual(changed["schema_variant"], "json_array")

    def test_an_explicit_flag_wins_over_the_file(self) -> None:
        config = RunConfig.from_dict({"scene": {"rows": 40}})
        args = scene_args(scene_rows=7)
        apply_scene_config(args, config)
        self.assertEqual(args.scene_rows, 7)

    def test_a_scene_config_without_the_block_changes_nothing(self) -> None:
        config = RunConfig.from_dict({"count": 5})
        args = scene_args()
        self.assertEqual(apply_scene_config(args, config), {})
        self.assertIsNone(args.scene_rows)

    def test_an_unknown_scene_key_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            RunConfig.from_dict({"scene": {"row_count": 10}})

    def test_the_shipped_scene_config_loads(self) -> None:
        path = Path("run_config.scene.json")
        if not path.exists():
            self.skipTest("run_config.scene.json is not present")
        config = RunConfig.from_file(str(path))
        self.assertIsNotNone(config.scene)
        self.assertEqual(config.scene["schema_variant"], "dense_text")
        args = scene_args(schema_variant="random")
        changed = apply_scene_config(args, config)
        # An explicit variant is kept; the seeding shape still comes from the file.
        self.assertEqual(args.schema_variant, "random")
        self.assertNotIn("schema_variant", changed)
        self.assertEqual(args.scene_rows, 100)


if __name__ == "__main__":
    unittest.main()
