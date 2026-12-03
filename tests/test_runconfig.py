"""Unit tests for the run-config file: parsing, validation and unknown-key refusal."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from support import PROJECT_ROOT

from vdbsmith.runconfig import RunConfig

OUTPUT_ROOT = PROJECT_ROOT / "output" / "test-runs" / "runconfig"


class RunConfigParsingTests(unittest.TestCase):
    def test_every_setting_is_optional(self):
        config = RunConfig.from_dict({})
        self.assertIsNone(config.phase)
        self.assertIsNone(config.mutate_rate)
        self.assertIsNone(config.queue_size)
        self.assertIsNone(config.send)

    def test_a_full_object_round_trips(self):
        config = RunConfig.from_dict(
            {
                "config": "milvus_config_m1.json",
                "phase": "random",
                "count": 200,
                "seed": 2026,
                "profile": True,
                "send": True,
                "scheduling": False,
                "feature_probes": True,
                "stateful_ops": 20,
                "stateful_queries": 1,
                "stateful_workers": 2,
                "stateful_conflict_every": 5,
                "state_config": "qdrant_config.state.json",
                "quiet": True,
                "mutate_rate": 0.4,
                "queue_size": 512,
                "scalar_query_rate": 0.3,
                "query_agg_rate": 0.5,
                "expr_param_rate": 0.5,
                "search_agg_rate": 0.25,
                "analyzer_rate": 0.4,
                "fts_rate": 0.6,
                "negative_rate": 0.7,
                "selectivity_rate": 0.8,
                "text_match_rate": 0.9,
                "scalar_fields": {"year": "int"},
                "output_fields": ["year"],
                "output_dir": "output/run",
            }
        )
        self.assertEqual(config.phase, "random")
        self.assertEqual(config.count, 200)
        self.assertTrue(config.send)
        self.assertFalse(config.scheduling)
        self.assertTrue(config.feature_probes)
        self.assertEqual(config.stateful_ops, 20)
        self.assertEqual(config.stateful_queries, 1)
        self.assertEqual(config.stateful_workers, 2)
        self.assertEqual(config.stateful_conflict_every, 5)
        self.assertEqual(config.state_config, "qdrant_config.state.json")
        self.assertTrue(config.quiet)
        self.assertEqual(config.mutate_rate, 0.4)
        self.assertEqual(config.queue_size, 512)
        self.assertEqual(config.expr_param_rate, 0.5)
        self.assertEqual(config.search_agg_rate, 0.25)
        self.assertEqual(config.analyzer_rate, 0.4)
        self.assertEqual(config.fts_rate, 0.6)
        self.assertEqual(config.negative_rate, 0.7)
        self.assertEqual(config.selectivity_rate, 0.8)
        self.assertEqual(config.text_match_rate, 0.9)
        self.assertEqual(config.scalar_fields, {"year": "int"})

    def test_unknown_keys_are_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "unknown run-config key.*oracleRate"):
            RunConfig.from_dict({"oracleRate": 0.5})

    def test_out_of_range_rates_are_refused(self):
        with self.assertRaisesRegex(ValueError, "mutate_rate must be within"):
            RunConfig.from_dict({"mutate_rate": 2})
        with self.assertRaisesRegex(ValueError, "query_agg_rate must be within"):
            RunConfig.from_dict({"query_agg_rate": -0.1})
        with self.assertRaisesRegex(ValueError, "search_agg_rate must be within"):
            RunConfig.from_dict({"search_agg_rate": 1.5})
        with self.assertRaisesRegex(ValueError, "analyzer_rate must be within"):
            RunConfig.from_dict({"analyzer_rate": 1.5})
        with self.assertRaisesRegex(ValueError, "fts_rate must be within"):
            RunConfig.from_dict({"fts_rate": -0.1})
        with self.assertRaisesRegex(ValueError, "negative_rate must be within"):
            RunConfig.from_dict({"negative_rate": 1.5})
        with self.assertRaisesRegex(ValueError, "selectivity_rate must be within"):
            RunConfig.from_dict({"selectivity_rate": -0.1})
        with self.assertRaisesRegex(ValueError, "text_match_rate must be within"):
            RunConfig.from_dict({"text_match_rate": 1.5})

    def test_types_are_checked(self):
        with self.assertRaisesRegex(ValueError, "count must be an integer"):
            RunConfig.from_dict({"count": "10"})
        with self.assertRaisesRegex(ValueError, "send must be true or false"):
            RunConfig.from_dict({"send": "yes"})
        with self.assertRaisesRegex(ValueError, "phase must be one of"):
            RunConfig.from_dict({"phase": "fast"})
        with self.assertRaisesRegex(ValueError, "dimension must be positive"):
            RunConfig.from_dict({"dimension": 0})
        with self.assertRaisesRegex(ValueError, "scalar_fields must be an object"):
            RunConfig.from_dict({"scalar_fields": ["year"]})
        with self.assertRaisesRegex(ValueError, "queue_size must be non-negative"):
            RunConfig.from_dict({"queue_size": -1})

    def test_a_file_may_carry_a_utf8_bom(self):
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, OUTPUT_ROOT, True)
        path = OUTPUT_ROOT / "run.json"
        path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"count": 3}).encode())
        self.assertEqual(RunConfig.from_file(path).count, 3)

    def test_a_missing_file_is_a_named_error(self):
        with self.assertRaisesRegex(ValueError, "cannot read"):
            RunConfig.from_file("does-not-exist.json")


if __name__ == "__main__":
    unittest.main()
