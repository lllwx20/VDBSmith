"""Baseline invariants for CLI wiring, configuration parsing and Milvus preparation."""

from __future__ import annotations

import codecs
import json
import random
import shutil
import unittest
from pathlib import Path

from support import PROJECT_ROOT, run_cli, run_cli_json, write_bytes

from vdbsmith.adapters import ADAPTERS
from vdbsmith.cli import _read_config_text
from vdbsmith.engine import FuzzEngine
from vdbsmith.generator import QueryGenerator
from vdbsmith.milvus_setup import MilvusDataPreparer, MilvusSetupConfig
from vdbsmith.models import Phase
from vdbsmith.runlog import SUMMARY_FILE
from vdbsmith.state import StateProfile

OUTPUT_ROOT = PROJECT_ROOT / "output" / "test-runs"


def cli_state_for_dimension(dimension: int) -> StateProfile:
    """The state the CLI builds from its defaults for an explicit --dimension."""
    return StateProfile(collection="demo", vector_fields={"embedding": dimension}, metric="COSINE")


def cli_state() -> StateProfile:
    """The state the CLI builds from its own defaults (--dimension defaults to 8)."""
    return cli_state_for_dimension(8)


def engine_run_sequence(state: StateProfile, seed: int, count: int, phase: Phase = Phase.VALID, vdb: str = "milvus") -> list[dict]:
    """Reproduce the CLI exactly: capabilities are negotiated, then run() drives generation.

    The scheduling RNG is seeded from ``--seed`` by the CLI, and it decides which corpus seed a
    mutation starts from, so it has to be seeded the same way here for the sequences to match.

    The CLI prints through ``json.dumps``, which turns tuples into lists, so the expected
    values go through the same round trip before comparison.
    """
    engine = FuzzEngine(
        QueryGenerator(state, seed), ADAPTERS[vdb](), scheduling_seed=seed
    )
    return [json.loads(json.dumps(outcome["query"])) for outcome in engine.run(count, phase)]


class CliDryRunTests(unittest.TestCase):
    def test_default_run_prints_json_outcomes_without_results(self):
        exit_code, payload, _ = run_cli_json(["--count", "3"])
        self.assertIsNone(exit_code)
        self.assertEqual(len(payload), 3)
        for outcome in payload:
            self.assertEqual(
            set(outcome),
            {
                "query",
                "request",
                "result",
                "adapter_error",
                "generation",
                "new_coverage_or_feature",
            },
        )
            self.assertIsNone(outcome["result"])

    def test_cli_query_sequence_matches_an_equivalent_engine_run(self):
        exit_code, payload, _ = run_cli_json(
            ["--vdb", "milvus", "--collection", "demo", "--dimension", "8", "--count", "5", "--seed", "7"]
        )
        self.assertIsNone(exit_code)
        self.assertEqual([outcome["query"] for outcome in payload], engine_run_sequence(cli_state(), 7, 5))

    def test_non_default_dimension_is_honoured(self):
        _, payload, _ = run_cli_json(["--dimension", "4", "--count", "2", "--seed", "7"])
        self.assertEqual([outcome["query"] for outcome in payload], engine_run_sequence(cli_state_for_dimension(4), 7, 2))
        self.assertTrue(all(len(outcome["query"]["vector"]) == 4 for outcome in payload))

    def test_phase_flag_is_propagated_to_every_outcome(self):
        _, payload, _ = run_cli_json(["--count", "12", "--seed", "3", "--phase", "invalid"])
        self.assertEqual([outcome["query"] for outcome in payload], engine_run_sequence(cli_state(), 3, 12, Phase.INVALID))
        self.assertTrue(all(outcome["query"]["phase"] == "invalid" for outcome in payload))
        # Scheduled queries may be mutated seeds, so the CLI is not expected to mirror the raw
        # generator domain; that domain is pinned in test_generator.PhaseTests.
        self.assertTrue({outcome["query"]["limit"] for outcome in payload} & {0, -1})

    def test_boundary_phase_reaches_beyond_the_valid_limit_domain(self):
        _, payload, _ = run_cli_json(["--count", "15", "--seed", "3", "--phase", "boundary"])
        self.assertTrue(all(outcome["query"]["phase"] == "boundary" for outcome in payload))
        self.assertTrue(any(outcome["query"]["limit"] > 20 for outcome in payload))

    def test_scalar_fields_enable_filtered_queries(self):
        _, payload, _ = run_cli_json(
            ["--count", "6", "--seed", "7", "--scalar-fields", '{"year":"int"}', "--output-fields", '["year"]']
        )
        self.assertTrue(any(outcome["query"]["filter"] is not None for outcome in payload))
        self.assertTrue(all(outcome["query"]["output_fields"] == ["year"] for outcome in payload))

    def test_search_params_are_forwarded_to_the_request_body(self):
        _, payload, _ = run_cli_json(["--count", "2", "--search-params", '{"ef":64}'])
        # Milvus carries them inside searchParams, next to the metric type.
        self.assertTrue(
            all(
                outcome["request"]["body"]["searchParams"]["params"] == {"ef": 64}
                for outcome in payload
            )
        )


class CliArgumentValidationTests(unittest.TestCase):
    def test_send_without_target_is_a_usage_error(self):
        exit_code, _, stderr = run_cli(["--send", "--count", "1"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--target", stderr)

    def test_config_requires_the_milvus_backend(self):
        # The config path is Milvus-only: any other backend is refused before the adapter is built,
        # which works even for a name that is not registered at all.
        exit_code, _, stderr = run_cli(["--config", "milvus_config.example.json", "--vdb", "not-milvus"])
        self.assertEqual(exit_code, 2)
        self.assertIn("milvus", stderr)

    def test_unknown_backend_is_a_usage_error(self):
        exit_code, _, _ = run_cli(["--vdb", "not-a-vdb"])
        self.assertEqual(exit_code, 2)

    def test_invalid_phase_is_a_usage_error(self):
        exit_code, _, _ = run_cli(["--phase", "nope"])
        self.assertEqual(exit_code, 2)

    def test_a_family_rate_outside_zero_to_one_is_a_usage_error(self):
        exit_code, _, stderr = run_cli(["--search-agg-rate", "2"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--search-agg-rate", stderr)


class MilvusSetupConfigTests(unittest.TestCase):
    def _example(self) -> dict:
        return json.loads((PROJECT_ROOT / "milvus_config.example.json").read_text(encoding="utf-8"))

    def test_example_config_parses_and_validates(self):
        config = MilvusSetupConfig.from_dict(self._example())
        self.assertEqual(config.collection, "vdbfuzz_demo")
        self.assertEqual(config.vector_field, "embedding")
        self.assertEqual(config.dimension, 128)
        self.assertEqual(config.primary_field, "id")
        self.assertEqual(config.metric, "COSINE")
        self.assertEqual(config.scalar_fields, {"year": "int", "category": "string", "active": "bool"})
        self.assertEqual(config.uri, "http://localhost:19530")

    def test_metric_is_upper_cased(self):
        data = self._example()
        data["dataset"]["metric"] = "l2"
        self.assertEqual(MilvusSetupConfig.from_dict(data).metric, "L2")

    def test_missing_uri_is_rejected(self):
        data = self._example()
        data["connection"]["uri"] = ""
        with self.assertRaisesRegex(ValueError, "connection.uri"):
            MilvusSetupConfig.from_dict(data)

    def test_missing_collection_is_rejected(self):
        data = self._example()
        data["dataset"]["collection"] = ""
        with self.assertRaisesRegex(ValueError, "dataset.collection"):
            MilvusSetupConfig.from_dict(data)

    def test_non_positive_dimension_is_rejected(self):
        data = self._example()
        data["dataset"]["dimension"] = 0
        with self.assertRaisesRegex(ValueError, "dimension"):
            MilvusSetupConfig.from_dict(data)

    def test_unsupported_scalar_type_is_rejected(self):
        data = self._example()
        data["dataset"]["scalar_fields"]["year"] = "float"
        with self.assertRaisesRegex(ValueError, "unsupported scalar type"):
            MilvusSetupConfig.from_dict(data)

    def test_distribution_and_nullable_fields_parse(self):
        data = self._example()
        data["dataset"]["distribution"] = "nulls"
        data["dataset"]["nullable_fields"] = ["year"]
        config = MilvusSetupConfig.from_dict(data)
        self.assertEqual(config.distribution, "nulls")
        self.assertEqual(config.nullable_fields, ("year",))

    def test_unknown_distribution_is_rejected(self):
        data = self._example()
        data["dataset"]["distribution"] = "not_a_distribution"
        with self.assertRaisesRegex(ValueError, "distribution"):
            MilvusSetupConfig.from_dict(data)

    def test_json_and_array_fields_parse(self):
        data = self._example()
        data["dataset"]["json_fields"] = ["meta"]
        data["dataset"]["array_fields"] = {"tags": "string", "nums": "int"}
        config = MilvusSetupConfig.from_dict(data)
        self.assertEqual(config.json_fields, ("meta",))
        self.assertEqual(config.array_fields, {"tags": "string", "nums": "int"})

    def test_unknown_array_element_type_is_rejected(self):
        data = self._example()
        data["dataset"]["array_fields"] = {"tags": "float"}
        with self.assertRaisesRegex(ValueError, "array element type"):
            MilvusSetupConfig.from_dict(data)

    def test_all_null_distribution_nulls_every_nullable_scalar(self):
        data = self._example()
        data["dataset"]["distribution"] = "all_null"
        data["dataset"]["nullable_fields"] = ["year"]
        config = MilvusSetupConfig.from_dict(data)
        entity = MilvusDataPreparer(config)._entity(3, random.Random(1))
        self.assertIsNone(entity["year"])
        self.assertIn("category", entity)

    def test_skewed_distribution_makes_a_hot_group(self):
        data = self._example()
        data["dataset"]["distribution"] = "skewed"
        config = MilvusSetupConfig.from_dict(data)
        preparer = MilvusDataPreparer(config)
        entities = [preparer._entity(row_id, random.Random(1)) for row_id in (0, 1, 2, 10)]
        self.assertEqual(entities[1]["category"], "hot")
        self.assertEqual(entities[2]["category"], "hot")
        self.assertEqual(entities[0]["category"], "rare-0")
        self.assertEqual(entities[0]["year"], 0)

    def test_reserved_scalar_field_name_is_rejected(self):
        data = self._example()
        data["dataset"]["scalar_fields"]["embedding"] = "int"
        with self.assertRaisesRegex(ValueError, "reserved"):
            MilvusSetupConfig.from_dict(data)

    def test_primary_and_vector_field_must_differ(self):
        data = self._example()
        data["dataset"]["primary_field"] = "embedding"
        with self.assertRaisesRegex(ValueError, "must be different"):
            MilvusSetupConfig.from_dict(data)

    def test_prepare_with_missing_config_file_is_a_usage_error(self):
        exit_code, _, _ = run_cli(["--prepare", "--config", "does-not-exist.json"])
        self.assertEqual(exit_code, 2)

    def test_config_with_a_utf8_bom_is_read(self):
        # Windows editors and PowerShell's Set-Content -Encoding utf8 prepend a BOM; an
        # encoding="utf-8" read rejects the file with "Unexpected UTF-8 BOM". The file is
        # written next to the test module because the sandbox denies writes to the temp dir.
        path = Path(__file__).resolve().parent / "_bom_config.json"
        payload = json.dumps(self._example()).encode("utf-8")
        self.addCleanup(path.unlink, True)
        write_bytes(path, codecs.BOM_UTF8 + payload)
        config = MilvusSetupConfig.from_dict(json.loads(_read_config_text(path)))
        self.assertEqual(config.collection, "vdbfuzz_demo")

    def test_config_without_a_bom_is_read_unchanged(self):
        path = Path(__file__).resolve().parent / "_plain_config.json"
        self.addCleanup(path.unlink, True)
        write_bytes(path, json.dumps(self._example()).encode("utf-8"))
        config = MilvusSetupConfig.from_dict(json.loads(_read_config_text(path)))
        self.assertEqual(config.collection, "vdbfuzz_demo")

    def test_row_and_batch_generation_is_deterministic(self):
        config = MilvusSetupConfig.from_dict(self._example())
        from vdbsmith.milvus_setup import MilvusDataPreparer

        preparer = MilvusDataPreparer(config)
        import random

        first = [preparer._entity(row_id, random.Random(config.seed)) for row_id in range(3)]
        second = [preparer._entity(row_id, random.Random(config.seed)) for row_id in range(3)]
        self.assertEqual(first, second)
        self.assertEqual(len(first[0][config.vector_field]), config.dimension)
        for entity in first:
            self.assertEqual(set(entity), {config.primary_field, config.vector_field, *config.scalar_fields})
            self.assertIsInstance(entity["year"], int)
            self.assertIsInstance(entity["category"], str)
            self.assertIsInstance(entity["active"], bool)

    def test_create_payload_shape(self):
        data = self._example()
        data["dataset"]["row_count"] = 10
        config = MilvusSetupConfig.from_dict(data)
        from vdbsmith.milvus_setup import MilvusDataPreparer

        payload = MilvusDataPreparer(config)._create_collection_payload()
        self.assertEqual(payload["dbName"], config.database)
        self.assertEqual(payload["collectionName"], config.collection)
        fields = {field["fieldName"]: field for field in payload["schema"]["fields"]}
        self.assertEqual(fields["id"]["dataType"], "Int64")
        self.assertTrue(fields["id"]["isPrimary"])
        self.assertEqual(fields["embedding"]["dataType"], "FloatVector")
        self.assertEqual(fields["embedding"]["elementTypeParams"]["dim"], 128)
        self.assertEqual(fields["category"]["dataType"], "VarChar")
        self.assertEqual(fields["category"]["elementTypeParams"]["max_length"], 128)
        self.assertFalse(payload["schema"]["autoId"])
        index = payload["indexParams"][0]
        self.assertEqual(index["indexType"], "AUTOINDEX")
        self.assertEqual(index["metricType"], "COSINE")
        self.assertEqual(index["fieldName"], "embedding")

    def test_text_field_analyzer_and_match_are_serialised(self):
        data = self._example()
        data["dataset"]["text_fields"] = [{
            "name": "text",
            "max_length": 512,
            "function_output": "text_sparse",
            "enable_match": True,
            "analyzer_params": {"type": "english"},
        }]
        config = MilvusSetupConfig.from_dict(data)
        from vdbsmith.milvus_setup import MilvusDataPreparer

        payload = MilvusDataPreparer(config)._create_collection_payload()
        fields = {field["fieldName"]: field for field in payload["schema"]["fields"]}
        params = fields["text"]["elementTypeParams"]
        self.assertTrue(params["enable_analyzer"])
        self.assertTrue(params["enable_match"])
        self.assertEqual(params["analyzer_params"], {"type": "english"})
        # Measured on Milvus 3.0.3: the shorter 'analyzer' key is silently ignored, so it must not
        # be what the preparer sends.
        self.assertNotIn("analyzer", params)
        self.assertEqual(fields["text_sparse"]["dataType"], "SparseFloatVector")
        self.assertEqual(
            payload["schema"]["functions"][0]["outputFieldNames"], ["text_sparse"]
        )
        self.assertEqual(payload["indexParams"][-1]["metricType"], "BM25")
        self.assertEqual(payload["indexParams"][-1]["indexType"], "SPARSE_INVERTED_INDEX")

    def test_text_field_analyzer_params_must_be_an_object(self):
        data = self._example()
        data["dataset"]["text_fields"] = [{
            "name": "text",
            "analyzer_params": '{"type":"english"}',
        }]
        with self.assertRaisesRegex(ValueError, "analyzer_params"):
            MilvusSetupConfig.from_dict(data)


class ProfileAndQueueFlagTests(unittest.TestCase):
    """The flags that make a run data-driven and mutation-driven."""

    def setUp(self):
        self.root = OUTPUT_ROOT / "profile-flags"
        self.addCleanup(shutil.rmtree, self.root, True)

    def write_config(self, uri: str) -> Path:
        path = self.root / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes(
            path,
            json.dumps(
                {
                    "connection": {"uri": uri, "token": "root:Milvus", "timeout": 2},
                    "dataset": {
                        "collection": "demo",
                        "dimension": 4,
                        "row_count": 10,
                        "scalar_fields": {"year": "int", "category": "string"},
                    },
                }
            ).encode("utf-8"),
        )
        return path

    def test_mutate_rate_and_queue_size_are_validated(self):
        exit_code, _, stderr = run_cli(["--count", "1", "--mutate-rate", "2"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--mutate-rate", stderr)
        exit_code, _, stderr = run_cli(["--count", "1", "--queue-size", "-1"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--queue-size", stderr)

    def test_row_count_is_validated(self):
        exit_code, _, stderr = run_cli(["--count", "1", "--row-count", "-1"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--row-count", stderr)

    def test_profile_without_a_config_is_refused(self):
        exit_code, _, stderr = run_cli(["--count", "1", "--profile"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--profile", stderr)

    def test_an_unreachable_target_is_a_usage_error_not_a_traceback(self):
        # The profiler reports what it could not read instead of dying inside the run.
        config = self.write_config("http://127.0.0.1:1")
        exit_code, _, stderr = run_cli(["--count", "1", "--config", str(config), "--profile"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--profile", stderr)

    def test_row_count_reaches_the_random_phase_limits(self):
        # The collection size is the boundary worth probing: a full page and one row more.
        _, payload, _ = run_cli_json(
            ["--phase", "random", "--count", "200", "--seed", "7", "--row-count", "7"]
        )
        limits = {outcome["query"]["limit"] for outcome in payload}
        self.assertTrue({7, 8} & limits, limits)
        self.assertTrue(all(1 <= limit <= 16384 for limit in limits))

    def test_declared_row_count_makes_the_boundary_phase_use_it(self):
        config = self.write_config("http://127.0.0.1:1")
        _, payload, _ = run_cli_json(
            ["--vdb", "milvus", "--phase", "boundary", "--count", "20", "--seed", "3", "--config", str(config)]
        )
        # The config declares 10 rows, which is what the boundary phase has to draw around; a
        # hard-coded default would send the boundary somewhere the data does not have.
        self.assertIn(10, {outcome["query"]["limit"] for outcome in payload})

    def test_the_archive_records_the_run_inputs_that_shape_the_workload(self):
        _, _, _ = run_cli_json(
            [
                "--phase", "random", "--count", "3", "--seed", "7",
                "--row-count", "12", "--mutate-rate", "0.25", "--queue-size", "128",
                "--output-dir", str(self.root),
            ]
        )
        run = next(path for path in self.root.iterdir() if path.is_dir())
        summary = json.loads((run / SUMMARY_FILE).read_text(encoding="utf-8"))
        self.assertEqual(summary["row_count"], 12)
        self.assertEqual(summary["mutate_rate"], 0.25)
        self.assertEqual(summary["queue_size"], 128)
        self.assertEqual(summary["profiled_columns"], 0)
        self.assertIn("generation_counts", summary)
        self.assertNotIn("oracle_violations", summary)


if __name__ == "__main__":
    unittest.main()


class ScalarQueryFlagTests(unittest.TestCase):
    """The family's share is a run input, and it travels with the archive."""

    def setUp(self):
        self.root = OUTPUT_ROOT / "scalar-query"
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_the_rate_is_validated(self):
        exit_code, _, stderr = run_cli(["--count", "1", "--scalar-query-rate", "2"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--scalar-query-rate", stderr)

    def test_the_default_run_draws_both_families(self):
        _, payload, _ = run_cli_json(
            [
                "--vdb", "milvus", "--phase", "random", "--count", "400", "--seed", "7",
                "--scalar-fields", '{"year":"int","category":"string"}',
                "--output-fields", '["year"]',
            ]
        )
        endpoints = {outcome["request"]["path"] for outcome in payload}
        self.assertEqual(
            endpoints,
            {"/v2/vectordb/entities/search", "/v2/vectordb/entities/query"},
        )
        scalar = [outcome for outcome in payload if outcome["query"]["kind"] == "query"]
        self.assertTrue(0.14 < len(scalar) / len(payload) < 0.26, len(scalar))
        # A query carries none of the search fields.
        self.assertTrue(all("data" not in outcome["request"]["body"] for outcome in scalar))

    def test_the_rate_can_turn_the_family_off(self):
        _, payload, _ = run_cli_json(
            [
                "--vdb", "milvus", "--phase", "random", "--count", "60", "--seed", "7",
                "--scalar-query-rate", "0", "--mutate-rate", "0",
                "--scalar-fields", '{"year":"int"}',
            ]
        )
        self.assertEqual({outcome["request"]["path"] for outcome in payload}, {"/v2/vectordb/entities/search"})

    def test_the_archive_records_the_rate(self):
        run_cli_json(
            [
                "--vdb", "milvus", "--phase", "random", "--count", "3", "--seed", "7",
                "--scalar-query-rate", "0.5", "--query-agg-rate", "0.25", "--expr-param-rate", "0.75",
                "--search-agg-rate", "0.125",
                "--output-dir", str(self.root),
            ]
        )
        run = next(path for path in self.root.iterdir() if path.is_dir())
        summary = json.loads((run / SUMMARY_FILE).read_text(encoding="utf-8"))
        self.assertEqual(summary["scalar_query_rate"], 0.5)
        self.assertEqual(summary["query_agg_rate"], 0.25)
        self.assertEqual(summary["expr_param_rate"], 0.75)
        self.assertEqual(summary["search_agg_rate"], 0.125)


class RunConfigCliTests(unittest.TestCase):
    """A run config carries the workload settings; explicit flags still win."""

    def setUp(self):
        self.root = OUTPUT_ROOT / "run-config"
        self.addCleanup(shutil.rmtree, self.root, True)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, payload: dict) -> Path:
        path = self.root / "run.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_the_file_sets_the_workload_and_is_recorded_in_the_summary(self):
        archive = self.root / "archive"
        path = self.write(
            {
                "phase": "random",
                "count": 5,
                "seed": 11,
                "scalar_query_rate": 0.4,
                "query_agg_rate": 0.5,
                "expr_param_rate": 0.25,
                "search_agg_rate": 0.4,
                "output_dir": str(archive),
            }
        )
        exit_code, payload, error = run_cli_json(["--run-config", str(path)])
        self.assertIsNone(exit_code, error)
        self.assertEqual(len(payload), 5)
        self.assertTrue(all(outcome["query"]["phase"] == "random" for outcome in payload))
        run = next(item for item in archive.iterdir() if item.is_dir())
        summary = json.loads((run / SUMMARY_FILE).read_text(encoding="utf-8"))
        self.assertEqual(summary["phase"], "random")
        self.assertEqual(summary["seed"], 11)
        self.assertEqual(summary["scalar_query_rate"], 0.4)
        self.assertEqual(summary["query_agg_rate"], 0.5)
        self.assertEqual(summary["expr_param_rate"], 0.25)
        self.assertEqual(summary["search_agg_rate"], 0.4)
        self.assertEqual(summary["run_config"], str(path))

    def test_an_explicit_flag_overrides_the_file(self):
        path = self.write({"phase": "random", "count": 9, "seed": 11})
        exit_code, payload, _ = run_cli_json(["--run-config", str(path), "--count", "3"])
        self.assertIsNone(exit_code)
        self.assertEqual(len(payload), 3)

    def test_json_valued_settings_come_from_the_file(self):
        path = self.write(
            {"count": 2, "seed": 3, "scalar_fields": {"year": "int"}, "output_fields": ["year"]}
        )
        exit_code, payload, error = run_cli_json(["--run-config", str(path)])
        self.assertIsNone(exit_code, error)
        self.assertEqual(payload[0]["query"]["output_fields"], ["year"])

    def test_unknown_keys_and_bad_values_are_usage_errors(self):
        exit_code, _, error = run_cli_json(["--run-config", str(self.write({"oracleRate": 0.5}))])
        self.assertEqual(exit_code, 2)
        self.assertIn("unknown run-config key", error)
        exit_code, _, error = run_cli_json(["--run-config", str(self.write({"mutate_rate": 2}))])
        self.assertEqual(exit_code, 2)
        self.assertIn("within [0, 1]", error)

    def test_a_missing_file_is_a_usage_error(self):
        exit_code, _, error = run_cli_json(["--run-config", str(self.root / "missing.json")])
        self.assertEqual(exit_code, 2)
        self.assertIn("cannot read", error)

