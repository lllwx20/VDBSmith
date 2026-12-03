"""Registry, extensibility-guard and CLI-dispatch tests for the backend runtime layer."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from unittest.mock import patch

from support import PROJECT_ROOT, run_cli, run_cli_json

from vdbsmith.backends import (
    BackendRuntime,
    ProbeContext,
    available_backends,
    register_backend,
    resolve_backend,
)
from vdbsmith.qdrant_setup import QdrantProfiler, QdrantRestClient

GENERIC_MODULES = (
    "axes.py",
    "dataset.py",
    "engine.py",
    "executor.py",
    "expressions.py",
    "feedback.py",
    "generator.py",
    "models.py",
    "mutations.py",
    "queue.py",
    "randomgen.py",
    "runconfig.py",
    "runlog.py",
    "schema_matrix.py",
    "state.py",
    "transforms.py",
)
GENERIC_PACKAGE_MODULES = (
    "adapters/base.py",
    "backends/registry.py",
)


class RuntimeRegistryTests(unittest.TestCase):
    def test_both_shipped_backends_have_a_runtime(self):
        self.assertEqual(sorted(available_backends()), ["milvus", "qdrant"])

    def test_every_runtime_names_a_registered_adapter(self):
        from vdbsmith.adapters import available_adapters

        adapters = available_adapters()
        for name, runtime in available_backends().items():
            with self.subTest(backend=name):
                self.assertEqual(runtime.name, name)
                self.assertIn(runtime.adapter.__name__, [a.__name__ for a in adapters.values()])
                self.assertEqual(runtime.adapter.vocabulary.name, name)

    def test_an_external_import_path_has_no_runtime(self):
        self.assertIsNone(resolve_backend("my_package.backend:MyAdapter"))

    def test_an_import_path_can_expose_a_runtime_object(self):
        runtime = resolve_backend("vdbsmith.backends.qdrant:QDRANT_RUNTIME")
        self.assertIsNotNone(runtime)
        self.assertEqual(runtime.name, "qdrant")

    def test_a_duplicate_runtime_is_refused(self):
        duplicate = BackendRuntime(name="milvus", adapter=available_backends()["milvus"].adapter)
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_backend(duplicate)

    def test_every_shipped_runtime_has_a_matrix_and_state_backend(self):
        for name, runtime in available_backends().items():
            with self.subTest(backend=name):
                self.assertIsNotNone(runtime.schema_matrix)
                self.assertIsNotNone(runtime.state_backend)

    def test_qdrant_exposes_the_filter_truth_probe(self):
        runtime = available_backends()["qdrant"]
        self.assertIsNotNone(runtime.feature_probes)

    def test_a_probe_context_carries_target_and_auth(self):
        runtime = available_backends()["qdrant"]
        config = runtime.parse_config(
            {
                "connection": {"uri": "http://127.0.0.1:6333", "token": "secret"},
                "dataset": {
                    "collection": "probe",
                    "vector_fields": [{"name": "embedding", "dimension": 4}],
                },
            }
        )
        context = runtime.probe_context(config)
        self.assertIsInstance(context, ProbeContext)
        self.assertEqual(context.base_url, "http://127.0.0.1:6333")
        self.assertEqual(context.headers, {"api-key": "secret"})

    def test_both_shipped_backends_have_a_scene(self):
        self.assertIsNotNone(available_backends()["qdrant"].scene_runner)
        self.assertIsNotNone(available_backends()["milvus"].scene_runner)
        self.assertIn("dense", available_backends()["qdrant"].schema_variants)


class NoBackendLeakTests(unittest.TestCase):
    """Generic modules must not import a concrete backend.

    This is the guard that keeps the extension point honest: adding a backend should not require
    editing the generator, the oracle, the engine or the CLI. The check is AST-based so comments
    that mention Milvus (measured facts) are allowed.
    """

    def _imported_modules(self, path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module)
            elif isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
        return modules

    def test_generic_modules_do_not_import_a_backend(self):
        files = [PROJECT_ROOT / "src" / "vdbsmith" / name for name in GENERIC_MODULES]
        files += [PROJECT_ROOT / "src" / "vdbsmith" / name for name in GENERIC_PACKAGE_MODULES]
        forbidden = {"milvus_setup", "qdrant_setup", "adapters.milvus", "adapters.qdrant"}
        for path in files:
            with self.subTest(module=path.name):
                imported = self._imported_modules(path)
                for module in imported:
                    self.assertNotIn(module, forbidden, f"{path} imports {module}")
                    self.assertFalse(
                        module.endswith(".milvus_setup") or module.endswith(".qdrant_setup"),
                        f"{path} imports {module}",
                    )

    def test_the_cli_does_not_import_a_concrete_backend(self):
        imported = self._imported_modules(PROJECT_ROOT / "src" / "vdbsmith" / "cli.py")
        for module in imported:
            self.assertNotIn(module, {"milvus_setup", "qdrant_setup", "scene"})
            self.assertFalse(module.endswith(".milvus_setup") or module.endswith(".qdrant_setup"))


class QdrantCliTests(unittest.TestCase):
    def test_a_qdrant_dry_run_with_flags_produces_requests(self):
        exit_code, payload, stderr = run_cli_json(
            [
                "--vdb",
                "qdrant",
                "--phase",
                "random",
                "--count",
                "12",
                "--seed",
                "5",
                "--scalar-fields",
                '{"year":"int","category":"string"}',
                "--no-send",
            ]
        )
        self.assertIsNone(exit_code, stderr)
        self.assertEqual(len(payload), 12)
        for outcome in payload:
            self.assertIsNone(outcome["adapter_error"])
            self.assertTrue(outcome["request"]["path"].startswith("/collections/demo/points/query"))

    def test_a_qdrant_run_with_a_config_uses_the_config_state(self):
        exit_code, payload, stderr = run_cli_json(
            [
                "--vdb",
                "qdrant",
                "--config",
                "qdrant_config.example.json",
                "--phase",
                "valid",
                "--count",
                "5",
                "--seed",
                "7",
                "--no-send",
            ]
        )
        self.assertIsNone(exit_code, stderr)
        self.assertEqual(len(payload), 5)
        for outcome in payload:
            self.assertEqual(outcome["query"]["collection"], "vdbfuzz_qdrant")
            self.assertIsNone(outcome["adapter_error"])

    def test_qdrant_scene_requires_send(self):
        exit_code, _, stderr = run_cli(["--vdb", "qdrant", "--scene"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--send", stderr)

    def test_a_config_declaring_another_backend_is_refused(self):
        exit_code, _, stderr = run_cli(["--config", "qdrant_config.example.json", "--count", "1"])
        self.assertEqual(exit_code, 2)
        self.assertIn("declares vdb", stderr)

    def test_prepare_dispatches_to_the_qdrant_preparer(self):
        with patch.object(QdrantRestClient, "request", return_value={"result": {"exists": True}}):
            exit_code, payload, stderr = run_cli_json(
                [
                    "--vdb",
                    "qdrant",
                    "--config",
                    "qdrant_config.example.json",
                    "--prepare",
                ]
            )
        self.assertIsNone(exit_code, stderr)
        self.assertEqual(payload["collection"], "vdbfuzz_qdrant")
        self.assertFalse(payload["created"])
        self.assertEqual(payload["upserted"], 1200)

    def test_profile_dispatches_to_the_qdrant_profiler(self):
        with patch.object(QdrantProfiler, "profile", return_value=(3, {})), patch.object(
            QdrantProfiler, "text_profiles", return_value={}
        ):
            exit_code, payload, stderr = run_cli_json(
                [
                    "--vdb",
                    "qdrant",
                    "--config",
                    "qdrant_config.example.json",
                    "--profile",
                    "--count",
                    "3",
                    "--seed",
                    "7",
                    "--no-send",
                ]
            )
        self.assertIsNone(exit_code, stderr)
        self.assertEqual(len(payload), 3)
        for outcome in payload:
            self.assertIsNone(outcome["adapter_error"])


if __name__ == "__main__":
    unittest.main()
