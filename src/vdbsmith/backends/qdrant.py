"""The Qdrant runtime: config parser, preparer, profiler and scene."""

from __future__ import annotations

from typing import Any, Callable

from ..adapters.qdrant import QdrantAdapter
from ..qdrant_schema_matrix import QdrantSchemaMatrix
from ..qdrant_setup import QdrantDataPreparer, QdrantProfiler, QdrantSetupConfig
from ..qdrant_statefuzz import QdrantStateBackend
from .registry import BackendRuntime, register_backend


def _run_scene(
    args: Any,
    parser: Any,
    make_engine: Callable[..., Any],
    archive: Callable[..., Any],
) -> int:
    from ..qdrant_scene import run_scene

    return run_scene(args, parser, make_engine, archive)


def _schema_variants() -> tuple[str, ...]:
    from ..qdrant_scene import QDRANT_VARIANTS

    return tuple(sorted(QDRANT_VARIANTS))


def _feature_probes(config: QdrantSetupConfig) -> dict[str, Any]:
    from ..qdrant_probes import run_feature_probes

    return run_feature_probes(config)


QDRANT_RUNTIME = register_backend(
    BackendRuntime(
        name="qdrant",
        adapter=QdrantAdapter,
        config_type=QdrantSetupConfig,
        preparer=QdrantDataPreparer,
        profiler=QdrantProfiler,
        default_config="qdrant_config.example.json",
        default_state_config="qdrant_config.state.json",
        auth_style="api-key",
        schema_variants=_schema_variants(),
        scene_runner=_run_scene,
        schema_matrix=QdrantSchemaMatrix,
        state_backend=QdrantStateBackend,
        feature_probes=_feature_probes,
    )
)
