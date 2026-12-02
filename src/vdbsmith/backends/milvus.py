"""The Milvus runtime: config parser, preparer, profiler and scene."""

from __future__ import annotations

from typing import Any, Callable

from ..adapters.milvus import MilvusAdapter
from ..milvus_schema_matrix import MilvusSchemaMatrix
from ..milvus_statefuzz import MilvusStateBackend
from ..milvus_setup import MilvusDataPreparer, MilvusProfiler, MilvusSetupConfig
from .registry import BackendRuntime, register_backend


def _run_scene(
    args: Any,
    parser: Any,
    make_engine: Callable[..., Any],
    archive: Callable[..., Any],
) -> int:
    # Imported lazily so the generic CLI/registry does not pull in Milvus's scene code.
    from ..scene import run_scene

    return run_scene(args, parser, make_engine, archive)


def _schema_variants() -> tuple[str, ...]:
    from ..scene import VARIANTS

    return tuple(sorted(VARIANTS))


MILVUS_RUNTIME = register_backend(
    BackendRuntime(
        name="milvus",
        adapter=MilvusAdapter,
        config_type=MilvusSetupConfig,
        preparer=MilvusDataPreparer,
        profiler=MilvusProfiler,
        default_config="milvus_config.example.json",
        default_state_config="milvus_config_state.json",
        auth_style="bearer",
        schema_variants=_schema_variants(),
        scene_runner=_run_scene,
        schema_matrix=MilvusSchemaMatrix,
        state_backend=MilvusStateBackend,
    )
)
