"""Qdrant scene: create, seed, profile, fuzz and drop one temporary collection.

Milvus's scene has a load/flush/compact lifecycle; Qdrant has none of those operations, so this
module implements the Qdrant subset directly instead of sending Milvus-shaped management requests.
The preparation path is still the shared ``QdrantDataPreparer`` (create + payload indexes + upsert),
and the profile is read back from the server before the fuzz run starts.

The schema variants are intentionally limited to shapes the Qdrant adapter can actually query:
dense vectors with scalar payload fields. Text/JSON/array variants remain Milvus-only until the
adapter grows those query forms.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .engine import FuzzEngine
from .models import Phase
from .qdrant_setup import (
    QdrantDataPreparer,
    QdrantProfiler,
    QdrantRestClient,
    QdrantSetupConfig,
    QdrantSetupError,
)
from .state import StateProfile

#: Schema variants Qdrant can create and query with the current adapter.
QDRANT_VARIANTS: dict[str, dict[str, Any]] = {
    "dense": {},
    "high_card": {"distribution": "high_card"},
    "skewed": {"distribution": "skewed"},
    "ties": {"distribution": "ties"},
    "empty": {"row_count": 0},
    "one": {"row_count": 1},
}

DEFAULT_QDRANT_DATASET: dict[str, Any] = {
    "primary_field": "id",
    "named_vectors": True,
    "vector_fields": [
        {"name": "embedding", "dimension": 128, "metric": "COSINE"},
        {"name": "image_dense", "dimension": 32, "metric": "DOT"},
    ],
    "row_count": 1200,
    "batch_size": 100,
    "seed": 17,
    "scalar_fields": {"doc_id": "int", "price": "int", "category": "string"},
    "group_field": {"name": "doc_id", "groups": 30},
}

DEFAULT_QDRANT_CONNECTION: dict[str, Any] = {
    "uri": "http://127.0.0.1:6333",
    "token": "",
    "timeout": 30,
}


def scene_name(prefix: str, seed: int) -> str:
    return f"{prefix}{seed:08x}"


def build_dataset(args: Any, connection: dict[str, Any]) -> dict[str, Any]:
    """Base dataset + config file + variant overrides + this run's identity."""
    if args.config:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        connection = dict(raw.get("connection") or connection)
        dataset = dict(DEFAULT_QDRANT_DATASET)
        dataset.update(raw.get("dataset") or {})
    else:
        dataset = dict(DEFAULT_QDRANT_DATASET)

    variant = args.schema_variant
    if variant == "random":
        variant = random.Random(f"{args.seed}:schema").choice(sorted(QDRANT_VARIANTS))
    if variant == "dense_text":
        # The CLI's default is the Milvus full-mode variant. Qdrant has no text-field query path
        # yet, so the closest supported scene is the plain dense schema.
        variant = "dense"
    if variant not in QDRANT_VARIANTS:
        raise ValueError(
            f"unsupported Qdrant schema variant {args.schema_variant!r}; "
            f"known: {', '.join(sorted(QDRANT_VARIANTS))}"
        )
    dataset.update(QDRANT_VARIANTS[variant])
    dataset["collection"] = scene_name(args.scene_prefix, args.seed)
    dataset["seed"] = args.seed
    if args.scene_rows is not None:
        dataset["row_count"] = args.scene_rows
    if args.scene_batch is not None:
        dataset["batch_size"] = args.scene_batch
    return {"connection": connection, "dataset": dataset}


def _collection_path(collection: str) -> str:
    from urllib.parse import quote

    return f"/collections/{quote(collection, safe='')}"


def _delete(client: QdrantRestClient, collection: str) -> None:
    try:
        client.delete(_collection_path(collection))
    except QdrantSetupError as error:
        print(f"warning: cannot drop {collection}: {error}", file=sys.stderr)


def drop_if_exists(client: QdrantRestClient, collection: str) -> bool:
    try:
        answer = client.get(f"{_collection_path(collection)}/exists")
    except QdrantSetupError:
        return False
    result = answer.get("result")
    exists = bool(result.get("exists")) if isinstance(result, dict) else bool(result)
    if exists:
        _delete(client, collection)
        print(f"replaced the collection of an earlier run: {collection}", file=sys.stderr)
    return exists


def sweep(client: QdrantRestClient, prefix: str, keep: str) -> None:
    try:
        answer = client.get("/collections")
    except QdrantSetupError as error:
        print(f"warning: cannot list collections for the sweep: {error}", file=sys.stderr)
        return
    result = answer.get("result")
    names = result.get("collections") if isinstance(result, dict) else None
    for item in names or []:
        name = item.get("name") if isinstance(item, dict) else None
        if isinstance(name, str) and name.startswith(prefix) and name != keep:
            _delete(client, name)
            print(f"swept stale scene collection {name}", file=sys.stderr)


def wait_for_rows(
    client: QdrantRestClient,
    profiler: QdrantProfiler,
    expected: int,
    timeout: float = 60.0,
) -> int | None:
    """Qdrant upserts with ``?wait=true``; poll the exact count once for the profile."""
    deadline = time.time() + timeout
    visible: int | None = None
    while time.time() < deadline:
        try:
            visible = profiler.row_count()
        except QdrantSetupError as error:
            print(f"warning: count before profiling failed: {error}", file=sys.stderr)
            return visible
        if visible == expected:
            return visible
        time.sleep(0.2)
    return visible


def state_from(config: QdrantSetupConfig, args: Any) -> StateProfile:
    profiler = QdrantProfiler(config)
    row_count, columns = profiler.profile()
    vector_fields = {vector.name: vector.dimension for vector in config.vector_fields}
    state = StateProfile(
        collection=config.collection,
        vector_fields=vector_fields,
        metric=config.metric,
        search_params=(
            json.loads(args.search_params)
            if isinstance(args.search_params, str)
            else dict(args.search_params or {})
        ),
        scalar_fields=dict(config.scalar_fields),
        json_fields=config.json_fields,
        json_paths=dict(config.json_paths),
        uuid_fields=config.uuid_fields,
        object_array_paths={
            f"{name}[].{prop}": kind
            for name, properties in config.object_array_fields.items()
            for prop, kind in properties.items()
        },
        array_fields=dict(config.array_fields),
        output_fields=tuple(config.scalar_fields),
        text_fields=tuple(text.name for text in config.text_fields),
        text_sources={text.name: text.name for text in config.text_fields},
        text_sources_are_fields=True,
        row_count=row_count,
        columns=columns,
        vector_metrics={vector.name: vector.metric for vector in config.vector_fields},
    )
    state.validate()
    return state


def _setup_summary(prepared: dict[str, Any]) -> dict[str, Any]:
    return {
        "attempted": 1,
        "ok": 1,
        "ops": {"prepare": 1},
        "failed": [],
        "created": bool(prepared.get("created")),
        "upserted": prepared.get("upserted", 0),
    }


def run_scene(
    args: Any,
    parser: Any,
    make_engine: Callable[[Any, QdrantSetupConfig], Any],
    archive: Callable[[Any, Any, dict], None],
) -> int:
    if not args.send:
        parser.error("--scene requires --send (a scene creates and drops a real collection)")

    connection = dict(DEFAULT_QDRANT_CONNECTION)
    connection["uri"] = args.target or connection["uri"]
    if args.config:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        connection.update(raw.get("connection") or {})

    try:
        document = build_dataset(args, connection)
        setup = QdrantSetupConfig.from_dict(document)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(f"--scene: {error}")

    print(
        f"scene {setup.collection}: variant={args.schema_variant} rows={setup.row_count} "
        f"batch={setup.batch_size} collection={setup.collection}",
        file=sys.stderr,
    )
    client = QdrantRestClient(setup)
    if args.scene_sweep:
        sweep(client, args.scene_prefix, setup.collection)
    else:
        drop_if_exists(client, setup.collection)

    engine: FuzzEngine | None = None
    context: dict[str, Any] = {}
    interrupted = False
    try:
        prepared = QdrantDataPreparer(setup).prepare()
        setup_summary = _setup_summary(prepared)
        print(
            f"setup: {setup_summary['ops']} ({setup_summary['ok']}/{setup_summary['attempted']} ok)",
            file=sys.stderr,
        )

        profiler = QdrantProfiler(setup)
        visible = wait_for_rows(client, profiler, setup.row_count)
        if visible is not None and visible != setup.row_count:
            print(
                f"warning: {visible}/{setup.row_count} rows visible after upsert; "
                "the profile describes what is reachable",
                file=sys.stderr,
            )
        elif visible is not None:
            print(f"rows visible: {visible}", file=sys.stderr)

        state = state_from(setup, args)
        engine, target = make_engine(state, setup)

        phase = Phase(args.phase)
        count = args.count if args.count is not None else 200
        context = {
            "vdb": args.vdb,
            "collection": setup.collection,
            "phase": phase.value,
            "seed": args.seed,
            "target": target if args.send else None,
            "run_config": args.run_config or None,
            "requested": count,
            "mode": "scene",
            "setup": setup_summary,
            "schema_variant": args.schema_variant,
            "scene_rows": setup.row_count,
            "errors_only": args.errors_only,
            "scheduling": args.scheduling,
            "report_known_issues": args.report_known_issues,
            "mutate_rate": args.mutate_rate,
            "queue_size": args.queue_size,
            "row_count": state.row_count,
            "profiled_columns": len(state.columns),
            "text_fields_profiled": 0,
            "text_tokens": 0,
        }
        for name in (
            "reversed_range_rate", "scalar_query_rate", "group_rate", "hybrid_rate",
            "query_agg_rate", "expr_param_rate", "search_agg_rate", "analyzer_rate",
            "fts_rate", "facet_rate", "facet_filter_rate", "facet_exact_rate",
            "negative_rate", "selectivity_rate", "text_match_rate",
            "literal_chaos_rate", "search_chaos_rate", "json_array_rate",
        ):
            context[name] = getattr(args, name, None)

        outcomes = engine.run(count, phase, {})
        print(json.dumps(outcomes, indent=2, ensure_ascii=False))
    except KeyboardInterrupt:
        interrupted = True
        print("interrupted: tearing the scene down anyway", file=sys.stderr)
    finally:
        if engine is not None and context:
            archive(engine, args, context)
        if args.scene_keep:
            print(f"keeping scene collection {setup.collection}", file=sys.stderr)
        else:
            _delete(client, setup.collection)

    return 130 if interrupted else 0
