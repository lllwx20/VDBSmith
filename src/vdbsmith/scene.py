"""Run one self-contained scene: create, seed, fuzz and drop a fresh collection.

The framework used to need a prepared collection: `--prepare` seeded one, `--profile` read it
back, and the fuzz run only ever issued queries. That split has two costs. The workload never
touches the management plane (index build, load, compaction, drop), which is where most of this
build's statements live; and a run inherits whatever the previous run left behind, so the same
query stream measures differently depending on the state of the server.

A scene removes both: it creates a collection whose name is derived from the seed, seeds it, has
the preparer build the index and load it, profiles what it just created, fuzzes that collection,
and drops it again -- through the same executor, oracle and archive the queries use. The result is
one process per lifecycle, a known starting state (empty), and a teardown that runs even when the
run is interrupted.

The schema is drawn from a variant table rather than a file, so successive scenes can cover
different schema-dependent code paths without carrying a dozen JSON configs. A variant only
overrides what it changes; everything else comes from ``--config`` when given, or from the
built-in default.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .adapters import AdapterError, resolve_adapter
from .engine import FuzzEngine
from .executor import HttpExecutor
from .milvus_setup import (
    MilvusDataPreparer,
    MilvusProfiler,
    MilvusRestClient,
    MilvusSetupConfig,
    MilvusSetupError,
)
from .models import OpKind, Phase, QueryKind, QuerySpec
from .randomgen import LIFECYCLE_PREFIX
from .state import StateProfile

#: Schema variants a scene can draw. Each entry overrides only the dataset keys it cares about;
#: the rest of the dataset (vector dimension, scalar fields, group field) stays constant so a
#: coverage difference between two scenes is attributable to the variant.
VARIANTS: dict[str, dict[str, Any]] = {
    "dense": {
        "text_fields": [],
        "scalar_fields": {"doc_id": "int", "price": "int", "category": "string"},
    },
    "dense_text": {},
    "nullable": {
        "scalar_fields": {"doc_id": "int", "price": "int", "category": "string", "note": "string"},
        "nullable_fields": ["note"],
        "distribution": "nulls",
    },
    "json_array": {
        "json_fields": ["meta"],
        "array_fields": {"tags": "string", "nums": "int"},
        "distribution": "high_card",
    },
    "high_card": {"distribution": "high_card"},
    "skewed": {"distribution": "skewed"},
    "ties": {"distribution": "ties"},
    "empty": {"row_count": 0},
    "one": {"row_count": 1},
}

#: Dataset used when no config file is given: the schema the full-mode run config expects.
DEFAULT_DATASET: dict[str, Any] = {
    "primary_field": "id",
    "vector_fields": [{"name": "embedding", "dimension": 128, "metric": "COSINE"}],
    "text_fields": [
        {
            "name": "text",
            "max_length": 512,
            "analyzer_params": {"type": "standard"},
            "enable_match": True,
            "function_output": "text_sparse",
        },
        {
            "name": "text_en",
            "max_length": 512,
            "analyzer_params": {"type": "english"},
            "enable_match": True,
            "function_output": "text_en_sparse",
        },
    ],
    "row_count": 1200,
    "batch_size": 100,
    "seed": 17,
    "scalar_fields": {"doc_id": "int", "price": "int", "category": "string"},
    "group_field": {"name": "doc_id", "groups": 30},
}

DEFAULT_CONNECTION: dict[str, Any] = {
    "uri": "http://127.0.0.1:19530",
    "token": "",
    "database": "default",
    "timeout": 30,
}


def setup_ops(setup: MilvusSetupConfig) -> list[QuerySpec]:
    """The scene's creation, expressed as management requests in dependency order.

    Create (with the index parameters, so the collection is loadable), one insert per batch, an
    optional flush after each batch, then load. Building them as requests rather than calling the
    preparer's loop means setup travels the same path as every other operation: the same adapter,
    the same executor, and the same record in the archive.
    """
    preparer = MilvusDataPreparer(setup)
    ops = [
        QuerySpec(
            query_id="scene-setup-create",
            kind=QueryKind.LIFECYCLE,
            phase=Phase.RANDOM,
            collection=setup.collection,
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            op=OpKind.CREATE_COLLECTION.value,
            # The preparer returns a complete request body (dbName, collectionName, schema,
            # indexParams); the operation carries those keys as they are, not nested under one.
            op_args=tuple(preparer.collection_payload().items()),
        )
    ]
    rng = random.Random(setup.seed)
    for start in range(0, setup.row_count, setup.batch_size):
        stop = min(start + setup.batch_size, setup.row_count)
        ops.append(
            QuerySpec(
                query_id=f"scene-setup-insert-{start}",
                kind=QueryKind.LIFECYCLE,
                phase=Phase.RANDOM,
                collection=setup.collection,
                vector_field="",
                vector=[],
                limit=0,
                metric="",
                op=OpKind.INSERT.value,
                op_args=(("data", preparer.entities(rng, start, stop)),),
            )
        )
        if setup.flush_batches and stop < setup.row_count:
            ops.append(
                QuerySpec(
                    query_id=f"scene-setup-flush-{start}",
                    kind=QueryKind.LIFECYCLE,
                    phase=Phase.RANDOM,
                    collection=setup.collection,
                    vector_field="",
                    vector=[],
                    limit=0,
                    metric="",
                    op=OpKind.FLUSH.value,
                )
            )
    ops.append(
        QuerySpec(
            query_id="scene-setup-load",
            kind=QueryKind.LIFECYCLE,
            phase=Phase.RANDOM,
            collection=setup.collection,
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            op=OpKind.LOAD.value,
        )
    )
    return ops


def execute_ops(adapter, executor, ops: list[QuerySpec]) -> list[dict[str, Any]]:
    """Send the setup requests in order, stopping at the first refusal.

    A setup that continues past a failed create would report a long list of misleading failures,
    so the first refusal ends the sequence and is reported with the operation that produced it.
    """
    records: list[dict[str, Any]] = []
    for query in ops:
        try:
            request = adapter.serialize(query)
        except AdapterError as error:
            records.append({"op": query.op, "ok": False, "error": str(error)})
            return records
        result = executor.execute(request)
        records.append(
            {
                "op": query.op,
                "collection": query.collection,
                "vdb_code": result.vdb_code,
                "ok": result.succeeded,
            }
        )
        if not result.succeeded:
            return records
    return records


def summarize_ops(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts plus the failures, for the run archive."""
    counts: dict[str, int] = {}
    for record in records:
        counts[record["op"]] = counts.get(record["op"], 0) + 1
    return {
        "attempted": len(records),
        "ok": sum(1 for record in records if record["ok"]),
        "ops": dict(sorted(counts.items())),
        "failed": [record for record in records if not record["ok"]],
    }


def scene_name(prefix: str, seed: int) -> str:
    """A name derived from the seed, so the same seed recreates the same scene.

    Determinism beats uniqueness here: the name is what a sweep and a teardown look for, and a
    seed-derived name means a rerun replaces its predecessor instead of accumulating objects. The
    cost is that two concurrently running scenes with the same seed would collide, which a
    campaign avoids by advancing the seed per round.
    """
    return f"{prefix}{seed:08x}"


def drop_if_exists(client: MilvusRestClient, database: str, collection: str) -> bool:
    """Drop a seed-derived collection left by an earlier run with the same seed.

    The name carries the scene prefix, so the object can only be a scene's own; replacing it is
    what makes a rerun with the same seed idempotent rather than a "collection already exists"
    failure.
    """
    body = {"dbName": database, "collectionName": collection}
    try:
        answer = client.post("/v2/vectordb/collections/has", dict(body))
    except MilvusSetupError:
        return False
    data = answer.get("data")
    exists = bool(data.get("has")) if isinstance(data, dict) else bool(data)
    if not exists:
        return False
    teardown(client, collection)
    print(f"replaced the collection of an earlier run: {collection}", file=sys.stderr)
    return True


def build_dataset(args: Any, connection: dict[str, Any]) -> dict[str, Any]:
    """The JSON document the preparer consumes: base dataset + variant overrides + this run."""
    if args.config:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        connection = dict(raw.get("connection") or connection)
        dataset = dict(DEFAULT_DATASET)
        dataset.update(raw.get("dataset") or {})
    else:
        dataset = dict(DEFAULT_DATASET)

    variant = args.schema_variant
    if variant == "random":
        variant = random.Random(f"{args.seed}:schema").choice(sorted(VARIANTS))
    if variant not in VARIANTS:
        raise ValueError(f"unknown schema variant {variant!r}; known: {', '.join(sorted(VARIANTS))}")
    dataset.update(VARIANTS[variant])

    dataset["collection"] = scene_name(args.scene_prefix, args.seed)
    dataset["seed"] = args.seed
    if args.scene_rows is not None:
        dataset["row_count"] = args.scene_rows
    if args.scene_batch is not None:
        dataset["batch_size"] = args.scene_batch
    if args.scene_flush_batches:
        dataset["flush_batches"] = True
    return {"connection": connection, "dataset": dataset}


def sweep(client: MilvusRestClient, prefix: str, keep: str) -> None:
    """Drop scene collections left behind by an interrupted run, before creating a new one."""
    try:
        answer = client.post("/v2/vectordb/collections/list", {"dbName": client.config.database})
    except MilvusSetupError as error:
        print(f"warning: cannot list collections for the sweep: {error}", file=sys.stderr)
        return
    data = answer.get("data")
    names = data if isinstance(data, list) else (data or {}).get("collectionNames") or []
    stale = [str(name) for name in names if str(name).startswith(prefix) and str(name) != keep]
    for name in stale:
        body = {"dbName": client.config.database, "collectionName": name}
        try:
            client.post("/v2/vectordb/collections/release", dict(body))
        except MilvusSetupError:
            pass
        try:
            client.post("/v2/vectordb/collections/drop", dict(body))
            print(f"swept stale scene collection {name}", file=sys.stderr)
        except MilvusSetupError as error:
            print(f"warning: cannot sweep {name}: {error}", file=sys.stderr)


def sweep_databases(client: MilvusRestClient, prefix: str) -> None:
    """Drop scratch databases a previous run left behind.

    The stream names its databases by a counter, so an interrupted run can leave one that the
    next run would collide with -- the collision reads as "database already exist" on an
    operation that is perfectly valid. Clearing the prefix at the start keeps every run on the
    same footing.
    """
    try:
        answer = client.post("/v2/vectordb/databases/list", {})
    except MilvusSetupError as error:
        print(f"warning: cannot list databases for the sweep: {error}", file=sys.stderr)
        return
    for name in answer.get("data") or []:
        if not str(name).startswith(prefix):
            continue
        try:
            client.post("/v2/vectordb/databases/drop", {"dbName": name})
            print(f"swept stale lifecycle database {name}", file=sys.stderr)
        except MilvusSetupError as error:
            print(f"warning: cannot sweep database {name}: {error}", file=sys.stderr)

def teardown(client: MilvusRestClient, collection: str) -> None:
    """Release and drop the scene collection. A loaded collection cannot be dropped."""
    body = {"dbName": client.config.database, "collectionName": collection}
    for path in ("/v2/vectordb/collections/release", "/v2/vectordb/collections/drop"):
        try:
            client.post(path, dict(body))
        except MilvusSetupError as error:
            print(f"warning: {path.rsplit('/', 1)[-1]} {collection}: {error}", file=sys.stderr)


def wait_for_rows(
    client: MilvusRestClient, database: str, collection: str, expected: int, timeout: float = 60.0
) -> int | None:
    """Flush, then poll ``count(*)`` until every inserted row is reachable.

    A scene profiles what it just wrote, and a profile taken before the rows are queryable is
    worse than no profile: the generator then believes the collection is smaller than it is, and
    every row-count and bucket-bound oracle fires against a phantom. Flushing first and waiting
    for the visible count to match makes the profile describe the collection the queries will
    actually see.
    """
    body = {"dbName": database, "collectionName": collection}
    try:
        client.post("/v2/vectordb/collections/flush", dict(body))
    except MilvusSetupError as error:
        print(f"warning: flush before profiling failed: {error}", file=sys.stderr)
    deadline = time.time() + timeout
    visible: int | None = None
    while time.time() < deadline:
        try:
            answer = client.post(
                "/v2/vectordb/entities/query",
                {
                    "dbName": database,
                    "collectionName": collection,
                    "filter": "",
                    "outputFields": ["count(*)"],
                    "limit": 0,
                },
            )
        except MilvusSetupError:
            return visible
        data = answer.get("data")
        if isinstance(data, list) and data and isinstance(data[0], dict):
            for key, value in data[0].items():
                if key.startswith("count") and isinstance(value, int):
                    visible = value
        if visible == expected:
            return visible
        time.sleep(2)
    return visible


def state_from(setup: MilvusSetupConfig, args: Any) -> StateProfile:
    """Profile what was just created and describe it to the generator.

    The profiler reads the collection back rather than trusting the generator's own sample: the
    point of a scene is that the oracle compares the server against the data, so the profile has
    to come from the server too.
    """
    profiler = MilvusProfiler(setup)
    row_count, columns = profiler.profile()
    text_profiles = profiler.text_profiles()
    state = StateProfile(
        collection=setup.collection,
        vector_fields={vector.name: vector.dimension for vector in setup.vector_fields},
        metric=setup.metric,
        search_params=json.loads(args.search_params) if isinstance(args.search_params, str) else dict(args.search_params or {}),
        scalar_fields=dict(setup.scalar_fields),
        json_fields=tuple(setup.json_fields),
        array_fields=dict(setup.array_fields),
        output_fields=tuple(setup.scalar_fields),
        row_count=row_count,
        columns=columns,
        vector_metrics={vector.name: vector.metric for vector in setup.vector_fields},
        text_vector_fields=frozenset(
            text.function_output for text in setup.text_fields if text.function_output
        ),
        text_fields=tuple(text.name for text in setup.text_fields),
        match_fields=tuple(text.name for text in setup.text_fields if text.enable_match),
        text_sources={
            text.name: text.function_output for text in setup.text_fields if text.function_output
        },
        text_profiles=text_profiles,
    )
    state.validate()
    return state


def run_scene(
    args: Any,
    parser: Any,
    make_engine: Callable[[Any, MilvusSetupConfig], Any],
    archive: Callable[[Any, Any, dict], None],
) -> int:
    """Create, fuzz and drop one collection; returns a process exit code.

    ``make_engine`` and ``archive`` are handed in by the CLI so the rate wiring and the archive
    format stay in one place instead of being rebuilt here.
    """
    if not args.send:
        parser.error("--scene requires --send (a scene creates and drops a real collection)")

    connection = dict(DEFAULT_CONNECTION)
    connection["uri"] = args.target or connection["uri"]
    if args.config:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        connection.update(raw.get("connection") or {})

    try:
        document = build_dataset(args, connection)
        setup = MilvusSetupConfig.from_dict(document)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(f"--scene: {error}")

    print(
        f"scene {setup.collection}: variant={args.schema_variant} rows={setup.row_count} "
        f"batch={setup.batch_size} database={setup.database}",
        file=sys.stderr,
    )
    client = MilvusRestClient(setup)
    sweep_databases(client, LIFECYCLE_PREFIX)
    if args.scene_sweep:
        sweep(client, args.scene_prefix, setup.collection)
    else:
        drop_if_exists(client, setup.database, setup.collection)

    engine: FuzzEngine | None = None
    context: dict[str, Any] = {}
    interrupted = False
    try:
        adapter = resolve_adapter(args.vdb)()
        target = args.target or setup.uri
        headers = {"Authorization": f"Bearer {setup.token}"} if setup.token else {}
        executor = HttpExecutor(target, timeout=setup.timeout, default_headers=headers)
        records = execute_ops(adapter, executor, setup_ops(setup))
        setup_summary = summarize_ops(records)
        print(f"setup: {setup_summary['ops']} ({setup_summary['ok']}/{setup_summary['attempted']} ok)", file=sys.stderr)
        if setup_summary["failed"]:
            print(f"setup failed: {setup_summary['failed'][-1]}", file=sys.stderr)
            raise SystemExit(2)

        visible = wait_for_rows(client, setup.database, setup.collection, setup.row_count)
        if visible is not None and visible != setup.row_count:
            print(
                f"warning: {visible}/{setup.row_count} rows visible after flush; "
                "the profile describes what is reachable",
                file=sys.stderr,
            )
        elif visible is not None:
            print(f"rows visible: {visible}", file=sys.stderr)

        state = state_from(setup, args)
        engine, target = make_engine(state, setup)

        external = {}
        phase = Phase(args.phase)
        # A scene is a coverage workload, not a smoke test: ten queries would exercise almost
        # nothing, so the scene's own default is a run-sized stream rather than the CLI's 10.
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
            "text_fields_profiled": len(state.text_profiles),
            "text_tokens": sum(len(profile.token_ids) for profile in state.text_profiles.values()),
        }
        for name in (
            "reversed_range_rate", "scalar_query_rate", "group_rate", "hybrid_rate",
            "query_agg_rate", "expr_param_rate", "search_agg_rate", "analyzer_rate",
            "fts_rate", "negative_rate", "selectivity_rate", "text_match_rate",
            "literal_chaos_rate", "search_chaos_rate", "json_array_rate",
        ):
            context[name] = getattr(args, name)

        outcomes = engine.run(count, phase, external)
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
            teardown(client, setup.collection)

    return 130 if interrupted else 0
