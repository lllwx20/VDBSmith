"""Drive the collection/index/partition lifecycle as one coverage workload.

The query workload reaches the DQL path and nothing else: on this build a single generated
workload saturates at ~23.5% of statements and five rounds add 729 statements between them,
because the remaining bulk lives in code that only *management* operations execute -- segment
metadata, index bookkeeping, compaction, garbage collection, catalog writes.

So this script is a second workload, not a test: it creates a multi-segment collection, forces a
flush, runs a compaction and follows it by job id, builds and drops indexes, moves a collection
between loaded and released, creates and drops partitions, evolves the schema, renames, truncates,
takes statistics and finally drops everything. Every step goes through the same REST endpoints a
client would use, so the handlers, the proxy tasks and the coordinators are all exercised.

Two details matter for the effect:

* **Multi-segment is the fuel for compaction.** A collection created in one batch has one segment
  and a compaction over it does almost nothing; the schema below inserts in ``BATCH`` chunks and
  flushes after each, so the coordinator has several sealed segments to merge.
* **Compaction state is polled by job id.** ``GET_COMPACTION_STATE`` takes ``{"jobID": n}`` and
  nothing else -- passing a collection name is rejected, which is what the hand-written curl ran
  into.

Every step is best effort and reported: a rejected call still exercises its handler branch, which
is the point, and ``--strict`` turns the first failure into an error.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import (  # noqa: E402
    MilvusDataPreparer,
    MilvusRestClient,
    MilvusSetupConfig,
    MilvusSetupError,
)

DIMENSION = 32
BATCH = 150
ROWS = 600


class Steps:
    """Collects what happened, and keeps going unless --strict says otherwise."""

    def __init__(self, client: MilvusRestClient, strict: bool) -> None:
        self.client = client
        self.strict = strict
        self.done: list[str] = []
        self.skipped: list[str] = []
        self.failed: list[str] = []

    def call(self, label: str, endpoint: str, payload: dict, optional: bool = False) -> dict | None:
        try:
            answer = self.client.post(endpoint, payload)
        except (MilvusSetupError, OSError) as error:
            message = str(error).splitlines()[0][:160]
            if optional:
                self.skipped.append(f"{label}: {message}")
                print(f"   skip  {label}  ({message})")
                return None
            self.failed.append(f"{label}: {message}")
            print(f"   FAIL  {label}  ({message})")
            if self.strict:
                raise
            return None
        self.done.append(label)
        print(f"   ok    {label}")
        return answer


def prepare_multi_segment(config_path: Path, collection: str) -> dict:
    """A dataset that yields several sealed segments without touching the user's collections."""
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    connection = raw.get("connection", {})
    return {
        "connection": connection,
        "dataset": {
            "collection": collection,
            "primary_field": "id",
            "vector_fields": [{"name": "embedding", "dimension": DIMENSION, "metric": "COSINE"}],
            "row_count": ROWS,
            "batch_size": BATCH,
            "seed": 23,
            "flush_batches": True,
            "scalar_fields": {"doc_id": "int", "price": "int", "category": "string"},
            "group_field": {"name": "doc_id", "groups": 12},
        },
    }


def poll_compaction(steps: Steps, job_id: int, timeout: float) -> None:
    """Follow one compaction to completion, by job id (the only key the endpoint accepts)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        answer = steps.call("get_compaction_state", "/v2/vectordb/collections/get_compaction_state", {"jobID": job_id})
        state = str(((answer or {}).get("data") or {}).get("state", "")).lower()
        if state in {"completed", "undo", "completedwithfailure"} or "completed" in state:
            print(f"   compaction {job_id} finished: {state}")
            return
        time.sleep(3)
    print(f"   compaction {job_id} still running after {timeout:.0f}s (coverage already earned)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the lifecycle workload and collect coverage")
    parser.add_argument("--config", required=True, help="Milvus setup JSON (connection is reused)")
    parser.add_argument("--prefix", default="vdbsmith_life_", help="name prefix for the scratch objects")
    parser.add_argument("--compact-timeout", type=float, default=120.0, help="seconds to follow one compaction")
    parser.add_argument("--gc-wait", type=float, default=0.0, help="seconds to wait after drop so GC can run")
    parser.add_argument("--keep", action="store_true", help="keep the scratch collection instead of dropping it")
    parser.add_argument("--strict", action="store_true", help="abort on the first rejected call")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    collection = f"{args.prefix}seg"
    renamed = f"{args.prefix}renamed"
    partition = f"{args.prefix}part"
    alias = f"{args.prefix}alias"
    scratch_db = f"{args.prefix}db"

    setup = MilvusSetupConfig.from_dict(prepare_multi_segment(config_path, collection))
    client = MilvusRestClient(setup)
    steps = Steps(client, args.strict)
    db = setup.database

    print(f"== phase 1: multi-segment collection ({ROWS} rows, {BATCH}/batch, flush per batch)")
    try:
        result = MilvusDataPreparer(setup).prepare()
        print(f"   ok    prepare  {result}")
    except (MilvusSetupError, ValueError, RuntimeError) as error:
        print(f"   FAIL  prepare: {error}")
        if args.strict:
            return 1

    print("== phase 2: flush + compaction (needs the several segments above)")
    steps.call("collections/flush", "/v2/vectordb/collections/flush", {"dbName": db, "collectionName": collection})
    answer = steps.call(
        "collections/compact", "/v2/vectordb/collections/compact", {"dbName": db, "collectionName": collection}
    )
    job_id = ((answer or {}).get("data") or {}).get("compactionID")
    if isinstance(job_id, (int, str)):
        poll_compaction(steps, int(job_id), args.compact_timeout)
    else:
        print(f"   compaction accepted without a job id: {answer}")

    print("== phase 3: index lifecycle")
    steps.call("indexes/list", "/v2/vectordb/indexes/list", {"dbName": db, "collectionName": collection}, optional=True)
    steps.call(
        "indexes/describe", "/v2/vectordb/indexes/describe", {"dbName": db, "collectionName": collection, "indexName": "embedding"}, optional=True
    )
    steps.call(
        "indexes/create HNSW",
        "/v2/vectordb/indexes/create",
        {
            "dbName": db,
            "collectionName": collection,
            "indexParams": [
                {
                    "fieldName": "embedding",
                    "indexName": "hnsw_cov",
                    "metricType": "COSINE",
                    "indexType": "HNSW",
                    "params": {"M": 16, "efConstruction": 200},
                }
            ],
        },
        optional=True,
    )
    steps.call(
        "indexes/drop HNSW",
        "/v2/vectordb/indexes/drop",
        {"dbName": db, "collectionName": collection, "indexName": "hnsw_cov"},
        optional=True,
    )
    steps.call(
        "indexes/create FLAT",
        "/v2/vectordb/indexes/create",
        {
            "dbName": db,
            "collectionName": collection,
            "indexParams": [
                {"fieldName": "embedding", "indexName": "flat_cov", "metricType": "COSINE", "indexType": "FLAT"}
            ],
        },
        optional=True,
    )

    print("== phase 4: release / load round trip")
    steps.call("collections/release", "/v2/vectordb/collections/release", {"dbName": db, "collectionName": collection})
    steps.call(
        "collections/get_load_state", "/v2/vectordb/collections/get_load_state", {"dbName": db, "collectionName": collection}, optional=True
    )
    steps.call("collections/load", "/v2/vectordb/collections/load", {"dbName": db, "collectionName": collection})

    print("== phase 5: partitions")
    steps.call(
        "partitions/create", "/v2/vectordb/partitions/create", {"dbName": db, "collectionName": collection, "partitionName": partition}
    )
    steps.call(
        "partitions/load", "/v2/vectordb/partitions/load",
        {"dbName": db, "collectionName": collection, "partitionNames": [partition]}, optional=True,
    )
    vector = [round(random.uniform(-1, 1), 6) for _ in range(DIMENSION)]
    steps.call(
        "entities/insert into partition",
        "/v2/vectordb/entities/insert",
        {
            "dbName": db,
            "collectionName": collection,
            "partitionName": partition,
            "data": [{"id": 900001, "embedding": vector, "doc_id": 1, "price": 10, "category": "coverage"}],
        },
        optional=True,
    )
    steps.call(
        "entities/query partitionNames",
        "/v2/vectordb/entities/query",
        {
            "dbName": db,
            "collectionName": collection,
            "filter": "id >= 0",
            "outputFields": ["id"],
            "partitionNames": [partition],
            "limit": 5,
        },
        optional=True,
    )
    steps.call(
        "partitions/release", "/v2/vectordb/partitions/release",
        {"dbName": db, "collectionName": collection, "partitionNames": [partition]}, optional=True,
    )
    steps.call(
        "partitions/drop", "/v2/vectordb/partitions/drop", {"dbName": db, "collectionName": collection, "partitionName": partition}
    )

    print("== phase 6: schema evolution + properties")
    steps.call(
        "collections/alter properties",
        "/v2/vectordb/collections/alter",
        {"dbName": db, "collectionName": collection, "properties": {"mmap.enabled": True}},
        optional=True,
    )
    steps.call(
        "collections/fields/add",
        "/v2/vectordb/collections/fields/add",
        {"dbName": db, "collectionName": collection, "schema": {"fieldName": "extra", "dataType": "Int64"}},
        optional=True,
    )
    steps.call(
        "collections/fields/drop",
        "/v2/vectordb/collections/fields/drop",
        {"dbName": db, "collectionName": collection, "fieldName": "extra"},
        optional=True,
    )
    steps.call(
        "collections/describe", "/v2/vectordb/collections/describe", {"dbName": db, "collectionName": collection}
    )

    print("== phase 7: statistics, nq>1 search, rename, truncate")
    steps.call("collections/get_stats", "/v2/vectordb/collections/get_stats", {"dbName": db, "collectionName": collection})
    steps.call(
        "entities/search nq=2",
        "/v2/vectordb/entities/search",
        {"dbName": db, "collectionName": collection, "data": [vector, vector], "annsField": "embedding", "limit": 5},
        optional=True,
    )
    steps.call(
        "collections/rename", "/v2/vectordb/collections/rename",
        {"dbName": db, "collectionName": collection, "newCollectionName": renamed},
    )
    steps.call(
        "collections/rename back", "/v2/vectordb/collections/rename",
        {"dbName": db, "collectionName": renamed, "newCollectionName": collection}, optional=True,
    )
    steps.call("collections/truncate", "/v2/vectordb/collections/truncate", {"dbName": db, "collectionName": collection}, optional=True)

    print("== phase 8: database + alias objects")
    steps.call("databases/create", "/v2/vectordb/databases/create", {"dbName": scratch_db}, optional=True)
    steps.call("databases/list", "/v2/vectordb/databases/list", {}, optional=True)
    steps.call("databases/describe", "/v2/vectordb/databases/describe", {"dbName": scratch_db}, optional=True)
    steps.call("databases/drop", "/v2/vectordb/databases/drop", {"dbName": scratch_db}, optional=True)
    steps.call(
        "aliases/create", "/v2/vectordb/aliases/create",
        {"dbName": db, "collectionName": collection, "aliasName": alias}, optional=True,
    )
    steps.call("aliases/list", "/v2/vectordb/aliases/list", {"dbName": db}, optional=True)
    steps.call("aliases/drop", "/v2/vectordb/aliases/drop", {"dbName": db, "aliasName": alias}, optional=True)

    print("== phase 9: teardown (this is what feeds the drop/GC paths)")
    if not args.keep:
        steps.call("collections/release before drop", "/v2/vectordb/collections/release", {"dbName": db, "collectionName": collection}, optional=True)
        steps.call("collections/drop", "/v2/vectordb/collections/drop", {"dbName": db, "collectionName": collection})
        steps.call("collections/drop renamed", "/v2/vectordb/collections/drop", {"dbName": db, "collectionName": renamed}, optional=True)
    if args.gc_wait > 0:
        print(f"   waiting {args.gc_wait:.0f}s so segment GC can run")
        time.sleep(args.gc_wait)

    print()
    print(f"steps ok={len(steps.done)} skipped={len(steps.skipped)} failed={len(steps.failed)}")
    for label in steps.failed:
        print(f"  FAILED {label}")
    return 1 if steps.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
