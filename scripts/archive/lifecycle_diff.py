"""Compare deterministic answers before and after lifecycle transitions.

The interesting failures in this project have been state-transition failures, not ordinary query
failures. This probe captures the same logical queries, then re-runs them after
``flush + release + load`` and after ``compact``. It does not insert or mutate rows.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.diffcheck import Snapshot, aggregate_comparison, compare_snapshots
from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError


def _first_int(config: MilvusSetupConfig) -> str | None:
    return next((name for name, kind in config.scalar_fields.items() if kind == "int"), None)


def _probes(config: MilvusSetupConfig, limit: int, seed: int) -> dict[str, dict[str, Any]]:
    vector = [random.Random(seed).uniform(-1.0, 1.0) for _ in range(config.vector_fields[0].dimension)]
    integer = _first_int(config)
    probes: dict[str, dict[str, Any]] = {
        "vector": {
            "path": "/v2/vectordb/entities/search",
            "body": {
                "collectionName": config.collection,
                "data": [vector],
                "annsField": config.vector_fields[0].name,
                "limit": limit,
                "outputFields": ["id"],
                "searchParams": {"metric_type": config.vector_fields[0].metric, "params": {}},
                "consistencyLevel": "Strong",
            },
        },
    }
    if integer is not None:
        probes["filtered"] = {
            "path": "/v2/vectordb/entities/search",
            "body": {
                "collectionName": config.collection,
                "data": [vector],
                "annsField": config.vector_fields[0].name,
                "filter": f"{integer} >= 0",
                "limit": limit,
                "outputFields": ["id"],
                "searchParams": {"metric_type": config.vector_fields[0].metric, "params": {}},
                "consistencyLevel": "Strong",
            },
        }
        probes["scalar_query"] = {
            "path": "/v2/vectordb/entities/query",
            "body": {
                "collectionName": config.collection,
                "filter": f"{integer} >= 0",
                "outputFields": ["id"],
                "limit": 16384,
                "consistencyLevel": "Strong",
            },
        }
    probes["range"] = {
        "path": "/v2/vectordb/entities/search",
        "body": {
            "collectionName": config.collection,
            "data": [vector],
            "annsField": config.vector_fields[0].name,
            "limit": limit,
            "outputFields": ["id"],
            "searchParams": {
                "metric_type": config.vector_fields[0].metric,
                "params": {"radius": 0.0, "range_filter": 1.0},
            },
            "consistencyLevel": "Strong",
        },
    }
    if config.json_fields:
        json_field = config.json_fields[0]
        probes["json_null"] = {
            "path": "/v2/vectordb/entities/search",
            "body": {
                "collectionName": config.collection,
                "data": [vector],
                "annsField": config.vector_fields[0].name,
                "filter": f"{json_field} is null",
                "limit": limit,
                "outputFields": ["id"],
                "searchParams": {"metric_type": config.vector_fields[0].metric, "params": {}},
                "consistencyLevel": "Strong",
            },
        }
    if config.array_fields:
        array_field, element_kind = next(iter(config.array_fields.items()))
        literal = '"b"' if element_kind == "string" else "1"
        probes["array_contains"] = {
            "path": "/v2/vectordb/entities/search",
            "body": {
                "collectionName": config.collection,
                "data": [vector],
                "annsField": config.vector_fields[0].name,
                "filter": f"array_contains({array_field}, {literal})",
                "limit": limit,
                "outputFields": ["id"],
                "searchParams": {"metric_type": config.vector_fields[0].metric, "params": {}},
                "consistencyLevel": "Strong",
            },
        }
    if config.group_field is not None:
        probes["grouped"] = {
            "path": "/v2/vectordb/entities/search",
            "body": {
                "collectionName": config.collection,
                "data": [vector],
                "annsField": config.vector_fields[0].name,
                "limit": min(limit, 20),
                "outputFields": ["id"],
                "searchParams": {
                    "metric_type": config.vector_fields[0].metric,
                    "params": {},
                },
                "groupingField": config.group_field,
                "groupSize": 3,
                "strictGroupSize": True,
                "consistencyLevel": "Strong",
            },
        }
    return probes


def _run(client: MilvusRestClient, config: MilvusSetupConfig, probes: dict[str, dict[str, Any]]) -> dict[str, Snapshot]:
    result: dict[str, Snapshot] = {}
    for name, probe in probes.items():
        payload = client.post(probe["path"], probe["body"])
        result[name] = Snapshot.from_payload(name, payload)
    return result


def _reload(client: MilvusRestClient, config: MilvusSetupConfig, settle: float) -> None:
    for path in (
        "/v2/vectordb/collections/flush",
        "/v2/vectordb/collections/release",
        "/v2/vectordb/collections/load",
    ):
        client.post(path, {"dbName": config.database, "collectionName": config.collection})
        time.sleep(settle)


def _compact(client: MilvusRestClient, config: MilvusSetupConfig, settle: float) -> dict[str, Any]:
    reply = client.post(
        "/v2/vectordb/collections/compact",
        {"dbName": config.database, "collectionName": config.collection},
    )
    time.sleep(settle)
    return {"compaction_id": (reply.get("data") or {}).get("compactionID")}


def _stage(before: dict[str, Snapshot], after: dict[str, Snapshot]) -> dict[str, Any]:
    comparisons = [compare_snapshots(before[name], after[name]) for name in before]
    return aggregate_comparison(comparisons)


def main() -> int:
    parser = argparse.ArgumentParser(description="Lifecycle differential")
    parser.add_argument("--config", default="milvus_config_m4.json")
    parser.add_argument("--count", type=int, default=20, help="search limit (rows per probe)")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--settle", type=float, default=1.0)
    parser.add_argument("--report", default="output/lifecycle-diff.json")
    args = parser.parse_args()
    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    client = MilvusRestClient(config)
    try:
        client.post(
            "/v2/vectordb/collections/load",
            {"dbName": config.database, "collectionName": config.collection},
        )
        time.sleep(args.settle)
        probes = _probes(config, max(1, args.count), args.seed)
        before = _run(client, config, probes)
        _reload(client, config, args.settle)
        after_reload = _run(client, config, probes)
        compaction = _compact(client, config, args.settle)
        after_compact = _run(client, config, probes)
    except (MilvusSetupError, OSError, ValueError) as error:
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        return 1

    reload_report = _stage(before, after_reload)
    compact_report = _stage(before, after_compact)
    report = {
        "ok": reload_report["failures"] == 0 and compact_report["failures"] == 0,
        "collection": config.collection,
        "probes": sorted(probes),
        "flush_reload": reload_report,
        "compact": compact_report,
        "compaction": compaction,
    }
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "RESULT:",
        "OK" if report["ok"] else "FAIL",
        f"flush_reload_failures={reload_report['failures']}",
        f"compact_failures={compact_report['failures']}",
    )
    print(f"report: {path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
