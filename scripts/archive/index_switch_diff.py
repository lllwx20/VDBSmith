"""Switch the index on one collection and compare the same logical queries.

This is the same-collection complement to ``index_metric_diff.py``: the data never changes, only
the index type on ``embedding``. FLAT before and FLAT after the switch must agree exactly; FLAT vs
AUTOINDEX is reported as recall for top-k and as an exact id-set comparison for two-sided range.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.diffcheck import Snapshot, compare_snapshots
from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError

COLLECTION = "vdbfuzz_index_switch"
INDEX_NAME = "embedding_idx"


def _post(client: MilvusRestClient, path: str, body: dict[str, Any]) -> dict[str, Any]:
    reply = client.post(path, body)
    if reply.get("code", 0) != 0:
        raise MilvusSetupError(f"{path}: {reply.get('code')} {reply.get('message')}")
    return reply


def _create(client: MilvusRestClient, config: MilvusSetupConfig, dimension: int) -> None:
    _post(client, "/v2/vectordb/collections/drop", {"dbName": config.database, "collectionName": COLLECTION})
    _post(
        client,
        "/v2/vectordb/collections/create",
        {
            "dbName": config.database,
            "collectionName": COLLECTION,
            "schema": {
                "autoId": False,
                "enabledDynamicField": False,
                "fields": [
                    {"fieldName": "id", "dataType": "Int64", "isPrimary": True},
                    {"fieldName": "embedding", "dataType": "FloatVector", "elementTypeParams": {"dim": dimension}},
                    {"fieldName": "doc_id", "dataType": "Int64"},
                    {"fieldName": "price", "dataType": "Int64"},
                    {"fieldName": "category", "dataType": "VarChar", "elementTypeParams": {"max_length": 64}},
                ],
            },
            "indexParams": [
                {"fieldName": "embedding", "indexName": INDEX_NAME, "metricType": "COSINE", "indexType": "FLAT"}
            ],
        },
    )


def _switch(client: MilvusRestClient, config: MilvusSetupConfig, index_type: str) -> None:
    _post(
        client,
        "/v2/vectordb/collections/release",
        {"dbName": config.database, "collectionName": COLLECTION},
    )
    time.sleep(1.0)
    _post(
        client,
        "/v2/vectordb/indexes/drop",
        {"dbName": config.database, "collectionName": COLLECTION, "indexName": INDEX_NAME},
    )
    _post(
        client,
        "/v2/vectordb/indexes/create",
        {
            "dbName": config.database,
            "collectionName": COLLECTION,
            "indexParams": [
                {"fieldName": "embedding", "indexName": INDEX_NAME, "metricType": "COSINE", "indexType": index_type}
            ],
        },
    )
    for path in ("/v2/vectordb/collections/release", "/v2/vectordb/collections/load"):
        _post(client, path, {"dbName": config.database, "collectionName": COLLECTION})
        time.sleep(1.0)


def _unit(rng: random.Random, dimension: int) -> list[float]:
    vector = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _search(
    client: MilvusRestClient,
    config: MilvusSetupConfig,
    vector: list[float],
    filter_string: str | None,
    limit: int,
    params: dict[str, Any] | None = None,
) -> Snapshot:
    body = {
        "dbName": config.database,
        "collectionName": COLLECTION,
        "data": [vector],
        "annsField": "embedding",
        "limit": limit,
        "outputFields": ["id"],
        "searchParams": {"metric_type": "COSINE", "params": params or {}},
        "consistencyLevel": "Strong",
    }
    if filter_string:
        body["filter"] = filter_string
    return Snapshot.from_payload("search", client.post("/v2/vectordb/entities/search", body))


def _query(client: MilvusRestClient, config: MilvusSetupConfig, filter_string: str) -> Snapshot:
    return Snapshot.from_payload(
        "query",
        client.post(
            "/v2/vectordb/entities/query",
            {
                "dbName": config.database,
                "collectionName": COLLECTION,
                "filter": filter_string,
                "outputFields": ["id"],
                "limit": 16384,
                "consistencyLevel": "Strong",
            },
        ),
    )


def _snapshot_set(client: MilvusRestClient, config: MilvusSetupConfig, vectors: list[list[float]]) -> dict[str, Snapshot]:
    vector = vectors[0]
    return {
        "topk": _search(client, config, vector, None, 20),
        "filtered": _search(client, config, vector, "price < 50", 20),
        "range": _search(
            client,
            config,
            vector,
            None,
            16384,
            {"radius": 0.0, "range_filter": 1.0},
        ),
        "scalar": _query(client, config, "price < 50"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Same-collection FLAT/AUTOINDEX switch differential")
    parser.add_argument("--config", default="milvus_config_m4.json")
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--keep", action="store_true", help="keep the temporary collection")
    parser.add_argument("--report", default="output/index-switch-diff.json")
    args = parser.parse_args()
    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    client = MilvusRestClient(config)
    rng = random.Random(args.seed)
    queries = [_unit(rng, args.dimension) for _ in range(2)]
    rows = []
    for index in range(args.rows):
        rows.append(
            {
                "id": index,
                "embedding": _unit(rng, args.dimension),
                "doc_id": index % 13,
                "price": index % 100,
                "category": f"switch-{index % 5}",
            }
        )
    try:
        _create(client, config, args.dimension)
        for start in range(0, len(rows), 200):
            _post(
                client,
                "/v2/vectordb/entities/insert",
                {"dbName": config.database, "collectionName": COLLECTION, "data": rows[start : start + 200]},
            )
        _post(client, "/v2/vectordb/collections/flush", {"dbName": config.database, "collectionName": COLLECTION})
        _post(client, "/v2/vectordb/collections/load", {"dbName": config.database, "collectionName": COLLECTION})
        time.sleep(1.0)
        flat_before = _snapshot_set(client, config, queries)
        _switch(client, config, "AUTOINDEX")
        auto = _snapshot_set(client, config, queries)
        _switch(client, config, "FLAT")
        flat_after = _snapshot_set(client, config, queries)
    except (MilvusSetupError, OSError, ValueError) as error:
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        return 1
    finally:
        if not args.keep:
            try:
                client.post(
                    "/v2/vectordb/collections/drop",
                    {"dbName": config.database, "collectionName": COLLECTION},
                )
            except MilvusSetupError:
                pass

    report: dict[str, Any] = {"ok": True, "probes": {}}
    for name in flat_before:
        stable = compare_snapshots(flat_before[name], flat_after[name])
        report["probes"][name] = {
            "flat_stable": stable.ok,
            "flat_missing": list(stable.missing[:10]),
            "flat_extra": list(stable.extra[:10]),
        }
        if not stable.ok:
            report["ok"] = False
    for name in ("topk", "filtered"):
        exact_ids = set(flat_before[name].ids())
        auto_ids = set(auto[name].ids())
        report["probes"][name]["recall"] = len(exact_ids & auto_ids) / max(1, len(exact_ids))
    range_stable = compare_snapshots(flat_before["range"], auto["range"])
    report["probes"]["range"].update(
        {
            "auto_same_ids": range_stable.ok,
            "auto_missing": list(range_stable.missing[:10]),
            "auto_extra": list(range_stable.extra[:10]),
        }
    )
    if not range_stable.ok:
        report["ok"] = False
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "RESULT:",
        "OK" if report["ok"] else "FAIL",
        f"topk_recall={report['probes']['topk']['recall']:.3f}",
        f"filtered_recall={report['probes']['filtered']['recall']:.3f}",
        f"range_same={report['probes']['range']['auto_same_ids']}",
    )
    print(f"report: {path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
