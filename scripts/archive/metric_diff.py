"""Metric differential on the same normalized data: COSINE vs IP vs L2.

With unit vectors, all three rankings are equivalent:
``IP = dot``, ``COSINE = dot``, and ``L2 = 2 - 2 * dot``. That gives the differential two strong
oracles: the top-k id/order must agree, and the scores returned by the three indexes must satisfy
those identities. Range searches must also select the same rows after the corresponding threshold
transformation.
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

from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError

METRICS = ("COSINE", "IP", "L2")


def _create(client: MilvusRestClient, config: MilvusSetupConfig, name: str, metric: str, dimension: int) -> None:
    client.post("/v2/vectordb/collections/drop", {"dbName": config.database, "collectionName": name})
    reply = client.post(
        "/v2/vectordb/collections/create",
        {
            "dbName": config.database,
            "collectionName": name,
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
                {
                    "fieldName": "embedding",
                    "indexName": "embedding_idx",
                    "metricType": metric,
                    "indexType": "FLAT",
                }
            ],
        },
    )
    if reply.get("code", 0) != 0:
        raise MilvusSetupError(f"create {name}: {reply}")


def _unit(rng: random.Random, dimension: int) -> list[float]:
    vector = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _insert(client: MilvusRestClient, config: MilvusSetupConfig, name: str, rows: list[dict[str, Any]]) -> None:
    for start in range(0, len(rows), 200):
        reply = client.post(
            "/v2/vectordb/entities/insert",
            {"dbName": config.database, "collectionName": name, "data": rows[start : start + 200]},
        )
        if reply.get("code", 0) != 0:
            raise MilvusSetupError(f"insert {name}: {reply}")


def _search(
    client: MilvusRestClient,
    config: MilvusSetupConfig,
    name: str,
    metric: str,
    vector: list[float],
    limit: int,
    params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    reply = client.post(
        "/v2/vectordb/entities/search",
        {
            "dbName": config.database,
            "collectionName": name,
            "data": [vector],
            "annsField": "embedding",
            "limit": limit,
            "outputFields": ["id"],
            "searchParams": {"metric_type": metric, "params": params or {}},
            "consistencyLevel": "Strong",
        },
    )
    data = reply.get("data")
    return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []


def _range_params(metric: str) -> dict[str, float]:
    # Choose cosine >= 0.0. IP is the same for unit vectors; L2 = 2 - 2*cos <= 2.0.
    if metric == "L2":
        return {"radius": 2.0, "range_filter": 0.0}
    return {"radius": 0.0, "range_filter": 1.0}


def main() -> int:
    parser = argparse.ArgumentParser(description="COSINE/IP/L2 metric differential")
    parser.add_argument("--config", default="milvus_config_m4.json")
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--keep", action="store_true", help="keep the temporary collections")
    parser.add_argument("--report", default="output/metric-diff.json")
    args = parser.parse_args()
    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    client = MilvusRestClient(config)
    names = {metric: f"vdbfuzz_metric_{metric.lower()}" for metric in METRICS}
    rng = random.Random(61)
    rows: list[dict[str, Any]] = []
    for index in range(args.rows):
        vector = _unit(rng, args.dimension)
        rows.append(
            {
                "id": index,
                "embedding": vector,
                "doc_id": index % 17,
                "price": index % 101,
                "category": f"metric-{index % 7}",
            }
        )
    problems: list[str] = []
    reports: dict[str, Any] = {}
    try:
        for metric in METRICS:
            name = names[metric]
            _create(client, config, name, metric, args.dimension)
            _insert(client, config, name, rows)
            client.post("/v2/vectordb/collections/flush", {"dbName": config.database, "collectionName": name})
            client.post("/v2/vectordb/collections/load", {"dbName": config.database, "collectionName": name})
        time.sleep(1.0)
        metric_reports: list[dict[str, Any]] = []
        for round_index in range(args.rounds):
            query = _unit(random.Random(1000 + round_index), args.dimension)
            results = {
                metric: _search(client, config, names[metric], metric, query, args.limit)
                for metric in METRICS
            }
            id_sets = {metric: {row.get("id") for row in rows} for metric, rows in results.items()}
            if not (id_sets["COSINE"] == id_sets["IP"] == id_sets["L2"]):
                problems.append(f"round {round_index}: top-k id sets differ: {id_sets}")
            cosine = {row["id"]: float(row["distance"]) for row in results["COSINE"]}
            ip = {row["id"]: float(row["distance"]) for row in results["IP"]}
            l2 = {row["id"]: float(row["distance"]) for row in results["L2"]}
            common = set(cosine) & set(ip) & set(l2)
            max_ip_delta = max((abs(cosine[key] - ip[key]) for key in common), default=0.0)
            max_l2_delta = max((abs(l2[key] - (2.0 - 2.0 * cosine[key])) for key in common), default=0.0)
            if max_ip_delta > 1e-4:
                problems.append(f"round {round_index}: COSINE/IP score delta {max_ip_delta}")
            if max_l2_delta > 1e-4:
                problems.append(f"round {round_index}: L2 identity delta {max_l2_delta}")
            metric_reports.append(
                {
                    "round": round_index,
                    "ids": {metric: sorted(value) for metric, value in id_sets.items()},
                    "max_cosine_ip_delta": max_ip_delta,
                    "max_l2_identity_delta": max_l2_delta,
                }
            )

        query = _unit(random.Random(999), args.dimension)
        range_results = {
            metric: _search(
                client,
                config,
                names[metric],
                metric,
                query,
                limit=16384,
                params=_range_params(metric),
            )
            for metric in METRICS
        }
        range_ids = {metric: {row.get("id") for row in rows} for metric, rows in range_results.items()}
        if not (range_ids["COSINE"] == range_ids["IP"] == range_ids["L2"]):
            problems.append(f"range id sets differ: { {m: len(v) for m, v in range_ids.items()} }")
        reports = {
            "ok": not problems,
            "rows": args.rows,
            "dimension": args.dimension,
            "rounds": metric_reports,
            "range_counts": {metric: len(values) for metric, values in range_ids.items()},
            "problems": problems,
        }
    except (MilvusSetupError, OSError, ValueError) as error:
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        return 1
    finally:
        if not args.keep:
            for name in names.values():
                try:
                    client.post(
                        "/v2/vectordb/collections/drop",
                        {"dbName": config.database, "collectionName": name},
                    )
                except MilvusSetupError:
                    pass
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(
        "RESULT:",
        "OK" if reports["ok"] else "FAIL",
        f"range_counts={reports['range_counts']}",
        f"problems={len(reports['problems'])}",
    )
    print(f"report: {path}")
    return 0 if reports["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
