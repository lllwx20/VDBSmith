"""Compare the same logical data under FLAT and AUTOINDEX.

The top-k comparison is a recall report (approximate search is allowed to miss exact neighbours);
the range comparison is exact, because a two-sided range over the same filtered rows should return
the same id set from both indexes. The pair is prepared from one base config, so both collections
get identical generated rows.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.diffcheck import Snapshot, aggregate_comparison, compare_snapshots
from vdbsmith.milvus_setup import (
    MilvusDataPreparer,
    MilvusRestClient,
    MilvusSetupConfig,
    MilvusSetupError,
)


def _config(base: dict[str, Any], collection: str, index_type: str) -> MilvusSetupConfig:
    data = copy.deepcopy(base)
    dataset = data["dataset"]
    dataset["collection"] = collection
    dataset["vector_fields"][0]["index_type"] = index_type
    # Text functions are orthogonal to the index comparison and double the preparation cost.
    dataset["text_fields"] = []
    return MilvusSetupConfig.from_dict(data)


def _search(client: MilvusRestClient, config: MilvusSetupConfig, vector: list[float], filter_string: str | None = None) -> Snapshot:
    body = {
        "dbName": config.database,
        "collectionName": config.collection,
        "data": [vector],
        "annsField": config.vector_fields[0].name,
        "limit": 20,
        "outputFields": ["id"],
        "searchParams": {"metric_type": config.vector_fields[0].metric, "params": {}},
        "consistencyLevel": "Strong",
    }
    if filter_string:
        body["filter"] = filter_string
    return Snapshot.from_payload(config.collection, client.post("/v2/vectordb/entities/search", body))


def _range(client: MilvusRestClient, config: MilvusSetupConfig, vector: list[float], filter_string: str) -> Snapshot:
    return Snapshot.from_payload(
        config.collection,
        client.post(
            "/v2/vectordb/entities/search",
            {
                "dbName": config.database,
                "collectionName": config.collection,
                "data": [vector],
                "annsField": config.vector_fields[0].name,
                "filter": filter_string,
                "limit": 16384,
                "outputFields": ["id"],
                "searchParams": {
                    "metric_type": config.vector_fields[0].metric,
                    "params": {"radius": 0.0, "range_filter": 1.0},
                },
                "consistencyLevel": "Strong",
            },
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="FLAT vs AUTOINDEX differential")
    parser.add_argument("--base-config", default="milvus_config_m4.json")
    parser.add_argument("--flat-collection", default="vdbfuzz_idx_flat")
    parser.add_argument("--auto-collection", default="vdbfuzz_idx_auto")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--prepare", action="store_true", help="drop and prepare both collections")
    parser.add_argument("--keep", action="store_true", help="keep the temporary collections")
    parser.add_argument("--report", default="output/index-metric-diff.json")
    args = parser.parse_args()
    base = json.loads(Path(args.base_config).read_text(encoding="utf-8-sig"))
    flat = _config(base, args.flat_collection, "FLAT")
    auto = _config(base, args.auto_collection, "AUTOINDEX")
    client = MilvusRestClient(flat)
    try:
        if args.prepare:
            for config in (flat, auto):
                if client.post(
                    "/v2/vectordb/collections/has",
                    {"dbName": config.database, "collectionName": config.collection},
                ).get("data", {}).get("has"):
                    client.post(
                        "/v2/vectordb/collections/drop",
                        {"dbName": config.database, "collectionName": config.collection},
                    )
                MilvusDataPreparer(config).prepare()
                time.sleep(1.0)
        for config in (flat, auto):
            client.post(
                "/v2/vectordb/collections/load",
                {"dbName": config.database, "collectionName": config.collection},
            )
        time.sleep(1.0)
        rng = random.Random(args.seed)
        recalls: list[float] = []
        for _ in range(args.rounds):
            vector = [rng.uniform(-1.0, 1.0) for _ in range(flat.vector_fields[0].dimension)]
            exact = _search(client, flat, vector)
            approx = _search(client, auto, vector)
            exact_ids = set(exact.ids())
            approx_ids = set(approx.ids())
            recalls.append(len(exact_ids & approx_ids) / max(1, len(exact_ids)))
        integer = next((name for name, kind in flat.scalar_fields.items() if kind == "int"), None)
        filter_string = f"{integer} >= 0" if integer is not None else "id >= 0"
        vector = [0.5] * flat.vector_fields[0].dimension
        exact_range = _range(client, flat, vector, filter_string)
        approx_range = _range(client, auto, vector, filter_string)
        range_comparison = compare_snapshots(exact_range, approx_range)
        result = {
            "ok": range_comparison.ok,
            "rounds": args.rounds,
            "recall_min": min(recalls),
            "recall_mean": sum(recalls) / len(recalls),
            "range": aggregate_comparison([range_comparison]),
        }
    except (MilvusSetupError, OSError, ValueError) as error:
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        return 1
    finally:
        if args.prepare and not args.keep:
            for config in (flat, auto):
                try:
                    client.post(
                        "/v2/vectordb/collections/drop",
                        {"dbName": config.database, "collectionName": config.collection},
                    )
                except MilvusSetupError:
                    pass
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        "RESULT:",
        "OK" if result["ok"] else "FAIL",
        f"recall_min={result['recall_min']:.3f}",
        f"range_failures={result['range']['failures']}",
    )
    print(f"report: {path}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
