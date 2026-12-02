"""Compare one nq>1 search with the same vectors sent one at a time.

This is a block-level differential, not a global ordering check: every block of the batch answer
must equal the answer for that vector alone. It stays meaningful for approximate indexes because
both requests use the same index and search parameters.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.diffcheck import Snapshot, aggregate_comparison, compare_nq
from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError


def _first_int(config: MilvusSetupConfig) -> str | None:
    return next((name for name, kind in config.scalar_fields.items() if kind == "int"), None)


def _search(
    client: MilvusRestClient,
    config: MilvusSetupConfig,
    vectors: list[list[float]],
    limit: int,
    filter_string: str | None,
) -> Snapshot:
    body = {
        "dbName": config.database,
        "collectionName": config.collection,
        "data": vectors,
        "annsField": config.vector_fields[0].name,
        "limit": limit,
        "outputFields": ["id"],
        "searchParams": {"metric_type": config.vector_fields[0].metric, "params": {}},
        "consistencyLevel": "Strong",
    }
    if filter_string is not None:
        body["filter"] = filter_string
    return Snapshot.from_payload("batch" if len(vectors) > 1 else "single", client.post(
        "/v2/vectordb/entities/search", body
    ))


def main() -> int:
    parser = argparse.ArgumentParser(description="nq block differential")
    parser.add_argument("--config", default="milvus_config_m4.json")
    parser.add_argument("--nq", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--report", default="output/nq-block-diff.json")
    args = parser.parse_args()
    if args.nq < 2:
        parser.error("--nq must be >= 2")
    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    client = MilvusRestClient(config)
    integer = _first_int(config)
    filters = [None] + ([f"{integer} >= 0"] if integer is not None else [])
    all_comparisons = []
    try:
        client.post(
            "/v2/vectordb/collections/load",
            {"dbName": config.database, "collectionName": config.collection},
        )
        for round_index in range(args.rounds):
            rng = random.Random(args.seed + round_index)
            vectors = [
                [rng.uniform(-1.0, 1.0) for _ in range(config.vector_fields[0].dimension)]
                for _ in range(args.nq)
            ]
            for filter_string in filters:
                batch = _search(client, config, vectors, args.limit, filter_string)
                singles = tuple(
                    _search(client, config, [vector], args.limit, filter_string)
                    for vector in vectors
                )
                comparisons = compare_nq(batch, singles)
                all_comparisons.extend(comparisons)
    except (MilvusSetupError, OSError, ValueError) as error:
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        return 1
    summary = aggregate_comparison(all_comparisons)
    report = {
        "ok": summary["failures"] == 0,
        "nq": args.nq,
        "rounds": args.rounds,
        "limit": args.limit,
        **summary,
    }
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "RESULT:",
        "OK" if report["ok"] else "FAIL",
        f"checks={summary['checks']}",
        f"failures={summary['failures']}",
        f"order_changed={summary['order_changed']}",
    )
    print(f"report: {path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
