"""Compare JSON/Array predicates on the search and scalar-query endpoints.

The JSON/Array probe established the predicates on `/entities/query`; this probe checks that the
same predicates filter the search endpoint identically. The search answer may be approximate in
ordering, so the assertion is a subset plus a cap, not an ordering comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError

PREDICATES: tuple[str, ...] = (
    'meta["color"] == "red"',
    'meta is null',
    'array_contains(tags, "a")',
    'array_contains(tags, "b")',
    "array_length(tags) == 2",
    "array_length(tags) == 1",
    'tags[0] == "a"',
    "nums[0] == 0",
    "nums[0] >= 0",
    'array_contains(tags, "b") && meta["n"] >= 0',
)


def main() -> int:
    parser = argparse.ArgumentParser(description="JSON/Array search-vs-query probe")
    parser.add_argument("--config", default="milvus_config_matrix_json_array.json")
    parser.add_argument("--report", default="output/json-array-search-probe.json")
    args = parser.parse_args()
    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    client = MilvusRestClient(config)
    vector = [0.0] * config.dimension
    results = []
    problems = 0
    try:
        client.post("/v2/vectordb/collections/load", {"collectionName": config.collection})
        for predicate in PREDICATES:
            query_payload = client.post(
                "/v2/vectordb/entities/query",
                {
                    "collectionName": config.collection,
                    "filter": predicate,
                    "outputFields": ["id"],
                    "limit": 16384,
                },
            )
            search_payload = client.post(
                "/v2/vectordb/entities/search",
                {
                    "collectionName": config.collection,
                    "data": [vector],
                    "annsField": config.vector_field,
                    "filter": predicate,
                    "limit": 16384,
                    "outputFields": ["id"],
                    "searchParams": {"metric_type": config.metric, "params": {}},
                },
            )
            query_ids = {row["id"] for row in (query_payload.get("data") or [])}
            search_ids = {row["id"] for row in (search_payload.get("data") or [])}
            outside = sorted(search_ids - query_ids)
            ok = not outside
            results.append(
                {
                    "predicate": predicate,
                    "query_rows": len(query_ids),
                    "search_rows": len(search_ids),
                    "outside": outside[:5],
                    "ok": ok,
                }
            )
            print(f"{'OK' if ok else 'FAIL'} {predicate}: query={len(query_ids)} search={len(search_ids)}")
            problems += 0 if ok else 1
    except MilvusSetupError as error:
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        return 1
    report = {"ok": problems == 0, "problems": problems, "results": results}
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"RESULT: {'OK' if problems == 0 else 'FAIL'} problems={problems}")
    print(f"report: {path}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
