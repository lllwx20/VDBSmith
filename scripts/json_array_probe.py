"""Probe JSON and Array columns on a prepared collection.

Computes the expected counts from the stored rows first, then checks the server's JSON path,
`array_contains`, `array_length`, and indexed array-element predicates. This is a targeted probe
for the config-driven JSON/Array dataset; the main generator does not yet draw these expressions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError


def main() -> int:
    parser = argparse.ArgumentParser(description="JSON/Array predicate probe")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "milvus_config_matrix_json_array.json"))
    parser.add_argument("--report", default="output/json-array-probe.json")
    args = parser.parse_args()
    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    client = MilvusRestClient(config)
    try:
        rows = client.post(
            "/v2/vectordb/entities/query",
            {
                "collectionName": config.collection,
                "filter": "id >= 0",
                "outputFields": ["id", *config.json_fields, *config.array_fields],
                "limit": 16384,
                "consistencyLevel": "Strong",
            },
        ).get("data") or []
    except MilvusSetupError as error:
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        return 1

    def count(expression: str) -> int:
        payload = client.post(
            "/v2/vectordb/entities/query",
            {
                "collectionName": config.collection,
                "filter": expression,
                "outputFields": ["count(*)"],
                "limit": 1,
                "consistencyLevel": "Strong",
            },
        )
        return int((payload.get("data") or [{}])[0].get("count(*)", -1))

    checks = [
        ('meta["color"] == "red"', sum(1 for row in rows if (row.get("meta") or {}).get("color") == "red")),
        ("meta is null", sum(1 for row in rows if row.get("meta") is None)),
        ('meta["n"] >= 0', sum(1 for row in rows if isinstance((row.get("meta") or {}).get("n"), int))),
        ('array_contains(tags, "a")', sum(1 for row in rows if "a" in (row.get("tags") or []))),
        ('array_contains(tags, "b")', sum(1 for row in rows if "b" in (row.get("tags") or []))),
        ("array_length(tags) == 2", sum(1 for row in rows if len(row.get("tags") or []) == 2)),
        ("array_length(tags) == 1", sum(1 for row in rows if len(row.get("tags") or []) == 1)),
        ('tags[0] == "a"', sum(1 for row in rows if (row.get("tags") or [""])[0] == "a")),
        ("nums[0] == 0", sum(1 for row in rows if (row.get("nums") or [-1])[0] == 0)),
        ("nums[0] >= 0", sum(1 for row in rows if (row.get("nums") or [-1])[0] >= 0)),
    ]
    results = []
    failed = False
    for expression, expected in checks:
        actual = count(expression)
        ok = actual == expected
        results.append({"filter": expression, "expected": expected, "actual": actual, "ok": ok})
        print(f"{'OK' if ok else 'FAIL'} {expression}: expected={expected} actual={actual}")
        failed = failed or not ok

    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"ok": not failed, "rows": len(rows), "checks": results}, indent=2), encoding="utf-8")
    print(f"report: {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
