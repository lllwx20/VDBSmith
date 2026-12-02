"""Search-parameter acceptance/rejection matrix.

The search-chaos generator produces legal combinations. This probe complements it with the
boundary forms the generator should not emit: too-small `ef`, invalid `refine_k`, a lone
`range_filter`, reversed range pairs, and type coercion. Accepted-but-suspicious forms are
reported separately so they can be triaged instead of silently becoming expectations.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import MilvusSetupConfig

CASES: tuple[tuple[str, dict, int, str], ...] = (
    ("baseline", {}, 0, ""),
    ("ef_below_limit", {"ef": 1}, 2042, "ef below top-k is rejected by the search worker"),
    ("ef_zero", {"ef": 0}, 2042, ""),
    ("ef_negative", {"ef": -1}, 2042, ""),
    ("ef_string", {"ef": "64"}, 0, "suspicious: numeric string accepted"),
    ("ef_huge", {"ef": 1000000}, 0, "large ef is accepted"),
    ("ef_bool", {"ef": True}, 2042, "bool is treated as a tiny integer"),
    ("refine_zero", {"refine_k": 0}, 2042, ""),
    ("refine_negative", {"refine_k": -1}, 2042, ""),
    ("range_reversed", {"radius": 1.0, "range_filter": 0.0}, 2042, ""),
    ("range_filter_only", {"range_filter": 0.0}, 1100, "range_filter needs radius"),
    ("radius_string", {"radius": "x"}, 2001, "delegator parse failure"),
    ("unknown_param", {"nonsense_param": 1}, 0, "unknown parameters are accepted"),
    ("nprobe_zero", {"nprobe": 0}, 0, "nprobe is irrelevant to AUTOINDEX/HNSW"),
    ("nprobe_negative", {"nprobe": -1}, 0, "nprobe is irrelevant to AUTOINDEX/HNSW"),
    ("nprobe_string", {"nprobe": "16"}, 0, "nprobe is irrelevant to AUTOINDEX/HNSW"),
    ("search_list_zero", {"search_list": 0}, 0, "search_list is irrelevant to this index"),
    ("search_list_negative", {"search_list": -1}, 0, "search_list is irrelevant to this index"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Search-parameter matrix")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "milvus_config_m4.json"))
    parser.add_argument("--report", default="output/search-param-matrix.json")
    args = parser.parse_args()
    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    headers = {"Content-Type": "application/json"}
    if config.token:
        headers["Authorization"] = f"Bearer {config.token}"
    dimension = config.dimension

    def search(params: dict) -> dict:
        body = {
            "dbName": config.database,
            "collectionName": config.collection,
            "data": [[0.0] * dimension],
            "annsField": config.vector_field,
            "limit": 5,
            "outputFields": ["id"],
            "searchParams": {"metric_type": config.metric, "params": params},
        }
        request = urllib.request.Request(
            f"{config.uri}/v2/vectordb/entities/search",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=config.timeout) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as error:
            return json.loads(error.read().decode())

    results = []
    failed = False
    warnings = 0
    for name, params, expected, note in CASES:
        try:
            payload = search(params)
            actual = int(payload.get("code", 0))
            ok = actual == expected
            if not ok:
                failed = True
            if note.startswith("suspicious"):
                warnings += 1
            results.append(
                {
                    "name": name,
                    "params": params,
                    "expected_code": expected,
                    "actual_code": actual,
                    "ok": ok,
                    "note": note,
                }
            )
            print(f"{'OK' if ok else 'FAIL'} {name}: expected={expected} actual={actual} {note}")
        except (OSError, ValueError) as error:
            failed = True
            results.append({"name": name, "params": params, "error": str(error), "ok": False})
            print(f"FAIL {name}: {error}", file=sys.stderr)
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"ok": not failed, "warnings": warnings, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"RESULT: {'OK' if not failed else 'FAIL'} warnings={warnings}")
    print(f"report: {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
