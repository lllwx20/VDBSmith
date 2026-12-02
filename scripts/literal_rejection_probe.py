"""Literal edge/rejection matrix.

Valid-but-awkward literals and deliberately invalid literals are kept in one table, because the
expected outcome differs: an overlong string or `in []` is a successful empty result, while a
type mismatch or unterminated quote must be rejected. This is the companion to the literal-chaos
generation axis.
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

from vdbsmith.milvus_setup import MilvusSetupConfig, MilvusSetupError

CASES: tuple[tuple[str, str, int], ...] = (
    ("overlong_varchar", 'category == "' + "x" * 200 + '"', 0),
    ("wrong_scalar_type", 'price == "not_an_int"', 1100),
    ("int64_overflow", "price == 9223372036854775808", 1100),
    ("unterminated_quote", 'category == "unterminated', 1100),
    ("trailing_backslash", 'category == "abc\\\\"', 0),
    ("empty_in_list", "price in []", 0),
    ("wrong_in_element_type", 'price in ["a"]', 1100),
    ("unicode_literal", 'category == "中文😀"', 0),
    ("nul_escape", 'category == "\\u0000"', 0),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Literal edge/rejection matrix")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "milvus_config_m4.json"))
    parser.add_argument("--report", default="output/literal-rejection-probe.json")
    args = parser.parse_args()
    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    headers = {"Content-Type": "application/json"}
    if config.token:
        headers["Authorization"] = f"Bearer {config.token}"

    def query(expression: str) -> dict:
        body = {
            "dbName": config.database,
            "collectionName": config.collection,
            "filter": expression,
            "outputFields": ["id"],
            "limit": 1,
        }
        request = urllib.request.Request(
            f"{config.uri}/v2/vectordb/entities/query",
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
    for name, expression, expected in CASES:
        try:
            payload = query(expression)
            code = int(payload.get("code", 0))
            rows = payload.get("data") if isinstance(payload.get("data"), list) else None
            ok = code == expected
            results.append(
                {
                    "name": name,
                    "filter": expression,
                    "expected_code": expected,
                    "actual_code": code,
                    "rows": len(rows) if rows is not None else None,
                    "ok": ok,
                }
            )
            print(f"{'OK' if ok else 'FAIL'} {name}: expected={expected} actual={code}")
            failed = failed or not ok
        except (OSError, ValueError, MilvusSetupError) as error:
            # A transport failure is not evidence about this literal.
            results.append({"name": name, "filter": expression, "error": str(error), "ok": False})
            print(f"FAIL {name}: {error}", file=sys.stderr)
            failed = True
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"ok": not failed, "results": results}, indent=2), encoding="utf-8")
    print(f"report: {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
