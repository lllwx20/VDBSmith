"""Probe Qdrant facet semantics on a throwaway collection.

Run:

    python scripts/probe_qdrant_facet.py
    python scripts/probe_qdrant_facet.py --target http://127.0.0.1:6333 --api-key ...

Output: ``output/qdrant_facet_probe.json`` plus a readable summary. It creates and drops one
temporary collection; the facts here are the ones the facet oracle depends on: positive default
limit, exact flag, filter behavior, bool/nested-null/array values, and a repeated-request check.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.backends import resolve_backend

DEFAULT_TARGET = "http://127.0.0.1:6333"


def call(base: str, api_key: str, method: str, path: str, body: dict | None = None) -> tuple[int | None, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["api-key"] = api_key
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = Request(f"{base.rstrip('/')}{path}", data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=30) as response:
            raw = response.read()
            status: int | None = response.status
    except HTTPError as error:
        raw = error.read()
        status = error.code
    except (URLError, TimeoutError, OSError) as error:
        return None, {"transport_error": str(error)}
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        parsed = {"raw": raw.decode("utf-8", errors="replace")}
    return status, parsed


def error_message(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    status = payload.get("status")
    if isinstance(status, dict):
        return status.get("error")
    return None


def hits(payload: Any) -> list[dict]:
    result = payload.get("result") if isinstance(payload, dict) else None
    value = result.get("hits") if isinstance(result, dict) else None
    return value if isinstance(value, list) else []


def summarize(payload: Any) -> dict:
    buckets = hits(payload)
    return {
        "hits": buckets[:8],
        "hit_count": len(buckets),
        "count_sum": sum(
            bucket.get("count", 0)
            for bucket in buckets
            if isinstance(bucket.get("count"), int) and not isinstance(bucket.get("count"), bool)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=None)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    if args.config:
        document = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        runtime = resolve_backend(str(document.get("vdb") or "qdrant"))
        if runtime is None:
            parser.error(f"unknown backend in {args.config}")
        config = runtime.parse_config(document)
        args.target = args.target or runtime.target(config)
        args.api_key = args.api_key or runtime.headers(config).get("api-key", "")
    base = (args.target or DEFAULT_TARGET).rstrip("/")
    collection = f"vdbfuzz_facet_probe_{int(time.time())}"
    report: list[dict[str, Any]] = []

    def probe(name: str, body: dict) -> tuple[int | None, Any]:
        status, payload = call(base, args.api_key, "POST", f"/collections/{collection}/facet", body)
        record = {
            "probe": name,
            "body": body,
            "status": status,
            "message": error_message(payload),
        }
        if status == 200:
            record.update(summarize(payload))
        report.append(record)
        print(f"{name:30s} status={status} {error_message(payload) or ''}"[:180])
        return status, payload

    try:
        status, payload = call(
            base, args.api_key, "PUT", f"/collections/{collection}",
            {"vectors": {"size": 4, "distance": "Cosine"}},
        )
        report.append({"probe": "create_collection", "status": status, "message": error_message(payload)})
        points = [
            {"id": 1, "vector": [1, 0, 0, 0], "payload": {"tag": ["a", "b"], "flag": True, "maybe": "x", "score": 1}},
            {"id": 2, "vector": [0, 1, 0, 0], "payload": {"tag": ["a", "c"], "flag": False, "maybe": None, "score": 2}},
            {"id": 3, "vector": [0, 0, 1, 0], "payload": {"tag": [], "flag": True, "score": 2}},
            {"id": 4, "vector": [0, 0, 0, 1], "payload": {"tag": ["b"], "flag": True, "maybe": "x", "score": 3}},
            {"id": 5, "vector": [1, 1, 0, 0], "payload": {"tag": ["a"], "flag": False, "maybe": None, "score": 1}},
        ]
        status, payload = call(
            base, args.api_key, "PUT", f"/collections/{collection}/points?wait=true", {"points": points}
        )
        report.append({"probe": "upsert", "status": status, "message": error_message(payload)})
        for field, schema in (("tag", "keyword"), ("flag", "bool"), ("maybe", "keyword"), ("score", "integer")):
            status, payload = call(
                base, args.api_key, "PUT", f"/collections/{collection}/index?wait=true",
                {"field_name": field, "field_schema": schema},
            )
            report.append(
                {"probe": f"index_{field}", "status": status, "message": error_message(payload)}
            )

        probe("default_limit", {"key": "score"})
        probe("limit_one", {"key": "score", "limit": 1})
        probe("limit_zero", {"key": "score", "limit": 0})
        probe("limit_negative", {"key": "score", "limit": -1})
        probe("limit_large", {"key": "score", "limit": 1000})
        probe("unknown_key", {"key": "__missing__", "limit": 10})
        probe("exact_true", {"key": "score", "limit": 100, "exact": True})
        probe("exact_false", {"key": "score", "limit": 100, "exact": False})
        probe("bool_key", {"key": "flag", "limit": 10})
        probe("array_key", {"key": "tag", "limit": 10})
        probe("nullable_key", {"key": "maybe", "limit": 10})
        probe(
            "filter_facet_field",
            {"key": "score", "limit": 10, "filter": {"must": [{"key": "score", "range": {"gte": 2}}]}},
        )
        probe(
            "filter_other_field",
            {"key": "tag", "limit": 10, "filter": {"must": [{"key": "flag", "match": {"value": True}}]}},
        )
        first = probe("repeat_first", {"key": "flag", "limit": 10, "exact": True})
        second = probe("repeat_second", {"key": "flag", "limit": 10, "exact": True})
        report.append(
            {
                "probe": "repeat_equal",
                "left": summarize(first[1]) if first[0] == 200 else None,
                "right": summarize(second[1]) if second[0] == 200 else None,
                "equal": summarize(first[1]) == summarize(second[1]) if first[0] == second[0] == 200 else None,
            }
        )
    finally:
        status, payload = call(base, args.api_key, "DELETE", f"/collections/{collection}")
        report.append({"probe": "cleanup", "status": status, "message": error_message(payload)})

    out = Path("output") / "qdrant_facet_probe.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
