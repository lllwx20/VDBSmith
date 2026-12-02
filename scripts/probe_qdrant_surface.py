"""Probe the Qdrant 1.20 Query API facts the adapter relies on.

Run against a throwaway local instance:

    python scripts/probe_qdrant_surface.py
    python scripts/probe_qdrant_surface.py --target http://127.0.0.1:6333 --api-key ...

It creates and drops one temporary collection. The output is a compact JSON report under
``output/qdrant_surface_probe.json`` plus a readable summary on stdout. The facts recorded here are
the ones that must be re-measured before an oracle may depend on them: filter-object shape, range
key spelling, batch response shape, limit boundaries, null semantics, score direction and RRF.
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
    """Send one request and return ``(status, parsed_json)`` even for error statuses."""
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
    if payload.get("message"):
        return str(payload["message"])
    return None


def points(payload: Any) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    result = payload.get("result")
    if isinstance(result, dict):
        value = result.get("points")
        return value if isinstance(value, list) else []
    return []


def summarize(payload: Any, *, fields: tuple[str, ...] = ()) -> dict:
    pts = points(payload)
    summary: dict[str, Any] = {"rows": len(pts)}
    if pts:
        summary["ids"] = [point.get("id") for point in pts[:5]]
        summary["scores"] = [point.get("score") for point in pts[:5]]
        summary["first_point_keys"] = sorted(pts[0])
        summary["has_vector"] = "vector" in pts[0]
        if fields:
            summary["payload"] = [
                {field: (point.get("payload") or {}).get(field) for field in fields}
                for point in pts[:5]
            ]
    return summary


def summarize_groups(payload: Any) -> dict:
    if not isinstance(payload, dict):
        return {}
    result = payload.get("result")
    groups = result.get("groups") if isinstance(result, dict) else None
    if not isinstance(groups, list):
        return {}
    return {
        "groups": len(groups),
        "group_ids": [group.get("id") for group in groups[:5] if isinstance(group, dict)],
        "hit_counts": [
            len(group.get("hits") or []) for group in groups[:5] if isinstance(group, dict)
        ],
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
    collection = f"vdbfuzz_probe_{int(time.time())}"
    report: list[dict[str, Any]] = []

    def probe(name: str, method: str, path: str, body: dict | None = None) -> None:
        status, payload = call(base, args.api_key, method, path, body)
        record = {
            "probe": name,
            "status": status,
            "message": error_message(payload),
        }
        if body is not None:
            record["body"] = body
        if status == 200:
            record.update(summarize(payload, fields=("group", "score", "nullable")))
        report.append(record)
        print(f"{name:28s} status={status} {error_message(payload) or ''}"[:180])

    try:
        vectors = {
            "cos": {"size": 4, "distance": "Cosine"},
            "dot": {"size": 4, "distance": "Dot"},
            "euclid": {"size": 4, "distance": "Euclid"},
        }
        status, payload = call(base, args.api_key, "PUT", f"/collections/{collection}", {"vectors": vectors})
        report.append({"probe": "create_collection", "status": status, "message": error_message(payload)})
        print(f"create_collection            status={status} {error_message(payload) or ''}")

        rows = [
            {
                "id": 1,
                "vector": {"cos": [1, 0, 0, 0], "dot": [1, 0, 0, 0], "euclid": [0, 0, 0, 0]},
                "payload": {"group": "a", "score": 10, "nullable": None, "text": "alpha beta"},
            },
            {
                "id": 2,
                "vector": {"cos": [0, 1, 0, 0], "dot": [0, 2, 0, 0], "euclid": [1, 1, 1, 1]},
                "payload": {"group": "b", "score": 20, "text": "gamma"},
            },
            {
                "id": 3,
                "vector": {"cos": [0, 0, 1, 0], "dot": [0, 0, 3, 0], "euclid": [2, 2, 2, 2]},
                "payload": {"group": "a", "score": 30, "nullable": "x", "text": "alpha gamma"},
            },
        ]
        status, payload = call(
            base, args.api_key, "PUT", f"/collections/{collection}/points?wait=true", {"points": rows}
        )
        report.append({"probe": "upsert", "status": status, "message": error_message(payload)})
        print(f"upsert                       status={status} {error_message(payload) or ''}")

        query_path = f"/collections/{collection}/points/query"
        base_query = {
            "query": [1, 0, 0, 0],
            "using": "cos",
            "limit": 2,
            "with_payload": ["group", "score", "nullable"],
        }
        probe("limit_zero", "POST", query_path, {**base_query, "limit": 0})
        probe("limit_negative", "POST", query_path, {**base_query, "limit": -1})
        probe("offset_negative", "POST", query_path, {**base_query, "offset": -1})
        probe("wrong_dimension", "POST", query_path, {"query": [1, 0], "using": "cos", "limit": 2})
        probe("unknown_vector", "POST", query_path, {**base_query, "using": "__no_such_vector__"})
        probe(
            "unknown_collection",
            "POST",
            "/collections/__no_such_collection__/points/query",
            {"query": [1, 0, 0, 0], "limit": 1},
        )

        probe(
            "filter_bare_rejected",
            "POST",
            query_path,
            {**base_query, "filter": {"key": "group", "match": {"value": "a"}}},
        )
        probe(
            "filter_wrapped",
            "POST",
            query_path,
            {**base_query, "filter": {"must": [{"key": "group", "match": {"value": "a"}}]}},
        )
        probe(
            "range_gte",
            "POST",
            query_path,
            {
                **base_query,
                "limit": 10,
                "filter": {"must": [{"key": "score", "range": {"gte": 20}}]},
            },
        )
        probe(
            "range_ge_typo",
            "POST",
            query_path,
            {
                **base_query,
                "limit": 10,
                "filter": {"must": [{"key": "score", "range": {"ge": 20}}]},
            },
        )
        probe(
            "is_null",
            "POST",
            query_path,
            {
                **base_query,
                "limit": 10,
                "filter": {"must": [{"is_null": {"key": "nullable"}}]},
            },
        )
        probe(
            "is_empty",
            "POST",
            query_path,
            {
                **base_query,
                "limit": 10,
                "filter": {"must": [{"is_empty": {"key": "nullable"}}]},
            },
        )

        groups_path = f"/collections/{collection}/points/query/groups"
        group_base = {
            "query": [1, 0, 0, 0],
            "using": "cos",
            "limit": 2,
            "group_by": "group",
            "group_size": 2,
            "with_payload": ["group", "score"],
        }

        def group_probe(name: str, body: dict) -> None:
            status, payload = call(base, args.api_key, "POST", groups_path, body)
            record = {
                "probe": name,
                "status": status,
                "message": error_message(payload),
            }
            if body is not None:
                record["body"] = body
            if status == 200:
                record.update(summarize_groups(payload))
            report.append(record)
            print(f"{name:28s} status={status} {error_message(payload) or ''}"[:180])

        group_probe("group_basic", group_base)
        group_probe("group_size_zero", {**group_base, "group_size": 0})
        group_probe("group_limit_zero", {**group_base, "limit": 0})
        group_probe("group_offset_ignored", {**group_base, "offset": 1})
        group_probe("group_by_unknown", {**group_base, "group_by": "__no_such_key__"})
        group_probe("group_size_large", {**group_base, "group_size": 1000})

        probe(
            "with_vector_singular",
            "POST",
            query_path,
            {**base_query, "limit": 1, "with_vector": True},
        )
        probe(
            "with_vectors_plural",
            "POST",
            query_path,
            {**base_query, "limit": 1, "with_vectors": True},
        )

        batch_body = {
            "searches": [
                {"query": [1, 0, 0, 0], "using": "cos", "limit": 2, "with_payload": ["group"]},
                {"query": [1, 0, 0, 0], "using": "dot", "limit": 1, "with_payload": ["group"]},
            ]
        }
        status, payload = call(
            base,
            args.api_key,
            "POST",
            f"/collections/{collection}/points/query/batch",
            batch_body,
        )
        result = (payload.get("result") if isinstance(payload, dict) else None)
        batch_shape = (
            [type(item).__name__ for item in result]
            if isinstance(result, list)
            else type(result).__name__
        )
        report.append(
            {
                "probe": "batch_shape",
                "status": status,
                "message": error_message(payload),
                "batch_shape": batch_shape,
                "first_item_keys": (
                    sorted(result[0]) if isinstance(result, list) and result and isinstance(result[0], dict) else None
                ),
            }
        )
        print(f"batch_shape                  status={status} shape={batch_shape}")

        prefetch = [
            {"query": [1, 0, 0, 0], "using": "cos", "limit": 2},
            {"query": [1, 0, 0, 0], "using": "dot", "limit": 2},
        ]
        probe(
            "rrf_k_2",
            "POST",
            query_path,
            {"prefetch": prefetch, "query": {"rrf": {"k": 2}}, "limit": 3},
        )
        probe(
            "rrf_k_zero",
            "POST",
            query_path,
            {"prefetch": prefetch, "query": {"rrf": {"k": 0}}, "limit": 3},
        )

        for vector_name in ("cos", "dot", "euclid"):
            status, payload = call(
                base,
                args.api_key,
                "POST",
                query_path,
                {"query": [1, 0, 0, 0], "using": vector_name, "limit": 3},
            )
            scores = [point.get("score") for point in points(payload)]
            report.append(
                {
                    "probe": f"score_direction_{vector_name}",
                    "status": status,
                    "scores": scores,
                }
            )
            print(f"score_direction_{vector_name:10s} status={status} scores={scores}")
    finally:
        status, payload = call(base, args.api_key, "DELETE", f"/collections/{collection}")
        report.append({"probe": "cleanup", "status": status, "message": error_message(payload)})
        print(f"cleanup                      status={status} {error_message(payload) or ''}")

    out = Path("output") / "qdrant_surface_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
