"""Qdrant-native feature probes used by the CLI's ``--feature-probes`` path.

These are *not* generated fuzz queries. They are fixed, hand-built truth tables that exercise
parts of Qdrant's filter language the generator does not emit. Running them in the same invocation
as the fuzz workload keeps the archive self-contained: summary.json reports both halves.
"""

from __future__ import annotations

import re
import time
from typing import Any

from .qdrant_setup import QdrantRestClient, QdrantSetupConfig, QdrantSetupError


def _ids(payload: dict[str, Any]) -> set[int] | None:
    result = payload.get("result")
    points = result.get("points") if isinstance(result, dict) else None
    if not isinstance(points, list):
        return None
    return {int(point["id"]) for point in points if isinstance(point, dict) and "id" in point}


def _id_order(payload: dict[str, Any]) -> list[int] | None:
    result = payload.get("result")
    points = result.get("points") if isinstance(result, dict) else None
    if not isinstance(points, list):
        return None
    return [int(point["id"]) for point in points if isinstance(point, dict) and "id" in point]


def _truth_cases() -> list[dict[str, Any]]:
    """The fixed filter truth table; each known expected set is hand-built."""
    nested = {
        "nested": {
            "key": "items",
            "filter": {"must": [
                {"key": "kind", "match": {"value": "a"}},
                {"key": "n", "range": {"gte": 3}},
            ]},
        }
    }
    return [
        {"name": "color=red", "filter": {"must": [
            {"key": "color", "match": {"value": "red"}}]}, "expected": {1, 5}},
        {"name": "color is_null", "filter": {"must": [{"is_null": {"key": "color"}}]},
         "expected": {3}},
        {"name": "color is_empty", "filter": {"must": [{"is_empty": {"key": "color"}}]},
         "expected": {3, 4}},
        {"name": "tags any [a]", "filter": {"must": [
            {"key": "tags", "match": {"any": ["a"]}}]}, "expected": {1, 2, 6}},
        {"name": "tags any [a,b]", "filter": {"must": [
            {"key": "tags", "match": {"any": ["a", "b"]}}]}, "expected": {1, 2, 5, 6}},
        {"name": "tags except [b]", "filter": {"must": [
            {"key": "tags", "match": {"except": ["b"]}}]}, "expected": {1, 2, 6}},
        {"name": "tags values_count=2", "filter": {"must": [
            {"key": "tags", "values_count": {"gte": 2, "lte": 2}}]},
         "expected": {1, 6}},
        {"name": "tags is_empty", "filter": {"must": [{"is_empty": {"key": "tags"}}]},
         "expected": {3, 4}},
        {"name": "items nested kind=a n>=3", "filter": {"must": [nested]}, "expected": {2}},
        {"name": "has_id [1,3]", "filter": {"must": [{"has_id": [1, 3]}]},
         "expected": {1, 3}},
        {"name": "has_vector embedding", "filter": {"must": [{"has_vector": "embedding"}]},
         "expected": {1, 2, 3, 4, 5, 6}},
        {"name": "title match travel", "filter": {"must": [
            {"key": "title", "match": {"text": "travel"}}]},
         "expected": {1, 2, 4, 6}},
        {"name": "title phrase time travel", "filter": {"must": [
            {"key": "title", "match": {"phrase": "time travel"}}]},
         "expected": {1, 2, 4, 6}},
        {"name": "should red OR tag a", "filter": {"should": [
            {"key": "color", "match": {"value": "red"}},
            {"key": "tags", "match": {"any": ["a"]}},
        ]}, "expected": {1, 2, 5, 6}},
        {"name": "min_should red+tag a", "filter": {"min_should": {
            "conditions": [
                {"key": "color", "match": {"value": "red"}},
                {"key": "tags", "match": {"any": ["a"]}},
            ],
            "min_count": 2,
        }}, "expected": {1}},
        {"name": "must_not red", "filter": {"must_not": [
            {"key": "color", "match": {"value": "red"}}]}, "expected": {2, 3, 4, 6}},
        {"name": "ws alpha-beta", "filter": {"must": [
            {"key": "title_ws", "match": {"text": "alpha-beta"}}]}, "expected": {1}},
        {"name": "ws alpha", "filter": {"must": [
            {"key": "title_ws", "match": {"text": "alpha"}}]}, "expected": {2, 5}},
        {"name": "ws gamma-beta", "filter": {"must": [
            {"key": "title_ws", "match": {"text": "gamma-beta"}}]}, "expected": {3}},
        {"name": "prefix pre", "filter": {"must": [
            {"key": "title_prefix", "match": {"text": "pre"}}]}, "expected": {1, 2, 3, 5, 6}},
        {"name": "prefix pref", "filter": {"must": [
            {"key": "title_prefix", "match": {"text": "pref"}}]}, "expected": {1, 3, 5, 6}},
        {"name": "fold cafe", "filter": {"must": [
            {"key": "title_fold", "match": {"text": "cafe"}}]}, "expected": {1, 2, 3, 5, 6}},
        {"name": "stopword the", "filter": {"must": [
            {"key": "title_stop", "match": {"text": "the"}}]}, "expected": set()},
        {"name": "stopword quick", "filter": {"must": [
            {"key": "title_stop", "match": {"text": "quick"}}]}, "expected": {1, 2, 5, 6}},
        {"name": "items is_empty", "filter": {"must": [{"is_empty": {"key": "items"}}]},
         "expected": {4}},
        {"name": "items[].kind is_empty", "filter": {"must": [
            {"is_empty": {"key": "items[].kind"}}]}, "expected": {4}},
        {"name": "ts gte 2024", "filter": {"must": [{"key": "ts", "range": {
            "gte": "2024-01-01T00:00:00Z"}}]}, "expected": {1, 2, 3, 5}},
        {"name": "ts gt 2024", "filter": {"must": [{"key": "ts", "range": {
            "gt": "2024-01-01T00:00:00Z"}}]}, "expected": {2, 3, 5}},
        {"name": "ts lte 2024-12-31", "filter": {"must": [{"key": "ts", "range": {
            "lte": "2024-12-31T00:00:00Z"}}]}, "expected": {1, 2, 4, 5, 6}},
        {"name": "ts +08 boundary", "filter": {"must": [{"key": "ts", "range": {
            "gte": "2024-01-01T08:00:00+08:00"}}]}, "expected": {1, 2, 3, 5}},
        {"name": "geo bbox boundary", "filter": {"must": [{"key": "location", "geo_bounding_box": {
            "top_left": {"lat": 0.05, "lon": -0.01},
            "bottom_right": {"lat": -0.05, "lon": 0.01}}}]}, "expected": {1}},
        {"name": "geo bbox inside", "filter": {"must": [{"key": "location", "geo_bounding_box": {
            "top_left": {"lat": 0.05, "lon": -0.01},
            "bottom_right": {"lat": -0.05, "lon": 0.011}}}]}, "expected": {1, 2}},
        {"name": "geo radius 2km", "filter": {"must": [{"key": "location", "geo_radius": {
            "center": {"lat": 0.0, "lon": 0.0}, "radius": 2000.0}}]}, "expected": {1, 2}},
    ]


def _points() -> list[dict[str, Any]]:
    return [
        {"id": 1, "vector": {"embedding": [0.1, 0.2, 0.3, 0.4]}, "payload": {
            "color": "red", "tags": ["a", "b"], "nums": [1, 2],
            "items": [{"kind": "a", "n": 1}, {"kind": "b", "n": 2}],
            "title": "time travel with a robot", "ts": "2024-01-01T00:00:00Z",
            "title_ws": "Alpha-Beta gamma", "title_prefix": "prefixable",
            "title_fold": "café", "title_stop": "the quick brown fox",
            "location": {"lat": 0.0, "lon": 0.0}}},
        {"id": 2, "vector": {"embedding": [0.2, 0.1, 0.4, 0.3]}, "payload": {
            "color": "blue", "tags": ["a"], "nums": [2],
            "items": [{"kind": "a", "n": 3}],
            "title": "time travel and history", "ts": "2024-06-01T00:00:00Z",
            "title_ws": "alpha beta", "title_prefix": "prelude",
            "title_fold": "cafe", "title_stop": "quick fox",
            "location": {"lat": 0.0, "lon": 0.01}}},
        {"id": 3, "vector": {"embedding": [0.3, 0.0, 0.2, 0.1]}, "payload": {
            "color": None, "tags": [], "nums": [],
            "items": [{"kind": "b", "n": 1}],
            "title": "robot story", "ts": "2025-01-01T00:00:00Z",
            "title_ws": "Gamma-Beta", "title_prefix": "prefix",
            "title_fold": "CAFÉ", "title_stop": "the lazy dog",
            "location": {"lat": 10.0, "lon": 10.0}}},
        {"id": 4, "vector": {"embedding": [0.0, 0.4, 0.1, 0.2]}, "payload": {
            "tags": None, "items": [], "title": "time travel without a robot",
            "ts": "2023-01-01T00:00:00Z", "title_ws": "beta",
            "title_prefix": "other", "title_fold": "other", "title_stop": "other",
            "location": {"lat": -10.0, "lon": -10.0}}},
        {"id": 5, "vector": {"embedding": [0.4, 0.3, 0.2, 0.1]}, "payload": {
            "color": "red", "tags": ["b"], "nums": [1],
            "items": [{"kind": "b", "n": 5}], "title": "a robot story",
            "ts": "2024-12-31T00:00:00Z", "title_ws": "alpha",
            "title_prefix": "prefixing", "title_fold": "café",
            "title_stop": "the quick fox", "location": {"lat": 0.0, "lon": 0.02}}},
        {"id": 6, "vector": {"embedding": [0.1, 0.1, 0.1, 0.1]}, "payload": {
            "color": "blue", "tags": ["a", "b"], "nums": [3],
            "items": [{"kind": "a", "n": 1}], "title": "history of time travel",
            "ts": "2022-06-01T00:00:00Z", "title_ws": "gamma",
            "title_prefix": "prefixed", "title_fold": "cafe",
            "title_stop": "quick brown", "location": {"lat": 0.0, "lon": 0.03}}},
    ]


def run_filter_truth(config: QdrantSetupConfig) -> dict[str, Any]:
    """Create a throwaway collection, run the fixed truth table, drop it again."""
    started = time.perf_counter()
    client = QdrantRestClient(config)
    collection = f"vdbsmith_probe_{int(time.time())}_{id(config) & 0xFFFF:x}"
    base = f"/collections/{collection}"
    cases = _truth_cases()
    results: list[dict[str, Any]] = []
    error = ""
    try:
        client.put(base, {"vectors": {"embedding": {"size": 4, "distance": "Cosine"}}})
        client.put(f"{base}/points?wait=true", {"points": _points()})
        for name, schema in (
            ("color", "keyword"), ("tags", "keyword"), ("nums", "integer"),
            ("items[].kind", "keyword"), ("items[].n", "integer"),
            ("title", {"type": "text", "scoring": True, "phrase_matching": True}),
            ("title_ws", {"type": "text", "tokenizer": "whitespace", "lowercase": True}),
            ("title_prefix", {"type": "text", "tokenizer": "prefix"}),
            ("title_fold", {"type": "text", "ascii_folding": True}),
            ("title_stop", {"type": "text", "stopwords": {"languages": ["english"]}}),
            ("ts", "datetime"), ("location", "geo"),
        ):
            client.put(f"{base}/index?wait=true", {"field_name": name, "field_schema": schema})

        for case in cases:
            expected = case["expected"]
            try:
                payload = client.post(f"{base}/points/scroll", {
                    "filter": case["filter"], "limit": 100, "with_payload": False,
                })
                actual = _ids(payload)
                ok = actual == expected
                error_text = ""
            except QdrantSetupError as exc:
                actual = None
                ok = False
                error_text = str(exc)
            results.append({
                "name": case["name"],
                "expected": sorted(expected),
                "actual": sorted(actual) if actual is not None else None,
                "ok": ok,
                "error": error_text,
            })
    except QdrantSetupError as exc:
        error = str(exc)
    finally:
        try:
            client.delete(base)
        except QdrantSetupError:
            pass

    failed = sum(1 for item in results if not item["ok"])
    return {
        "suite": "qdrant_filter_truth",
        "collection": collection,
        "ok": not error and failed == 0 and bool(results),
        "error": error,
        "cases": results,
        "case_count": len(results),
        "failed": failed,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def _status_from_error(error: str) -> int | None:
    match = re.search(r"Qdrant HTTP (\d+)", error)
    return int(match.group(1)) if match else None


def run_query_api_probe(config: QdrantSetupConfig) -> dict[str, Any]:
    """Exercise Query API variants against a tiny hand-built geometry."""
    started = time.perf_counter()
    client = QdrantRestClient(config)
    collection = f"vdbsmith_queryapi_{int(time.time())}_{id(config) & 0xFFFF:x}"
    source = f"{collection}_source"
    base = f"/collections/{collection}"
    source_base = f"/collections/{source}"
    vectors = {
        1: [1, 0, 0, 0], 2: [0, 1, 0, 0], 3: [0, 0, 1, 0],
        4: [-1, 0, 0, 0], 5: [0.7, 0.7, 0, 0], 6: [0, 0, 0, 1],
    }
    cases = [
        {"name": "query by point id", "body": {
            "query": 1, "using": "embedding", "limit": 3, "with_payload": True,
        }, "expected_top": 5},
        {"name": "recommend positive/negative", "body": {
            "query": {"recommend": {"positive": [1], "negative": [4]}},
            "using": "embedding", "limit": 3, "with_payload": True,
        }, "expected_top": 5},
        {"name": "multi recommend", "body": {
            "query": {"recommend": {"positive": [1, 2], "negative": [4]}},
            "using": "embedding", "limit": 3, "with_payload": True,
        }, "expected_top": 5},
        {"name": "discover target/context", "body": {
            "query": {"discover": {"target": 1, "context": [
                {"positive": 5, "negative": 4}]}},
            "using": "embedding", "limit": 3, "with_payload": True,
        }, "expected_top": 2},
        {"name": "multi discover", "body": {
            "query": {"discover": {"target": 1, "context": [
                {"positive": 1, "negative": 4},
                {"positive": 2, "negative": 3},
            ]}},
            "using": "embedding", "limit": 3, "with_payload": True,
        }, "expected_top": 5},
        {"name": "lookup_from another collection", "body": {
            "query": 1, "using": "embedding",
            "lookup_from": {"collection": source, "vector": "embedding"},
            "limit": 3, "with_payload": True,
        }, "expected_top": 2},
        {"name": "lookup_from missing collection", "body": {
            "query": 1, "using": "embedding",
            "lookup_from": {"collection": "no_such_collection", "vector": "embedding"},
            "limit": 3,
        }, "expected_status": 404},
        {"name": "lookup_from missing vector", "body": {
            "query": 1, "using": "embedding",
            "lookup_from": {"collection": source, "vector": "missing"},
            "limit": 3,
        }, "expected_status": 400},
        {"name": "unknown collection", "body": {
            "query": 1, "using": "embedding", "limit": 3,
        }, "expected_status": 404, "path": "/collections/no_such_collection/points/query"},
        {"name": "bad using", "body": {
            "query": 1, "using": "missing_vector", "limit": 3,
        }, "expected_status": 400},
        {"name": "negative-only recommend", "body": {
            "query": {"recommend": {"positive": [], "negative": [4]}},
            "using": "embedding", "limit": 3,
        }, "expected_status": 400},
        {"name": "empty recommend", "body": {
            "query": {"recommend": {"positive": [], "negative": []}},
            "using": "embedding", "limit": 3,
        }, "expected_status": 422},
        {"name": "missing point id", "body": {
            "query": 999, "using": "embedding", "limit": 3,
        }, "expected_status": 404},
        {"name": "invalid query object", "body": {
            "query": {"wat": 1}, "using": "embedding", "limit": 3,
        }, "expected_status": 400},
        {"name": "random sample", "body": {
            "query": {"sample": "random"}, "limit": 3,
        }, "expected_top": None},
        {"name": "order_by rank asc", "body": {
            "query": {"order_by": "rank"}, "limit": 3,
        }, "expected_top": 1},
        {"name": "order_by rank desc", "body": {
            "query": {"order_by": {"key": "rank", "direction": "desc"}}, "limit": 3,
        }, "expected_top": 6},
        {"name": "formula score + rank", "body": {
            "prefetch": {"query": [1, 0, 0, 0], "using": "embedding", "limit": 6},
            "query": {"formula": {"sum": ["$score", "rank"]}},
            "limit": 3,
        }, "expected_top": 6},
        {"name": "formula condition boost", "body": {
            "prefetch": {"query": [0, 1, 0, 0], "using": "embedding", "limit": 6},
            "query": {"formula": {"sum": [
                "$score",
                {"mult": [0.5, {"key": "tag", "match": {"any": ["a"]}}]},
            ]}},
            "limit": 3,
        }, "expected_top": 5},
        {"name": "score_threshold", "body": {
            "query": 1, "using": "embedding", "limit": 6, "score_threshold": 0.6,
        }, "expected_top": 5},
        {"name": "order_by unindexed", "body": {
            "query": {"order_by": "boost"}, "limit": 3,
        }, "expected_status": 400},
        {"name": "order_by missing", "body": {
            "query": {"order_by": "missing"}, "limit": 3,
        }, "expected_status": 400},
        {"name": "nested prefetch + RRF", "body": {
            "prefetch": [
                {"prefetch": [
                    {"query": [1, 0, 0, 0], "using": "embedding", "limit": 3},
                ], "query": {"rrf": {"k": 60}}, "limit": 3},
                {"query": [0, 1, 0, 0], "using": "embedding", "limit": 3},
            ],
            "query": {"rrf": {"k": 60}}, "limit": 3,
        }, "expected_top": None, "expected_contains": [5]},
        {"name": "three-level prefetch + RRF", "body": {
            "prefetch": [
                {"prefetch": [
                    {"prefetch": [
                        {"query": [1, 0, 0, 0], "using": "embedding", "limit": 3},
                    ], "query": {"rrf": {"k": 60}}, "limit": 3},
                ], "query": {"rrf": {"k": 60}}, "limit": 3},
                {"query": [0, 1, 0, 0], "using": "embedding", "limit": 3},
            ],
            "query": {"rrf": {"k": 60}}, "limit": 3,
        }, "expected_top": None, "expected_contains": [5]},
        {"name": "random sample repeat", "body": {
            "query": {"sample": "random"}, "limit": 3,
        }, "repeat": 10, "repeat_unique": True, "expected_top": None},
        {"name": "prefetch + RRF", "body": {
            "prefetch": [
                {"query": [1, 0, 0, 0], "using": "embedding", "limit": 3},
                {"query": [0, 1, 0, 0], "using": "embedding", "limit": 3},
            ],
            "query": {"rrf": {"k": 60}}, "limit": 3, "with_payload": True,
        }, "expected_top": None, "expected_contains": [5]},
        {"name": "context query", "body": {
            "query": {"context": [{"positive": 1, "negative": 4}]},
            "using": "embedding", "limit": 3, "with_payload": True,
        }, "expected_top": None},
    ]
    results: list[dict[str, Any]] = []
    error = ""
    try:
        for name in (collection, source):
            client.put(f"/collections/{name}", {
                "vectors": {"embedding": {"size": 4, "distance": "Cosine"}},
            })
        client.put(f"{base}/points?wait=true", {"points": [
            {"id": point_id, "vector": {"embedding": vector},
             "payload": {"id": point_id, "rank": point_id, "boost": point_id / 10,
                         "tag": "a" if point_id in (1, 5) else "b"}}
            for point_id, vector in vectors.items()
        ]})
        client.put(f"{base}/index?wait=true", {"field_name": "rank", "field_schema": "integer"})
        client.put(f"{source_base}/points?wait=true", {"points": [
            {"id": 1, "vector": {"embedding": [0, 1, 0, 0]}, "payload": {"id": 1}},
        ]})
        for case in cases:
            expected_status = int(case.get("expected_status", 200))
            path = case.get("path") or f"{base}/points/query"
            repeat = int(case.get("repeat", 1))
            status: int | None = None
            orders: list[list[int] | None] = []
            try:
                for _ in range(repeat):
                    payload = client.post(path, case["body"])
                    orders.append(_id_order(payload))
                status = 200
                order = orders[0] if orders else None
                error_text = ""
            except QdrantSetupError as exc:
                order = None
                orders = []
                status = _status_from_error(str(exc))
                error_text = str(exc)
            if expected_status == 200:
                expected_top = case["expected_top"]
                expected_contains = case.get("expected_contains") or []
                if repeat > 1:
                    ok = status == 200 and bool(orders) and all(
                        item is not None and bool(item) for item in orders
                    )
                    if ok and case.get("repeat_unique"):
                        ok = all(len(item) == len(set(item)) for item in orders if item is not None)
                else:
                    ok = status == 200 and order is not None and bool(order) and (
                        expected_top is None or order[0] == expected_top
                    )
                    if ok and expected_contains:
                        ok = all(point_id in order for point_id in expected_contains)
            else:
                ok = status == expected_status
            results.append({
                "name": case["name"],
                "expected_status": expected_status,
                "status": status,
                "expected_top": case.get("expected_top"),
                "expected_contains": case.get("expected_contains") or [],
                "actual": orders if repeat > 1 else order,
                "ok": ok,
                "error": error_text,
            })
    except QdrantSetupError as exc:
        error = str(exc)
    finally:
        for name in (collection, source):
            try:
                client.delete(f"/collections/{name}")
            except QdrantSetupError:
                pass
    failed = sum(1 for item in results if not item["ok"])
    return {
        "suite": "qdrant_query_api",
        "collection": collection,
        "ok": not error and failed == 0 and bool(results),
        "error": error,
        "cases": results,
        "case_count": len(results),
        "failed": failed,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def run_scoring_probe(config: QdrantSetupConfig) -> dict[str, Any]:
    """Score thresholds and search-parameter boundaries on a fixed 4-D geometry."""
    started = time.perf_counter()
    client = QdrantRestClient(config)
    collection = f"vdbsmith_scoring_{int(time.time())}_{id(config) & 0xFFFF:x}"
    base = f"/collections/{collection}"
    vectors = {
        1: [1, 0, 0, 0], 2: [0.8, 0.6, 0, 0], 3: [0.6, 0.8, 0, 0],
        4: [0, 1, 0, 0], 5: [-1, 0, 0, 0], 6: [0, 0, 1, 0],
        7: [0, 0, 0, 1], 8: [0.5, 0.5, 0.5, 0.5],
    }
    query = {"query": [1, 0, 0, 0], "using": "embedding", "limit": 10}
    color_filter = {"must": [{"key": "color", "match": {"value": "a"}}]}
    acorn = {"enable": True, "max_selectivity": 0.4}
    cases = [
        {"name": "threshold equal 0.6", "body": {**query, "score_threshold": 0.6},
         "expected_ids": {1, 2}},
        {"name": "threshold above 0.6", "body": {**query, "score_threshold": 0.6000001},
         "expected_ids": {1, 2}},
        {"name": "threshold below 0.6", "body": {**query, "score_threshold": 0.5999999},
         "expected_ids": {1, 2, 3}},
        {"name": "exact true", "body": {**query, "params": {"exact": True}},
         "expected_count": 8, "expected_top": 1},
        {"name": "exact false hnsw_ef=1", "body": {**query, "params": {"exact": False, "hnsw_ef": 1}},
         "expected_count": 8, "expected_top": 1},
        {"name": "hnsw_ef=0", "body": {**query, "params": {"hnsw_ef": 0}},
         "expected_status": 422},
        {"name": "hnsw_ef=-1", "body": {**query, "params": {"hnsw_ef": -1}},
         "expected_status": 400},
        {"name": "acorn filtered", "body": {
            **query, "filter": color_filter, "params": {"acorn": acorn},
        }, "expected_ids": {1, 2}},
        {"name": "acorn bool is invalid", "body": {
            **query, "filter": color_filter, "params": {"acorn": True},
        }, "expected_status": 400},
        {"name": "exact filtered", "body": {
            **query, "filter": color_filter, "params": {"exact": True},
        }, "expected_ids": {1, 2}},
    ]
    results: list[dict[str, Any]] = []
    error = ""
    try:
        client.put(base, {"vectors": {"embedding": {"size": 4, "distance": "Cosine"}}})
        client.put(f"{base}/points?wait=true", {"points": [
            {"id": point_id, "vector": {"embedding": vector},
             "payload": {"color": "a" if point_id <= 2 else "b"}}
            for point_id, vector in vectors.items()
        ]})
        client.put(f"{base}/index?wait=true", {"field_name": "color", "field_schema": "keyword"})
        for case in cases:
            expected_status = int(case.get("expected_status", 200))
            status: int | None = None
            order: list[int] | None = None
            error_text = ""
            try:
                payload = client.post(f"{base}/points/query", case["body"])
                status = 200
                order = _id_order(payload)
            except QdrantSetupError as exc:
                status = _status_from_error(str(exc))
                error_text = str(exc)
            if expected_status != 200:
                ok = status == expected_status
            else:
                ok = status == 200 and order is not None
                if ok and "expected_ids" in case:
                    ok = set(order) == case["expected_ids"]
                if ok and "expected_count" in case:
                    ok = len(order) == case["expected_count"]
                if ok and "expected_top" in case:
                    ok = bool(order) and order[0] == case["expected_top"]
            results.append({
                "name": case["name"],
                "expected_status": expected_status,
                "status": status,
                "expected_ids": sorted(case.get("expected_ids", [])),
                "expected_count": case.get("expected_count"),
                "expected_top": case.get("expected_top"),
                "actual": order,
                "ok": ok,
                "error": error_text,
            })
    except QdrantSetupError as exc:
        error = str(exc)
    finally:
        try:
            client.delete(base)
        except QdrantSetupError:
            pass
    failed = sum(1 for item in results if not item["ok"])
    return {
        "suite": "qdrant_scoring",
        "collection": collection,
        "ok": not error and failed == 0 and bool(results),
        "error": error,
        "cases": results,
        "case_count": len(results),
        "failed": failed,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def run_feature_probes(config: QdrantSetupConfig) -> dict[str, Any]:
    """Run every backend-native probe suite and aggregate it for the CLI."""
    filter_truth = run_filter_truth(config)
    query_api = run_query_api_probe(config)
    scoring = run_scoring_probe(config)
    suites = [filter_truth, query_api, scoring]
    failed = sum(item["failed"] for item in suites)
    return {
        "suite": "qdrant_features",
        "ok": all(item["ok"] for item in suites),
        "failed": failed,
        "case_count": sum(item["case_count"] for item in suites),
        "suites": suites,
        "elapsed_ms": round(sum(item["elapsed_ms"] for item in suites), 1),
    }
