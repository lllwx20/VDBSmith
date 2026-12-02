"""Decisive follow-ups for the hybrid probes where the first matrix left ambiguity.

Read-only. Settles: nq symmetry across sub-requests, weighted/RRF score
recomputation (the oracle's gold check), rrf k bounds, the missing top-limit
default, hybrid+groupingField on a valid field, and the sub-request count cap.

Usage: python scripts\\probe_milvus_hybrid2.py [--uri http://host:19530]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "milvus_config.json"
COLL = "vdbfuzz_m1_hybrid"


def load_config_defaults() -> tuple[str, str]:
    raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    connection = raw.get("connection", {})
    return str(connection.get("uri", "")).rstrip("/"), str(connection.get("token", ""))


def dense(seed: int, dim: int) -> list[float]:
    return [((i * (seed + 7)) % 100) / 100.0 - 0.5 for i in range(dim)]


class Client:
    def __init__(self, uri: str, token: str):
        self.hybrid_url = f"{uri}/v2/vectordb/entities/hybrid_search"
        self.search_url = f"{uri}/v2/vectordb/entities/search"
        self.token = token

    def call(self, url: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        start = time.perf_counter()
        try:
            with urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8", "replace"))
        except HTTPError as error:
            payload = {"code": error.code, "message": f"HTTP {error.code}"}
        except (URLError, TimeoutError, OSError) as error:
            payload = {"code": "transport", "message": str(error)[:80]}
        payload["_elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return payload


def sub(anns_field: str, data, limit: int, params: dict | None = None) -> dict:
    request = {"data": data, "annsField": anns_field, "limit": limit}
    if params is not None:
        request["params"] = params
    return request


def main() -> int:
    default_uri, default_token = load_config_defaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default=default_uri)
    parser.add_argument("--token", default=default_token)
    args = parser.parse_args()
    client = Client(args.uri.rstrip("/"), args.token)

    def hybrid(label: str, body: dict) -> dict:
        payload = client.call(client.hybrid_url, {"collectionName": COLL, **body})
        rows = payload.get("data") or []
        rows = rows if isinstance(rows, list) else []
        message = (payload.get("message") or "")[:110].replace("\n", " ")
        print(f"  {label:44s} code={payload.get('code')!s:8s} {payload.get('_elapsed_ms')}ms  {len(rows)} rows")
        if message:
            print(f"      {message}")
        if rows:
            print(f"      " + " ".join(f"(id={r.get('id')},d={r.get('distance')})" for r in rows[:10]))
        return payload

    def plain(anns_field: str, data, limit: int) -> list[dict]:
        payload = client.call(client.search_url, {
            "collectionName": COLL, "data": data, "annsField": anns_field, "limit": limit,
            "searchParams": {"metric_type": "IP", "params": {}},
        })
        rows = payload.get("data") or []
        return rows if isinstance(rows, list) else []

    print(f"target {client.hybrid_url} collection={COLL}\n")

    print("=== H4b. equal nq=2 across both subs ===")
    hybrid("two subs, 2 vectors each", {
        "search": [sub("text_dense", [dense(1, 64), dense(2, 64)], 3),
                   sub("image_dense", [dense(3, 32), dense(4, 32)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 6})

    print("\n=== H5b. weighted score = w1*s1 + w2*s2 ? (recompute client-side) ===")
    d1 = plain("text_dense", [dense(1, 64)], 20)
    d2 = plain("image_dense", [dense(2, 32)], 20)
    s1 = {r.get("id"): r.get("distance") for r in d1}
    s2 = {r.get("id"): r.get("distance") for r in d2}
    shared = sorted(set(s1) & set(s2))
    print(f"      sub1={len(d1)} rows, sub2={len(d2)} rows, shared ids={shared[:6]}")
    rows = hybrid("weighted [1,1] limit=30 (full union)", {
        "search": [sub("text_dense", [dense(1, 64)], 20),
                   sub("image_dense", [dense(2, 32)], 20)],
        "rerank": {"strategy": "weighted", "params": {"weights": [1, 1]}}, "limit": 30})
    data = rows.get("data") or []
    checks = []
    for r in data:
        rid = r.get("id")
        expected = (s1.get(rid, 0) or 0) + (s2.get(rid, 0) or 0)
        checks.append((rid, round(r.get("distance", 0), 4), round(expected, 4)))
    matches = all(abs(r.get("distance", 0) - ((s1.get(r.get("id"), 0) or 0) + (s2.get(r.get("id"), 0) or 0))) < 1e-3
                  for r in data)
    print(f"      weighted formula holds for all {len(data)} rows: {matches}")
    print(f"      sample (id, hybrid_d, s1+s2): {checks[:8]}")

    print("\n=== H5c. rrf k boundary: (0, 16384) exclusive? ===")
    base = [sub("text_dense", [dense(1, 64)], 3), sub("image_dense", [dense(2, 32)], 3)]
    for k in (16383, 16384, 16385):
        hybrid(f"rrf k={k}", {"search": base, "rerank": {"strategy": "rrf", "params": {"k": k}}, "limit": 3})

    print("\n=== H5d. extra params beside the strategy's own ===")
    hybrid("rrf + weights param", {"search": base,
                                   "rerank": {"strategy": "rrf", "params": {"k": 60, "weights": [1, 1]}}, "limit": 3})
    hybrid("weighted + k param", {"search": base,
                                  "rerank": {"strategy": "weighted", "params": {"weights": [1, 1], "k": 100}}, "limit": 3})

    print("\n=== H6b. top-level limit missing: the default ===")
    hybrid("limit missing, subs 3+3", {"search": base, "rerank": {"strategy": "rrf"}})
    hybrid("limit missing, subs 5+7", {
        "search": [sub("text_dense", [dense(1, 64)], 5), sub("image_dense", [dense(2, 32)], 7)],
        "rerank": {"strategy": "rrf"}})

    print("\n=== H8b. RRF for an id present in BOTH sub lists: 1/(k+r1)+1/(k+r2)? ===")
    rows = hybrid("rrf k=60, subs limit=20 each, limit=40", {
        "search": [sub("text_dense", [dense(1, 64)], 20),
                   sub("image_dense", [dense(2, 32)], 20)],
        "rerank": {"strategy": "rrf", "params": {"k": 60}}, "limit": 40})
    data = rows.get("data") or []
    rank1 = {r.get("id"): i + 1 for i, r in enumerate(d1)}
    rank2 = {r.get("id"): i + 1 for i, r in enumerate(d2)}
    for r in data[:40]:
        rid = r.get("id")
        if rid in rank1 and rid in rank2:
            expected = 1.0 / (60 + rank1[rid]) + 1.0 / (60 + rank2[rid])
            print(f"      shared id={rid}: hybrid_d={r.get('distance')!r} "
                  f"expected={round(expected, 8)} r1={rank1[rid]} r2={rank2[rid]}")

    print("\n=== H9b. hybrid + groupingField on a valid scalar field ===")
    hybrid("groupingField=id (valid Int64)", {"search": base, "rerank": {"strategy": "rrf"},
                                              "limit": 4, "groupingField": "id", "groupSize": 2,
                                              "outputFields": ["id"]})
    hybrid("orderByFields top-level", {"search": base, "rerank": {"strategy": "rrf"},
                                       "limit": 4, "orderByFields": ["id:asc"]})

    print("\n=== H2b. sub-request count cap ===")
    for n in (20, 50):
        hybrid(f"{n} sub-requests", {
            "search": [sub("text_dense", [dense(i + 1, 64)], 1) for i in range(n)],
            "rerank": {"strategy": "rrf"}, "limit": 3})
    return 0


if __name__ == "__main__":
    sys.exit(main())
