"""Probe the hybrid-search surface of Milvus REST v2 (M1, hybrid family).

Read-only: every request is a search. Each probe prints code, latency, row count and
row previews, so the wire semantics (sub-request shape, reranker strategies, data
forms, response score semantics) are evidence rather than folklore.

Needs ``vdbfuzz_m1_hybrid`` (scripts/prepare_m1_collections.py): two dense fields
(text_dense 64-dim, image_dense 32-dim) plus a BM25 function field (text ->
text_sparse). Points at the target in milvus_config.json unless --uri overrides it.

Usage:
  python scripts\\probe_milvus_hybrid.py [--uri http://host:19530] [--token root:Milvus]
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
    def __init__(self, uri: str, token: str, collection: str):
        self.base = uri
        self.hybrid_url = f"{uri}/v2/vectordb/entities/hybrid_search"
        self.search_url = f"{uri}/v2/vectordb/entities/search"
        self.token = token
        self.collection = collection

    def call(self, url: str, body: dict, timeout: float = 60.0) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        start = time.perf_counter()
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8", "replace"))
        except HTTPError as error:
            payload = {"code": error.code, "message": f"HTTP {error.code}"}
        except (URLError, TimeoutError, OSError) as error:
            payload = {"code": "transport", "message": str(error)[:80]}
        payload["_elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return payload


def rows_preview(rows: list[dict], limit: int = 6) -> str:
    if not rows:
        return "0 rows"
    parts = []
    for row in rows[:limit]:
        keys = {k: row.get(k) for k in sorted(row) if k != "distance"}
        parts.append(f"(id={row.get('id')}, d={row.get('distance')}, {keys})")
    return " ".join(parts)


def sub(anns_field: str, data, limit: int = 3, params: dict | None = None,
        filter_: str | None = None, extra: dict | None = None) -> dict:
    request = {"data": data, "annsField": anns_field, "limit": limit}
    if params is not None:
        request["params"] = params
    if filter_ is not None:
        request["filter"] = filter_
    if extra:
        request.update(extra)
    return request


def main() -> int:
    default_uri, default_token = load_config_defaults()
    parser = argparse.ArgumentParser(description="Probe hybrid search on Milvus REST v2")
    parser.add_argument("--uri", default=default_uri)
    parser.add_argument("--token", default=default_token)
    parser.add_argument("--collection", default=COLL)
    args = parser.parse_args()
    client = Client(args.uri.rstrip("/"), args.token, args.collection)

    def hybrid(label: str, body: dict, show_rows: bool = True) -> dict:
        body = {"collectionName": client.collection, **body}
        payload = client.call(client.hybrid_url, body)
        rows = payload.get("data") or []
        rows = rows if isinstance(rows, list) else []
        message = (payload.get("message") or "")[:120].replace("\n", " ")
        print(f"  {label:44s} code={payload.get('code')!s:8s} {payload.get('_elapsed_ms')}ms  {len(rows)} rows")
        if message:
            print(f"      {message}")
        if show_rows and rows:
            print(f"      {rows_preview(rows)}")
        return payload

    def plain(label: str, anns_field: str, data, limit: int, params: dict | None = None) -> list[dict]:
        body = {
            "collectionName": client.collection,
            "data": data,
            "annsField": anns_field,
            "limit": limit,
            "searchParams": {"metric_type": "IP", "params": params or {}},
        }
        payload = client.call(client.search_url, body)
        rows = payload.get("data") or []
        print(f"  {label:44s} code={payload.get('code')!s:8s} {payload.get('_elapsed_ms')}ms  {len(rows)} rows")
        return rows if isinstance(rows, list) else []

    print(f"target {client.hybrid_url} collection={client.collection}\n")

    print("=== H0. endpoint exists? ===")
    try:
        import urllib.request as ur
        req = ur.Request(client.hybrid_url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with ur.urlopen(req, timeout=15) as resp:
            print(f"  POST {{}} -> HTTP {resp.status} {resp.read().decode('utf-8', 'replace')[:100]}")
    except HTTPError as error:
        print(f"  POST {{}} -> HTTP {error.code} {error.read().decode('utf-8', 'replace')[:100]}")
    except (URLError, TimeoutError, OSError) as error:
        print(f"  POST {{}} -> transport: {error}")

    print("\n=== H1. minimal valid: two dense sub-requests + rrf ===")
    minimal = {
        "search": [
            sub("text_dense", [dense(1, 64)], 3),
            sub("image_dense", [dense(2, 32)], 3),
        ],
        "rerank": {"strategy": "rrf", "params": {"k": 100}},
        "limit": 5,
    }
    hybrid("minimal 2-subs rrf k=100", minimal)
    print("      individual sub-searches for score comparison (H8):")
    plain("text_dense alone (limit 3)", "text_dense", [dense(1, 64)], 3)
    plain("image_dense alone (limit 3)", "image_dense", [dense(2, 32)], 3)

    print("\n=== H2. sub-request counts and duplicates ===")
    hybrid("0 sub-requests", {"search": [], "rerank": {"strategy": "rrf"}, "limit": 3})
    hybrid("1 sub-request", {"search": [sub("text_dense", [dense(1, 64)], 3)],
                             "rerank": {"strategy": "rrf"}, "limit": 3})
    hybrid("3 sub-requests (2 dense + text)", {
        "search": [sub("text_dense", [dense(1, 64)], 3),
                   sub("image_dense", [dense(2, 32)], 3),
                   sub("text_sparse", ["wireless headphones"], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})
    hybrid("10 sub-requests (repeated fields)", {
        "search": [sub("text_dense", [dense(i + 1, 64)], 1) for i in range(10)],
        "rerank": {"strategy": "rrf"}, "limit": 3})
    hybrid("11 sub-requests", {
        "search": [sub("text_dense", [dense(i + 1, 64)], 1) for i in range(11)],
        "rerank": {"strategy": "rrf"}, "limit": 3})
    hybrid("duplicate annsField in 2 subs", {
        "search": [sub("text_dense", [dense(1, 64)], 3), sub("text_dense", [dense(2, 64)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})

    print("\n=== H3. per-sub-request axes ===")
    hybrid("sub with filter", {
        "search": [sub("text_dense", [dense(1, 64)], 3, filter_="id >= 0"),
                   sub("image_dense", [dense(2, 32)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})
    for lim in (0, -1, 16385):
        hybrid(f"sub limit={lim}", {
            "search": [sub("text_dense", [dense(1, 64)], lim),
                       sub("image_dense", [dense(2, 32)], 3)],
            "rerank": {"strategy": "rrf"}, "limit": 5})
    hybrid("sub params nonsense_param", {
        "search": [sub("text_dense", [dense(1, 64)], 3, params={"nonsense_param": 1}),
                   sub("image_dense", [dense(2, 32)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})

    print("\n=== H4. sub-request with nq=2 (docs say one query each) ===")
    hybrid("sub with 2 vectors", {
        "search": [sub("text_dense", [dense(1, 64), dense(2, 64)], 3),
                   sub("image_dense", [dense(3, 32)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})

    print("\n=== H5. rerank strategies and parameters ===")
    base_subs = [sub("text_dense", [dense(1, 64)], 3), sub("image_dense", [dense(2, 32)], 3)]
    hybrid("rrf k=0", {"search": base_subs, "rerank": {"strategy": "rrf", "params": {"k": 0}}, "limit": 5})
    hybrid("rrf k=-1", {"search": base_subs, "rerank": {"strategy": "rrf", "params": {"k": -1}}, "limit": 5})
    hybrid("rrf k=60", {"search": base_subs, "rerank": {"strategy": "rrf", "params": {"k": 60}}, "limit": 5})
    hybrid("rrf k=1000", {"search": base_subs, "rerank": {"strategy": "rrf", "params": {"k": 1000}}, "limit": 5})
    hybrid("rrf k missing", {"search": base_subs, "rerank": {"strategy": "rrf"}, "limit": 5})
    hybrid("weighted [1,1]", {"search": base_subs, "rerank": {"strategy": "weighted", "params": {"weights": [1, 1]}}, "limit": 5})
    hybrid("weighted [1,2]", {"search": base_subs, "rerank": {"strategy": "weighted", "params": {"weights": [1, 2]}}, "limit": 5})
    hybrid("weighted [0.5,0.5]", {"search": base_subs, "rerank": {"strategy": "weighted", "params": {"weights": [0.5, 0.5]}}, "limit": 5})
    hybrid("weighted len mismatch", {"search": base_subs, "rerank": {"strategy": "weighted", "params": {"weights": [1]}}, "limit": 5})
    hybrid("weighted negative", {"search": base_subs, "rerank": {"strategy": "weighted", "params": {"weights": [1, -1]}}, "limit": 5})
    hybrid("weighted sum 0", {"search": base_subs, "rerank": {"strategy": "weighted", "params": {"weights": [1, -1.0]}}, "limit": 5})
    hybrid("nonsense strategy", {"search": base_subs, "rerank": {"strategy": "nonsense"}, "limit": 5})
    hybrid("no rerank block", {"search": base_subs, "limit": 5})

    print("\n=== H6. top-level limit domain ===")
    for lim in (0, 1, 10):
        hybrid(f"top limit={lim}", {"search": base_subs,
                                    "rerank": {"strategy": "rrf"}, "limit": lim})
    hybrid("top limit=100 > sum of sub limits", {"search": base_subs,
                                                 "rerank": {"strategy": "rrf"}, "limit": 100})
    hybrid("top limit missing", {"search": base_subs, "rerank": {"strategy": "rrf"}})

    print("\n=== H7. data forms per field kind ===")
    hybrid("text on BM25 field (valid)", {
        "search": [sub("text_sparse", ["wireless headphones"], 3),
                   sub("image_dense", [dense(2, 32)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})
    hybrid("text on dense field", {
        "search": [sub("text_dense", ["wireless headphones"], 3),
                   sub("image_dense", [dense(2, 32)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})
    hybrid("dense on BM25 sparse field", {
        "search": [sub("text_sparse", [dense(1, 64)], 3),
                   sub("image_dense", [dense(2, 32)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})
    hybrid("sparse dict on BM25 field", {
        "search": [sub("text_sparse", [{"1": 0.5, "10": 0.7}], 3),
                   sub("image_dense", [dense(2, 32)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})

    print("\n=== H8. response semantics (rows, scores, duplicates) ===")
    full = hybrid("rrf k=100 limit=6, all rows", {
        "search": [sub("text_dense", [dense(1, 64)], 4), sub("image_dense", [dense(2, 32)], 4)],
        "rerank": {"strategy": "rrf", "params": {"k": 100}}, "limit": 6}, show_rows=True)
    if full.get("data"):
        print(f"      row keys: {sorted(full['data'][0])}")

    print("\n=== H9. top-level axes: offset / groupingField / filter / outputFields ===")
    hybrid("top offset=2", {"search": base_subs, "rerank": {"strategy": "rrf"},
                            "limit": 5, "offset": 2})
    hybrid("top groupingField", {"search": base_subs, "rerank": {"strategy": "rrf"},
                                 "limit": 5, "groupingField": "category"})
    hybrid("top filter", {"search": base_subs, "rerank": {"strategy": "rrf"},
                          "limit": 5, "filter": "id >= 0"})
    hybrid("outputFields", {"search": base_subs, "rerank": {"strategy": "rrf"},
                            "limit": 3, "outputFields": ["text"]})

    print("\n=== H10. misc: dbName / unknown field / sub timezone ===")
    hybrid("dbName in body", {"dbName": "default", "search": base_subs,
                              "rerank": {"strategy": "rrf"}, "limit": 3})
    hybrid("unknown top-level field", {"search": base_subs, "rerank": {"strategy": "rrf"},
                                       "limit": 3, "nonsenseBodyField": 1})
    hybrid("sub params timezone", {
        "search": [sub("text_dense", [dense(1, 64)], 3, params={"timezone": "Asia/Shanghai"}),
                   sub("image_dense", [dense(2, 32)], 3)],
        "rerank": {"strategy": "rrf"}, "limit": 5})
    return 0


if __name__ == "__main__":
    sys.exit(main())
