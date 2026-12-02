"""Probe the grouping-search surface of Milvus REST v2 (M1, grouping family).

Read-only: every request is a search/query, nothing is created or dropped. Each probe
prints code, latency, row count and -- when grouping is in play -- the group sequence
so the wire semantics (limit = groups, group_size, strict_group_size, offset, orderBy)
are evidence rather than folklore.

Needs ``vdbfuzz_m1_grouping`` (scripts/prepare_m1_collections.py). Points at the
target in milvus_config.json unless --uri overrides it.

Usage:
  python scripts\\probe_milvus_grouping.py [--uri http://host:19530] [--token root:Milvus]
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
COLL = "vdbfuzz_m1_grouping"
GROUP_FIELD = "doc_id"


def load_config_defaults() -> tuple[str, str]:
    raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    connection = raw.get("connection", {})
    return str(connection.get("uri", "")).rstrip("/"), str(connection.get("token", ""))


def vec(seed: int) -> list[float]:
    return [((i * (seed + 7)) % 100) / 100.0 - 0.5 for i in range(128)]


class Client:
    def __init__(self, uri: str, token: str, collection: str):
        self.search_url = f"{uri}/v2/vectordb/entities/search"
        self.query_url = f"{uri}/v2/vectordb/entities/query"
        self.describe_url = f"{uri}/v2/vectordb/collections/describe"
        self.token = token
        self.collection = collection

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


def group_sequence(rows: list[dict], field: str) -> str:
    """Runs of consecutive equal group values, so contiguity is visible."""
    if not rows:
        return "0 rows"
    runs: list[tuple] = []
    for row in rows:
        value = row.get(field)
        if runs and runs[-1][0] == value:
            runs[-1] = (runs[-1][0], runs[-1][1] + 1)
        else:
            runs.append((value, 1))
    shown = " ".join(f"{v}x{n}" for v, n in runs[:12])
    if len(runs) > 12:
        shown += f" ... ({len(runs)} groups total)"
    return shown


def rows_preview(rows: list[dict], fields: tuple[str, ...], limit: int = 6) -> str:
    if not rows:
        return "0 rows"
    parts = []
    for row in rows[:limit]:
        parts.append("(" + ",".join(f"{f}={row.get(f)}" for f in fields) + ")")
    return " ".join(parts)


def main() -> int:
    default_uri, default_token = load_config_defaults()
    parser = argparse.ArgumentParser(description="Probe grouping search on Milvus REST v2")
    parser.add_argument("--uri", default=default_uri)
    parser.add_argument("--token", default=default_token)
    parser.add_argument("--collection", default=COLL)
    args = parser.parse_args()
    client = Client(args.uri.rstrip("/"), args.token, args.collection)

    def search(label: str, **overrides) -> dict:
        body = {
            "collectionName": client.collection,
            "data": [vec(1)],
            "annsField": "embedding",
            "limit": 5,
            "outputFields": [GROUP_FIELD, "price"],
            "searchParams": {"metric_type": "COSINE", "params": {}},
        }
        body.update(overrides)
        payload = client.call(client.search_url, body)
        rows = payload.get("data") or []
        rows = rows if isinstance(rows, list) else []
        grouped = GROUP_FIELD if any(GROUP_FIELD in (r or {}) for r in rows) else None
        shape = group_sequence(rows, GROUP_FIELD) if grouped else f"{len(rows)} rows"
        message = (payload.get("message") or "")[:130].replace("\n", " ")
        print(f"  {label:42s} code={payload.get('code')!s:8s} {payload.get('_elapsed_ms')}ms  {shape}")
        if message:
            print(f"      {message}")
        return payload

    print(f"target {client.search_url} collection={client.collection}\n")

    print("=== G0. schema and group distributions ===")
    describe = client.call(client.describe_url, {"collectionName": client.collection})
    if describe.get("code") == 0:
        fields = (describe.get("data") or {}).get("fields") or []
        print("  fields: " + ", ".join(f"{f.get('name')}:{f.get('dataType')}" for f in fields))
    profile = client.call(client.query_url, {
        "collectionName": client.collection, "filter": "",
        "outputFields": [GROUP_FIELD, "category"], "limit": 16384,
    })
    rows = profile.get("data") or []
    if isinstance(rows, list) and rows:
        from collections import Counter
        doc_counts = Counter(r.get(GROUP_FIELD) for r in rows)
        cat_counts = Counter(r.get("category") for r in rows)
        sizes = sorted(doc_counts.values())
        print(f"  rows={len(rows)} doc_id distinct={len(doc_counts)} "
              f"sizes[min/med/max]={sizes[0]}/{sizes[len(sizes)//2]}/{sizes[-1]}")
        print(f"  category distinct={len(cat_counts)} sizes={sorted(cat_counts.values())[:12]}")

    print("\n=== G1. the grouping field's wire name ===")
    search("groupingField (docs spelling)", groupingField=GROUP_FIELD, limit=3)
    search("groupByField", groupByField=GROUP_FIELD, limit=3)
    search("group_by_field", group_by_field=GROUP_FIELD, limit=3)

    print("\n=== G2. groupSize domain ===")
    for size in (None, 0, -1, 1, 2, 10, 16384):
        overrides = {"groupingField": GROUP_FIELD, "limit": 5}
        if size is not None:
            overrides["groupSize"] = size
        search(f"groupSize={size}", **overrides)
    search("groupSize=5 with limit=2", groupingField=GROUP_FIELD, groupSize=5, limit=2)

    print("\n=== G3. strict_group_size on skewed data ===")
    for strict in (False, True, True):
        search(f"limit=10 groupSize=3 strict={strict}",
               groupingField=GROUP_FIELD, groupSize=3, strictGroupSize=strict, limit=10)
    search("limit=10 groupSize=10 strict=True",
           groupingField=GROUP_FIELD, groupSize=10, strictGroupSize=True, limit=10)

    print("\n=== G4. limit domain with grouping ===")
    for lim in (0, -1, 1, 5, 16385):
        search(f"limit={lim}", groupingField=GROUP_FIELD, groupSize=2, limit=lim)

    print("\n=== G5. offset + grouping: groups or rows? ===")
    base = search("offset=0", groupingField=GROUP_FIELD, groupSize=1, limit=5, offset=0)
    paged = search("offset=2", groupingField=GROUP_FIELD, groupSize=1, limit=5, offset=2)
    b = (base.get("data") or [])[:3]
    p = (paged.get("data") or [])[:3]
    print(f"      base rows:   {rows_preview(b, (GROUP_FIELD, 'id', 'distance'))}")
    print(f"      offset=2:    {rows_preview(p, (GROUP_FIELD, 'id', 'distance'))}")
    search("offset=1 limit=1", groupingField=GROUP_FIELD, groupSize=1, limit=1, offset=1)

    print("\n=== G6. nq>1 with grouping: block shape ===")
    payload = search("3 vectors, limit=4 groupSize=2", data=[vec(1), vec(2), vec(3)],
                     groupingField=GROUP_FIELD, groupSize=2, limit=4)
    print(f"      first rows: {rows_preview((payload.get('data') or [])[:12], ('id', GROUP_FIELD, 'distance'))}")

    print("\n=== G7. range search + grouping; scalar endpoint + groupingField ===")
    search("range + grouping", groupingField=GROUP_FIELD, limit=5,
           searchParams={"metric_type": "COSINE",
                         "params": {"radius": 0.0, "range_filter": 1.0}})
    q = client.call(client.query_url, {
        "collectionName": client.collection, "filter": "doc_id >= 0",
        "outputFields": [GROUP_FIELD], "limit": 5, "groupingField": GROUP_FIELD,
    })
    print(f"  scalar query + groupingField -> code={q.get('code')} "
          f"{(q.get('message') or '')[:90]}")

    print("\n=== G8. orderByFields ===")
    order_fields = [GROUP_FIELD, "price"]
    for spec in (["price:asc"], ["price:desc"], ["price:asc", "doc_id:desc"],
                 ["nope:asc"], ["price:sideways"]):
        payload = search(f"orderBy {spec}", groupingField=GROUP_FIELD, groupSize=1,
                         limit=6, outputFields=order_fields, orderByFields=spec)
        print(f"      rows: {rows_preview((payload.get('data') or [])[:8], (GROUP_FIELD, 'price', 'distance'), 8)}")

    print("\n=== G9. group field oddities ===")
    search("groupingField NOT in outputFields", groupingField=GROUP_FIELD, limit=3,
           outputFields=["price"])
    search("groupingField nonexistent", groupingField="nope", limit=3)
    search("groupingField on the vector field", groupingField="embedding", limit=3)

    print("\n=== G10. rank_group_scorer and strictGroupSize types ===")
    search("rank_group_scorer=1 in params", groupingField=GROUP_FIELD, limit=3,
           searchParams={"metric_type": "COSINE", "params": {"rank_group_scorer": 1}})
    search("strictGroupSize=\"yes\"", groupingField=GROUP_FIELD, limit=3, strictGroupSize="yes")
    search("strictGroupSize=1", groupingField=GROUP_FIELD, limit=3, strictGroupSize=1)

    print("\n=== G11. grouping with filter / consistencyLevel ===")
    search("grouping + filter", groupingField=GROUP_FIELD, limit=4,
           filter="doc_id < 10")
    search("grouping + consistencyLevel=Strong", groupingField=GROUP_FIELD, limit=4,
           consistencyLevel="Strong")
    return 0


if __name__ == "__main__":
    sys.exit(main())
