"""Decisive follow-ups for the grouping probes where the first matrix left ambiguity.

Read-only. Every question below re-measures one thing the first matrix could not
settle (field-name disambiguation, non-strict groupSize semantics, within-group
order, block shape for nq>1 strict mode, scalar endpoint behaviour).

Usage: python scripts\\probe_milvus_grouping2.py [--uri http://host:19530]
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
    def __init__(self, uri: str, token: str):
        self.search_url = f"{uri}/v2/vectordb/entities/search"
        self.query_url = f"{uri}/v2/vectordb/entities/query"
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


def rows_preview(rows: list[dict], fields: tuple[str, ...], limit: int = 10) -> str:
    if not rows:
        return "0 rows"
    parts = [f"({','.join(f'{f}={row.get(f)}' for f in fields)})" for row in rows[:limit]]
    return " ".join(parts)


def main() -> int:
    default_uri, default_token = load_config_defaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default=default_uri)
    parser.add_argument("--token", default=default_token)
    args = parser.parse_args()
    client = Client(args.uri.rstrip("/"), args.token)

    def search(label: str, **overrides) -> dict:
        body = {
            "collectionName": COLL, "data": [vec(1)], "annsField": "embedding",
            "limit": 5, "outputFields": [GROUP_FIELD, "price"],
            "searchParams": {"metric_type": "COSINE", "params": {}},
        }
        body.update(overrides)
        payload = client.call(client.search_url, body)
        rows = payload.get("data") or []
        rows = rows if isinstance(rows, list) else []
        message = (payload.get("message") or "")[:110].replace("\n", " ")
        print(f"  {label:44s} code={payload.get('code')!s:8s} {payload.get('_elapsed_ms')}ms  {len(rows)} rows")
        if message:
            print(f"      {message}")
        return rows

    print(f"target {client.search_url} collection={COLL}\n")

    print("=== G1b. which spellings actually group? (groupSize=2 proves it) ===")
    for spelling in ("groupingField", "groupByField", "group_by_field"):
        rows = search(f"{spelling}, groupSize=2 limit=3",
                      **{spelling: GROUP_FIELD, "groupSize": 2, "limit": 3})
        print(f"      {rows_preview(rows, (GROUP_FIELD, 'id'))}")

    print("\n=== G2b. non-strict groupSize: row-level shape ===")
    for size in (2, 10):
        rows = search(f"groupSize={size} limit=5 strict=False",
                      groupingField=GROUP_FIELD, groupSize=size, limit=5)
        print(f"      {rows_preview(rows, (GROUP_FIELD, 'id'))}")
    rows = search("groupSize=5 limit=2 strict=True",
                  groupingField=GROUP_FIELD, groupSize=5, limit=2, strictGroupSize=True)
    print(f"      {rows_preview(rows, (GROUP_FIELD, 'id'))}")

    print("\n=== G2c. groupSize bound: 10 vs 11 ===")
    search("groupSize=10", groupingField=GROUP_FIELD, groupSize=10, limit=3)
    search("groupSize=11", groupingField=GROUP_FIELD, groupSize=11, limit=3)

    print("\n=== G6b. strict nq>1: is the flat list exactly nq x (limit x groupSize)? ===")
    rows = search("nq=3 limit=4 groupSize=2 strict=True", data=[vec(1), vec(2), vec(3)],
                  groupingField=GROUP_FIELD, groupSize=2, strictGroupSize=True, limit=4)
    print(f"      total={len(rows)} (expect 24 = 3 x 4 x 2); "
          f"{rows_preview(rows, (GROUP_FIELD, 'id'), 16)}")

    print("\n=== G7b. scalar endpoint + groupingField: grouped or silently ignored? ===")
    payload = client.call(client.query_url, {
        "collectionName": COLL, "filter": "doc_id >= 0", "outputFields": [GROUP_FIELD],
        "limit": 5, "groupingField": GROUP_FIELD, "groupSize": 2,
    })
    rows = payload.get("data") or []
    print(f"  scalar query groupingField groupSize=2 limit=5 -> "
          f"code={payload.get('code')} rows={len(rows)} "
          f"{rows_preview(rows if isinstance(rows, list) else [], (GROUP_FIELD, 'id'), 8)}")

    print("\n=== G9b. group field NOT projected: does grouping still happen? ===")
    rows = search("groupSize=2 limit=3 outputFields=[price]",
                  groupingField=GROUP_FIELD, groupSize=2, limit=3, outputFields=["price"])
    print(f"      {len(rows)} rows (3=ignored, up to 6=grouped); keys={sorted(rows[0]) if rows else 'none'}")

    print("\n=== G8b. within-group order under orderByFields ===")
    rows = search("orderBy price:asc groupSize=3 strict limit=4",
                  groupingField=GROUP_FIELD, groupSize=3, strictGroupSize=True, limit=4,
                  orderByFields=["price:asc"])
    print(f"      {rows_preview(rows, (GROUP_FIELD, 'price', 'distance'), 12)}")

    print("\n=== G13. grouping on the string field (category) ===")
    rows = search("groupingField=category groupSize=2 limit=4",
                  groupingField="category", groupSize=2, limit=4,
                  outputFields=["category", "price"])
    print(f"      {rows_preview(rows, ('category', 'id'))}")

    print("\n=== G14. groupSize present but no groupingField ===")
    rows = search("groupSize=2 without groupingField", groupSize=2, limit=5)
    print(f"      {len(rows)} rows {rows_preview(rows, (GROUP_FIELD, 'id'), 6)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
