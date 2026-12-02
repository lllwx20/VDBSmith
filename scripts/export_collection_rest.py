"""Export a collection to JSONL through the REST v2 query endpoint.

Attu's export can fail with ``Export ended early: exported 0 of 1200 rows`` on
Milvus 3.0 while the query endpoint itself returns every row. This helper uses
the same query endpoint with ``outputFields: ["*"]`` and pages by ``offset`` so
the data can still be exported (and inspected) without Attu.

Usage:
    python scripts/export_collection_rest.py --collection vdbfuzz_m1_full --output output/m1_export.jsonl
    python scripts/export_collection_rest.py --uri http://host:19530 --token root:Milvus \
        --collection my_collection --filter 'id >= 0' --page-size 1000 --output data.jsonl

The script is read-only. Rows are written one JSON object per line in query order.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

DEFAULT_URI = os.environ.get("MILVUS_URI", "http://172.29.7.236:19530")
DEFAULT_TOKEN = os.environ.get("MILVUS_TOKEN", "root:Milvus")


def query(client: "Client", collection: str, offset: int, limit: int, filter_string: str | None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "collectionName": collection,
        "outputFields": ["*"],
        "limit": limit,
        "offset": offset,
    }
    if filter_string:
        body["filter"] = filter_string
    return client.post("/v2/vectordb/entities/query", body)


class Client:
    def __init__(self, uri: str, token: str) -> None:
        self.base = uri.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base}{path}", data=json.dumps(body).encode(), headers=self.headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as error:
            return json.loads(error.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise SystemExit(f"cannot reach {self.base}: {error}") from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uri", default=DEFAULT_URI)
    parser.add_argument("--token", default=DEFAULT_TOKEN)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--filter", default=None, help="optional scalar predicate; omit to export every row")
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.page_size < 1:
        raise SystemExit("--page-size must be positive")
    client = Client(args.uri, args.token)
    written = 0
    offset = 0
    with open(args.output, "w", encoding="utf-8") as handle:
        while True:
            reply = query(client, args.collection, offset, args.page_size, args.filter)
            if reply.get("code") != 0:
                raise SystemExit(f"query failed at offset {offset}: {reply.get('code')} {reply.get('message')}")
            rows = reply.get("data") if isinstance(reply.get("data"), list) else []
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += len(rows)
            if len(rows) < args.page_size:
                break
            offset += len(rows)
            print(f"  exported {written} rows ...", file=sys.stderr)
    print(f"exported {written} rows from {args.collection!r} to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
