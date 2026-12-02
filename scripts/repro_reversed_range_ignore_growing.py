"""Probe what the search endpoint does with an out-of-order range pair.

A generated query carried ``radius=10, range_filter=1`` on a COSINE collection -- an order the
backend's own rule rejects. The endpoint answered HTTP 200 with code ``2000`` and a raw C++ assert
from segcore (``RangeSearchHelper.cpp``), not with a parameter error. This probe separates the two
questions that follow: does the server refuse the pair consistently, and does ``ignore_growing``
change which layer refuses it.

The matrix is (pair order) x (ignore_growing) x (filtered or not), because a filtered range search
has produced different behaviour from an unfiltered one on this build.

    python scripts/repro_reversed_range_ignore_growing.py --target http://127.0.0.1:19530
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import (  # noqa: E402
    MilvusDataPreparer,
    MilvusRestClient,
    MilvusSetupConfig,
    MilvusSetupError,
)

DIMENSION = 32
ROWS = 200

#: (label, the two range parameters) -- the correct pair first, so the baseline is always visible.
PAIRS: tuple[tuple[str, dict], ...] = (
    ("correct   radius=0.1 range_filter=0.9", {"radius": 0.1, "range_filter": 0.9}),
    ("reversed  radius=10 range_filter=1", {"radius": 10.0, "range_filter": 1.0}),
    ("equal     radius=1 range_filter=1", {"radius": 1.0, "range_filter": 1.0}),
    ("radius only            =0.5", {"radius": 0.5}),
    ("range_filter only       =0.9", {"range_filter": 0.9}),
)


def config_for(target: str, collection: str) -> MilvusSetupConfig:
    document = {
        "connection": {"uri": target, "token": "", "database": "default", "timeout": 30},
        "dataset": {
            "collection": collection,
            "primary_field": "id",
            "vector_fields": [{"name": "embedding", "dimension": DIMENSION, "metric": "COSINE"}],
            "row_count": ROWS,
            "batch_size": 100,
            "seed": 31,
            "scalar_fields": {"doc_id": "int", "price": "int", "category": "string"},
        },
    }
    return MilvusSetupConfig.from_dict(document)


def search(client: MilvusRestClient, setup: MilvusSetupConfig, params: dict, filtered: bool) -> tuple:
    vector = [round(random.uniform(-1, 1), 6) for _ in range(DIMENSION)]
    body = {
        "collectionName": setup.collection,
        "data": [vector],
        "annsField": setup.vector_field,
        "limit": 8,
        "outputFields": ["doc_id"],
        "searchParams": {"metric_type": "COSINE", "params": params},
    }
    if filtered:
        body["filter"] = "id >= 0"
    try:
        answer = client.post("/v2/vectordb/entities/search", body)
    except (MilvusSetupError, OSError) as error:
        return "raise", str(error)[:150]
    code = answer.get("code")
    message = str(answer.get("message") or "")
    rows = answer.get("data") or []
    return code, f"{message[:130]}" if message else f"rows={len(rows)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe reversed range pairs on the search endpoint")
    parser.add_argument("--target", default="http://127.0.0.1:19530")
    parser.add_argument("--collection", default="vdbsmith_rr_probe")
    parser.add_argument("--keep", action="store_true", help="keep the probe collection")
    args = parser.parse_args(argv)

    setup = config_for(args.target, args.collection)
    client = MilvusRestClient(setup)
    body = {"dbName": setup.database, "collectionName": setup.collection}
    try:
        client.post("/v2/vectordb/collections/drop", dict(body))
    except MilvusSetupError:
        pass
    print(f"preparing {setup.collection} ({ROWS} rows, {DIMENSION}d COSINE)")
    MilvusDataPreparer(setup).prepare()
    client.post("/v2/vectordb/collections/load", dict(body))

    print()
    print(f"{'pair':38s} {'ignore_growing':14s} {'filter':8s} {'code':6s} message")
    print("-" * 118)
    rows: list[dict] = []
    try:
        for label, pair in PAIRS:
            for ignore in (False, True):
                for filtered in (False, True):
                    params = dict(pair)
                    if ignore:
                        params["ignore_growing"] = True
                    code, detail = search(client, setup, params, filtered)
                    print(f"{label:38s} {str(ignore):14s} {str(filtered):8s} {str(code):6s} {detail}")
                    rows.append(
                        {"pair": label, "ignore_growing": ignore, "filter": filtered,
                         "code": code, "detail": detail}
                    )
    finally:
        if not args.keep:
            try:
                client.post("/v2/vectordb/collections/release", dict(body))
            except MilvusSetupError:
                pass
            try:
                client.post("/v2/vectordb/collections/drop", dict(body))
            except MilvusSetupError as error:
                print(f"warning: cannot drop {setup.collection}: {error}", file=sys.stderr)

    out = PROJECT_ROOT / "output" / "reversed_range_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
