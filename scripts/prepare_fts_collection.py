"""Create and seed ``vdbfuzz_p2_fts``: the collection the text-match probes need.

The existing ``vdbfuzz_1026`` / ``vdbfuzz_m1_full`` collections predate ``enable_match`` and cannot
be altered (schema changes are not in-place), so TEXT_MATCH / PHRASE_MATCH need a new collection.
This script builds it with two analysed text fields:

* ``text``    -- standard analyzer, ``enable_match`` on, BM25 function ``text_sparse``
* ``text_en`` -- english analyzer, ``enable_match`` on, BM25 function ``text_en_sparse``

Same document goes into both fields, so the two analyzers can be compared on identical text
(stemming and stop-word behaviour show up as different token sets and different match sets).

The corpus deliberately contains: stop words, stem pairs (fox/foxes, run/running), punctuation,
quotes/backslashes, and Chinese segments. ``product number <id>`` appears in every row, which gives
two tokens with df = row count; the other pools give a spread of lower document frequencies.

Usage:
  python scripts\\prepare_fts_collection.py [--reset] [--rows 1200] [--seed 17]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import (  # noqa: E402
    MilvusDataPreparer,
    MilvusRestClient,
    MilvusSetupConfig,
    MilvusSetupError,
)

DEFAULT_CONFIG = PROJECT_ROOT / "milvus_config_fts.json"
COLLECTION = "vdbfuzz_p2_fts"

ADJECTIVES = [
    "wireless", "compact", "portable", "waterproof", "lightweight", "stainless",
    "blue", "black", "white", "red", "green", "ergonomic", "noise-cancelling", "heavy-duty",
]
NOUNS = [
    "camera", "speaker", "desk", "mug", "keyboard", "headphones", "backpack", "lamp",
    "watch", "bottle", "chair", "notebook", "mouse", "monitor",
]
STEMS = ["fox", "foxes", "run", "running", "quick", "quickly", "wire", "wired", "connect", "connected"]
STOPWORDS = ["the", "a", "of", "and", "to", "with", "for"]
PUNCTUATION = ["", ",", ";", " -", " (v2)"]
ODD = ["wire-less", '"quoted"', "path\\name", "v2.0", "under_score"]
CHINESE = ["无线耳机很好用", "便携式音箱", "蓝色背包", "办公室椅子", "安静的键盘"]


def make_document(row_id: int, rng: random.Random) -> str:
    """One deterministic document, rich in the shapes the text probes need."""
    parts: list[str] = []
    if rng.random() < 0.55:
        parts.append(rng.choice(ADJECTIVES))
    parts.append(rng.choice(NOUNS))
    if rng.random() < 0.45:
        parts.append(rng.choice(STEMS))
    if rng.random() < 0.35:
        parts.append(rng.choice(STOPWORDS))
    if rng.random() < 0.10:
        parts.append(rng.choice(ODD))
    if row_id % 40 == 0:
        parts.append(rng.choice(CHINESE))
    suffix = f"product number {row_id}"
    parts.append(suffix)
    document = " ".join(parts)
    if rng.random() < 0.20:
        document += rng.choice(PUNCTUATION)
    return document


class FtsPreparer(MilvusDataPreparer):
    """The generic preparer, but every text field gets the same rich document per row."""

    def _entity(self, row_id: int, rng: random.Random) -> dict[str, Any]:
        entity = super()._entity(row_id, rng)
        document = make_document(row_id, rng)
        for text in self.config.text_fields:
            entity[text.name] = document
        return entity


def load_config(path: Path) -> MilvusSetupConfig:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return MilvusSetupConfig.from_dict(raw)


def collection_exists(client: MilvusRestClient, name: str) -> bool:
    reply = client.post(
        "/v2/vectordb/collections/has",
        {"dbName": client.config.database, "collectionName": name},
    )
    return bool(reply.get("data", {}).get("has", False))


def drop_collection(client: MilvusRestClient, name: str) -> None:
    client.post(
        "/v2/vectordb/collections/drop",
        {"dbName": client.config.database, "collectionName": name},
    )


def describe(client: MilvusRestClient, name: str) -> dict[str, Any]:
    reply = client.post(
        "/v2/vectordb/collections/describe",
        {"dbName": client.config.database, "collectionName": name},
    )
    return reply.get("data", {})


def count_rows(client: MilvusRestClient, name: str) -> int | None:
    reply = client.post(
        "/v2/vectordb/entities/query",
        {
            "dbName": client.config.database,
            "collectionName": name,
            "filter": "",
            "outputFields": ["count(*)"],
            "limit": 1,
        },
    )
    rows = reply.get("data") or []
    if rows and isinstance(rows[0], dict):
        return rows[0].get("count(*)")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Create and seed the vdbfuzz_p2_fts collection")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--reset", action="store_true", help="drop the collection first")
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    if args.rows is not None:
        config = replace(config, row_count=args.rows)
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    if config.collection != COLLECTION:
        print(f"warning: config collection is {config.collection!r}, expected {COLLECTION!r}",
              file=sys.stderr)
    client = MilvusRestClient(config)
    print(f"target {config.uri} db={config.database} collection={config.collection}")

    if args.reset and collection_exists(client, config.collection):
        drop_collection(client, config.collection)
        print("  dropped existing collection")
        time.sleep(2)

    try:
        result = FtsPreparer(config).prepare()
    except MilvusSetupError as error:
        # Collection creation is not atomic (a half-created collection can remain after a rejected
        # index/function), so a failed first attempt is cleaned up and retried once.
        print(f"  first attempt failed: {error}", file=sys.stderr)
        if collection_exists(client, config.collection):
            drop_collection(client, config.collection)
            print("  dropped leftover collection; retrying once")
            time.sleep(2)
            result = FtsPreparer(config).prepare()
        else:
            raise
    print(f"  created={result['created']} upserted={result['upserted']}")

    info = describe(client, config.collection)
    fields = {field.get("name"): field for field in info.get("fields", [])}
    for name in ("text", "text_en"):
        field = fields.get(name, {})
        params = {item.get("key"): item.get("value") for item in field.get("params", [])}
        print(f"  {name}: type={field.get('type')} params={params}")
    print(f"  functions={info.get('functions')}")
    print(f"  indexes={info.get('indexes')}")
    print(f"  row_count={count_rows(client, config.collection)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
