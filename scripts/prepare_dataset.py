"""Create/seed one Milvus collection from a config file.

Unlike `python -m vdbsmith --prepare`, this wrapper optionally drops the target first, so a
matrix variant is reproducible. The same command works for the normal configs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import (
    MilvusDataPreparer,
    MilvusRestClient,
    MilvusSetupConfig,
    MilvusSetupError,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create/seed a collection from a config")
    parser.add_argument("--config", required=True)
    parser.add_argument("--reset", action="store_true", help="drop the target collection first")
    args = parser.parse_args()
    try:
        config = MilvusSetupConfig.from_dict(
            json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        )
        client = MilvusRestClient(config)
        exists = client.post(
            "/v2/vectordb/collections/has",
            {"dbName": config.database, "collectionName": config.collection},
        ).get("data", {}).get("has", False)
        if args.reset and exists:
            client.post(
                "/v2/vectordb/collections/drop",
                {"dbName": config.database, "collectionName": config.collection},
            )
        result = MilvusDataPreparer(config).prepare()
    except (OSError, json.JSONDecodeError, ValueError, MilvusSetupError) as error:
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        return 1
    result["droppedFirst"] = bool(args.reset and exists)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"RESULT: OK collection={config.collection}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
