"""Partition lifecycle probe for the stateful collection.

Creates a partition, loads it, inserts one row, verifies that:
  * the row is visible through `partitionNames=[partition]`;
  * the row is not visible through the default partition;
then releases and drops the partition. This is intentionally separate from the ledger loop:
partition membership is a predicate, not a row-state mutation on the default partition.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError


def main() -> int:
    parser = argparse.ArgumentParser(description="Partition lifecycle probe")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "milvus_config_state.json"))
    parser.add_argument("--partition", default="state_partition_probe")
    parser.add_argument("--keep", action="store_true", help="keep the partition and row for inspection")
    args = parser.parse_args()

    raw = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    config = MilvusSetupConfig.from_dict(raw)
    client = MilvusRestClient(config)
    name = args.partition
    created = False
    inserted_id: int | None = None
    try:
        client.post(
            "/v2/vectordb/partitions/create",
            {"collectionName": config.collection, "partitionName": name},
        )
        created = True
        client.post(
            "/v2/vectordb/partitions/load",
            {"collectionName": config.collection, "partitionNames": [name]},
        )

        existing = client.post(
            "/v2/vectordb/entities/query",
            {
                "collectionName": config.collection,
                "filter": "id >= 0",
                "outputFields": ["id"],
                "limit": 16384,
            },
        ).get("data") or []
        inserted_id = max((int(row["id"]) for row in existing if "id" in row), default=-1) + 1
        vector = [0.25] * config.vector_fields[0].dimension
        client.post(
            "/v2/vectordb/entities/insert",
            {
                "collectionName": config.collection,
                "partitionName": name,
                "data": [
                    {
                        "id": inserted_id,
                        "embedding": vector,
                        "doc_id": 99,
                        "price": 999,
                        "category": "partition-probe",
                    }
                ],
            },
        )

        def query(partition_names: list[str] | None) -> set[int]:
            body = {
                "collectionName": config.collection,
                "filter": f"id == {inserted_id}",
                "outputFields": ["id", "category"],
                "limit": 10,
            }
            if partition_names is not None:
                body["partitionNames"] = partition_names
            rows = client.post("/v2/vectordb/entities/query", body).get("data") or []
            return {int(row["id"]) for row in rows if isinstance(row.get("id"), int)}

        in_partition = query([name])
        deadline = time.monotonic() + 10
        while in_partition != {inserted_id} and time.monotonic() < deadline:
            time.sleep(0.25)
            in_partition = query([name])
        in_default = query(["_default"])
        if in_partition != {inserted_id}:
            raise AssertionError(f"partition query returned {sorted(in_partition)}, expected {[inserted_id]}")
        if in_default:
            raise AssertionError(f"_default partition leaked partition id(s) {sorted(in_default)}")
        print(
            f"RESULT: OK collection={config.collection} partition={name} id={inserted_id} "
            f"partition_rows=1 default_rows=0"
        )
        return 0
    except (MilvusSetupError, AssertionError) as error:
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        return 1
    finally:
        if created and not args.keep:
            try:
                client.post(
                    "/v2/vectordb/partitions/release",
                    {"collectionName": config.collection, "partitionNames": [name]},
                )
            except MilvusSetupError:
                pass
            try:
                client.post(
                    "/v2/vectordb/partitions/drop",
                    {"collectionName": config.collection, "partitionName": name},
                )
            except MilvusSetupError as error:
                print(f"cleanup warning: {error}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
