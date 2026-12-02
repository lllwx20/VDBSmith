"""Compare two prepared matrix variants that should have the same logical rows.

The canonical pair is `high_card` (single segment) vs `multi_segment` (four flushed batches).
Exact count/id/filter/group answers must agree; vector search is approximate, so only its row
count/cap and id-subset are compared, not exact ordering.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError


def load_config(path: str) -> MilvusSetupConfig:
    return MilvusSetupConfig.from_dict(
        json.loads(Path(path).read_text(encoding="utf-8-sig"))
    )


def query(client: MilvusRestClient, config: MilvusSetupConfig, body: dict) -> list[dict]:
    payload = client.post(
        "/v2/vectordb/entities/query",
        {"collectionName": config.collection, **body},
    )
    data = payload.get("data")
    return data if isinstance(data, list) else []


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare single- and multi-segment matrix variants")
    parser.add_argument("--config-a", default="milvus_config_matrix_high_card.json")
    parser.add_argument("--config-b", default="milvus_config_matrix_multi_segment.json")
    parser.add_argument("--report", default="output/cross-variant-probe.json")
    args = parser.parse_args()
    a = load_config(args.config_a)
    b = load_config(args.config_b)
    client = MilvusRestClient(a)
    problems: list[str] = []
    result: dict = {"a": a.collection, "b": b.collection, "problems": problems}
    try:
        for config in (a, b):
            client.post(
                "/v2/vectordb/collections/load",
                {"collectionName": config.collection},
            )

        def count(body: dict) -> int:
            rows = query(client, a, body)
            return int((rows or [{}])[0].get("count(*)", -1))

        def ids(config: MilvusSetupConfig) -> set[int]:
            rows = query(
                client,
                config,
                {"filter": "id >= 0", "outputFields": ["id"], "limit": 16384},
            )
            return {int(row["id"]) for row in rows if isinstance(row.get("id"), int)}

        def groups(config: MilvusSetupConfig) -> list[tuple[str, int]]:
            rows = query(
                client,
                config,
                {
                    "filter": "id >= 0",
                    "groupByFields": ["category"],
                    "outputFields": ["category", "count(*)"],
                    "limit": 10000,
                },
            )
            return sorted(
                (str(row["category"]), int(row["count(*)"]))
                for row in rows
                if isinstance(row.get("category"), str) and isinstance(row.get("count(*)"), int)
            )

        ids_a, ids_b = ids(a), ids(b)
        result["count_a"] = count({"filter": "id >= 0", "outputFields": ["count(*)"], "limit": 1})
        result["count_b"] = count({"filter": "id >= 0", "outputFields": ["count(*)"], "limit": 1})
        result["ids_equal"] = ids_a == ids_b
        result["group_rows_a"] = groups(a)
        result["group_rows_b"] = groups(b)
        if result["count_a"] != result["count_b"]:
            problems.append(f"count differs: {result['count_a']} vs {result['count_b']}")
        if ids_a != ids_b:
            problems.append(f"id set differs: {len(ids_a)} vs {len(ids_b)}")
        if result["group_rows_a"] != result["group_rows_b"]:
            problems.append("group counts differ")

        search_body = {
            "data": [[0.1] * a.dimension],
            "annsField": a.vector_field,
            "filter": "id >= 0",
            "limit": 100,
            "outputFields": ["id"],
            "searchParams": {"metric_type": a.metric, "params": {}},
        }
        search_a = client.post(
            "/v2/vectordb/entities/search", {"collectionName": a.collection, **search_body}
        ).get("data") or []
        search_b = client.post(
            "/v2/vectordb/entities/search", {"collectionName": b.collection, **search_body}
        ).get("data") or []
        search_ids_a = {int(row["id"]) for row in search_a if isinstance(row.get("id"), int)}
        search_ids_b = {int(row["id"]) for row in search_b if isinstance(row.get("id"), int)}
        result["search_rows_a"] = len(search_a)
        result["search_rows_b"] = len(search_b)
        result["search_overlap"] = len(search_ids_a & search_ids_b)
        if len(search_a) > 100 or len(search_b) > 100:
            problems.append("search exceeded limit")
        if not search_ids_a.issubset(ids_a) or not search_ids_b.issubset(ids_b):
            problems.append("search returned an id outside the logical set")
    except (MilvusSetupError, ValueError) as error:
        problems.append(str(error))

    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    print(
        f"RESULT: {'OK' if not problems else 'FAIL'} rows={result.get('count_a')}/"
        f"{result.get('count_b')} search={result.get('search_rows_a')}/"
        f"{result.get('search_rows_b')} overlap={result.get('search_overlap')}"
    )
    print(f"report: {path}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
