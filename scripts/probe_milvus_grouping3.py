"""Last decisive grouping question: does strict grouping survive when the group
field is NOT projected? (G9b follow-up; strict mode makes row count decisive.)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "milvus_config.json"
COLL = "vdbfuzz_m1_grouping"
GROUP_FIELD = "doc_id"


def vec(seed: int) -> list[float]:
    return [((i * (seed + 7)) % 100) / 100.0 - 0.5 for i in range(128)]


def main() -> int:
    raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    uri = str(raw["connection"]["uri"]).rstrip("/")
    token = str(raw["connection"].get("token", ""))
    url = f"{uri}/v2/vectordb/entities/search"

    def search(label: str, **overrides) -> None:
        body = {
            "collectionName": COLL, "data": [vec(1)], "annsField": "embedding",
            "limit": 5, "outputFields": [GROUP_FIELD],
            "searchParams": {"metric_type": "COSINE", "params": {}},
        }
        body.update(overrides)
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        start = time.perf_counter()
        try:
            with urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8", "replace"))
        except HTTPError as error:
            payload = {"code": error.code, "message": f"HTTP {error.code}"}
        except (URLError, TimeoutError, OSError) as error:
            payload = {"code": "transport", "message": str(error)[:80]}
        rows = payload.get("data") or []
        message = (payload.get("message") or "")[:100].replace("\n", " ")
        print(f"  {label:46s} code={payload.get('code')!s:8s} "
              f"{round((time.perf_counter() - start) * 1000, 1)}ms  {len(rows)} rows")
        if message:
            print(f"      {message}")
        if rows:
            print(f"      keys={sorted(rows[0])} rows="
                  + " ".join(str(r.get(GROUP_FIELD, "?")) for r in rows[:8]))

    print(f"target {url}\n")
    print("=== G9c. strict grouping with and without the group field projected ===")
    search("projected, strict gs=2 limit=2 (expect 4 rows)",
           groupingField=GROUP_FIELD, groupSize=2, strictGroupSize=True, limit=2)
    search("NOT projected, strict gs=2 limit=2",
           groupingField=GROUP_FIELD, groupSize=2, strictGroupSize=True, limit=2,
           outputFields=["price"])
    search("projected, strict gs=2 limit=2 + orderBy",
           groupingField=GROUP_FIELD, groupSize=2, strictGroupSize=True, limit=2,
           orderByFields=["price:asc"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
