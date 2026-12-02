"""Check the self-consistency invariants that turn "code 0" into a verdict.

No reference implementation is needed for any of these: they compare the backend against itself.
Read-only (search only). Run it to see which invariants hold on a collection before wiring them
into a run as oracles.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

SEARCH = "http://127.0.0.1:19530/v2/vectordb/entities/search"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
COLL = "vdbfuzz_demo"
VECS = [[((i * (seed + 7)) % 100) / 100.0 - 0.5 for i in range(128)] for seed in (1, 2, 3)]
PASS, FAIL = [], []


def search(**overrides) -> dict:
    body = {
        "collectionName": COLL,
        "data": [VECS[0]],
        "annsField": "embedding",
        "limit": 5,
        "outputFields": ["id", "year", "category", "active"],
        "searchParams": {"metric_type": "COSINE", "params": {}},
    }
    body.update(overrides)
    request = urllib.request.Request(SEARCH, data=json.dumps(body).encode(), headers=H, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        return json.loads(error.read().decode("utf-8", "replace"))


def rows(**overrides) -> list[dict]:
    return search(**overrides).get("data") or []


def check(name: str, ok: bool, detail: str) -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}\n        {detail}")


print("=== 1. distances are ordered within one query's results ===")
top = rows(limit=10)
distances = [row["distance"] for row in top]
check(
    "distance monotone in one result list",
    distances == sorted(distances) or distances == sorted(distances, reverse=True),
    f"{[round(d, 4) for d in distances]} -> {'ascending' if distances == sorted(distances) else 'descending'}",
)

print("\n=== 2. limit=k results are a prefix of limit=k+1 ===")
by_limit = {k: [row["id"] for row in rows(limit=k)] for k in range(1, 6)}
ok = all(by_limit[k] == by_limit[k + 1][:k] for k in range(1, 5))
check("prefix property across limits", ok, f"{by_limit}")

print("\n=== 3. offset=k, limit=m equals limit=k+m without offset ===")
wide = [row["id"] for row in rows(limit=10)]
ok = True
details = []
for k, m in ((0, 5), (3, 2), (5, 5)):
    window = [row["id"] for row in rows(offset=k, limit=m)]
    expected = wide[k : k + m]
    details.append(f"offset={k},limit={m} -> {window == expected}")
    ok = ok and window == expected
check("offset window matches the unpaginated order", ok, "; ".join(details))

print("\n=== 4. filtered top-k is the filtered *prefix* of the filtered full order ===")
# The naive invariant -- filtered(limit=k) subset of unfiltered(limit=k) -- is FALSE and would
# report a phantom bug: top-k is taken per candidate set, so a matching row ranked below k in the
# global order still belongs to the filtered top-k. The relations that do hold are about the
# filtered order itself.
filtered_full = [row["id"] for row in rows(limit=16384, filter="active == true")]
filtered_prefix_ok = all(
    [row["id"] for row in rows(limit=k, filter="active == true")] == filtered_full[:k] for k in (1, 5, 50)
)
check("filtered(limit=k) is a prefix of filtered(limit=all)", filtered_prefix_ok, f"|filtered full|={len(filtered_full)}")

unfiltered_full = {row["id"] for row in rows(limit=16384)}
check("filtered full set is a subset of the whole collection", set(filtered_full) <= unfiltered_full, f"|unfiltered full|={len(unfiltered_full)}")

# ...and the filter must select exactly the matching rows: restrict the full order client-side.
matching = [row["id"] for row in rows(limit=16384) if row.get("active") is True]
check("filtered order equals the full order restricted to matching rows", filtered_full == matching, f"|matching|={len(matching)} vs |filtered|={len(filtered_full)}")

print("\n=== 5. every returned row satisfies the filter it was asked for ===")
int_rows = rows(limit=20, filter="year > 100")
check(
    "year > 100 respected",
    all(isinstance(row.get("year"), int) and row["year"] > 100 for row in int_rows),
    f"{len(int_rows)} rows, years={[row.get('year') for row in int_rows][:8]}",
)
bool_rows = rows(limit=20, filter="active == false")
check(
    "active == false respected",
    all(row.get("active") is False for row in bool_rows),
    f"{len(bool_rows)} rows, active={[row.get('active') for row in bool_rows][:8]}",
)

print("\n=== 6. row count is min(limit, matching rows) ===")
counts = {k: len(rows(limit=k)) for k in (1, 5, 100, 999, 1000, 16384)}
check("count equals limit until the collection runs out", counts[1] == 1 and counts[999] == 999 and counts[1000] == 1000 and counts[16384] == 1000, f"{counts}")

print("\n=== 7. nq>1 returns one contiguous group per query ===")
batch = search(data=VECS, limit=4).get("data") or []
groups = [batch[i * 4 : (i + 1) * 4] for i in range(3)]
ok = len(batch) == 12 and all(
    [row["distance"] for row in group] == sorted((row["distance"] for row in group), reverse=True)
    for group in groups
)
check("three groups of four, each internally ordered", ok, f"{len(batch)} rows, group ids={[[row['id'] for row in g] for g in groups]}")

print("\n=== 8. equivalent spellings agree ===")
ne = {row["id"] for row in rows(limit=20, offset=0, filter='category != "book"')}
not_eq = {row["id"] for row in rows(limit=20, offset=0, filter='not (category == "book")')}
check('"!=" and "not (==)" agree', ne == not_eq, f"|ne|={len(ne)} |not_eq|={len(not_eq)}")

print("\n=== 9. range search respects radius/range_filter ===")
ranged = rows(limit=50, searchParams={"metric_type": "COSINE", "params": {"radius": 0.2, "range_filter": 0.6}})
inside = all(0.2 <= row["distance"] <= 0.6 for row in ranged)
check("distances inside [radius, range_filter]", inside, f"{len(ranged)} rows, distances={[round(row['distance'], 4) for row in ranged][:8]}")

print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("failed invariants: " + ", ".join(FAIL))
sys.exit(1 if FAIL else 0)
