"""Minimal reproduction: filtered radius-only range search returns rows outside the radius.

Milvus 3.0.3 accepts a range search that carries only ``radius`` (the upper bound
``range_filter`` is optional), and an unfiltered one honours it. With a selective scalar
filter, however, the response can include candidates below the radius -- one boundary row
for a moderately selective filter, many for a vector whose magnitude is outside the
indexed data's range::

    {"radius": 0.9, "filter": "category == \\"group-3\\""}
      7 rows, last score 0.69458324  (< 0.9)
    {"radius": 0.9, "range_filter": 3e38, "filter": "category == \\"group-3\\""}
      6 rows, all scores >= 0.9
    same query without the filter
      20 rows, all scores >= 0.9

Adding an explicit ``range_filter`` makes the same query behave; its value is irrelevant
(3e38 is a no-op upper bound). The request is accepted and only the returned set violates
the bound, so this is not a client-side syntax error.

Source-level reason: the radius predicate is evaluated in the index/ANN phase on the
approximate distance, while the reported distance is the refined exact one; Milvus's
``ReGenRangeSearchResult`` only sorts/truncates and never re-checks the bound. A selective
filter routes through the filtered path, where the radius is not re-applied after refine
unless ``range_filter`` is present. See ``CONVERSATION_HANDOFF.md`` §8.4 for the code chain.

Usage::

    python scripts/repro_milvus_range_radius.py
    python scripts/repro_milvus_range_radius.py --uri http://host:19530
    python scripts/repro_milvus_range_radius.py --from-run output/run/20261024T052721Z-random/failures.json

Environment fallbacks: ``MILVUS_URI``, ``MILVUS_TOKEN``, ``MILVUS_COLLECTION``.
Exit code 0 means the boundary leak was reproduced and ``range_filter`` fixed it; 1 otherwise.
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
DEFAULT_COLLECTION = os.environ.get("MILVUS_COLLECTION", "vdbfuzz_m1_full")
DEFAULT_FIELD = "image_dense"
DEFAULT_FILTER = 'category == "group-3"'
DEFAULT_RADIUS = 0.9
DEFAULT_LIMIT = 20
RANGE_FILTER_CEILING = 3.0e38

#: The query vector of the archived failure ``q-249e2fb1f691db3b`` (``image_dense``, 32d). It is
#: kept here so the repro does not depend on the run archive; any vector works for the boundary
#: row, but this one was measured to reproduce with the default filter.
ARCHIVED_VECTOR = [
    0.9861476687, -0.7399204216, 0.2895204983, 0.2725530601, -0.9236206811, -0.8546906811,
    0.9383868381, -0.327985414, -0.3423166203, 0.1400466072, -0.8752856351, -0.1139798038,
    -0.1358725959, -0.0588218242, 0.5507986418, 0.8576452367, -0.9398888958, 0.0111684793,
    0.3570762841, -0.5031433179, -0.5678410466, 0.357000945, -0.5425501145, -0.8425887032,
    -0.3309282298, -0.1662156322, -0.1470166641, 0.1693363654, 0.4543713323, -0.703662697,
    -0.6532263929, 0.9957597335,
]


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
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as error:
            return json.loads(error.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            return {"code": None, "message": f"transport: {error}"}


def describe(client: Client, collection: str) -> dict[str, Any]:
    reply = client.post("/v2/vectordb/collections/describe", {"collectionName": collection})
    if reply.get("code") != 0:
        raise SystemExit(f"cannot describe {collection!r}: {reply.get('code')} {reply.get('message')}")
    return reply["data"]


def field_info(schema: dict[str, Any], name: str) -> tuple[int, str]:
    field = next((item for item in schema.get("fields") or [] if item.get("name") == name), None)
    if field is None:
        raise SystemExit(f"vector field {name!r} is not in the schema; pass --vector-field")
    if "Vector" not in str(field.get("type")):
        raise SystemExit(f"{name!r} is {field.get('type')}, not a vector field")
    dim = 0
    for param in field.get("params") or []:
        if param.get("key") == "dim":
            dim = int(param.get("value") or 0)
    metric = next(
        (index.get("metricType") for index in schema.get("indexes") or [] if index.get("fieldName") == name),
        "IP",
    )
    return dim, str(metric or "IP")


def search(
    client: Client,
    collection: str,
    field: str,
    vector: list[float],
    metric: str,
    filter_string: str | None,
    radius: float,
    limit: int,
    range_filter: float | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"radius": radius}
    if range_filter is not None:
        params["range_filter"] = range_filter
    body: dict[str, Any] = {
        "collectionName": collection,
        "data": [vector],
        "annsField": field,
        "limit": limit,
        "searchParams": {"metric_type": metric, "params": params},
    }
    if filter_string:
        body["filter"] = filter_string
    return client.post("/v2/vectordb/entities/search", body)


def scores(reply: dict[str, Any]) -> list[float]:
    rows = reply.get("data") if isinstance(reply.get("data"), list) else []
    return [row.get("distance") for row in rows if isinstance(row, dict) and row.get("distance") is not None]


def bad_rows(reply: dict[str, Any], radius: float) -> list[dict[str, Any]]:
    rows = reply.get("data") if isinstance(reply.get("data"), list) else []
    return [row for row in rows if isinstance(row, dict) and row.get("distance") is not None and row["distance"] < radius]


def report(label: str, reply: dict[str, Any], radius: float) -> int:
    values = scores(reply)
    bad = bad_rows(reply, radius)
    minimum = min(values) if values else None
    print(
        f"  {label:52s} code={str(reply.get('code')):5s} rows={len(values):4d} "
        f"below_radius={len(bad):3d} min={minimum}"
    )
    for row in bad[:4]:
        print(f"      leaked id={row.get('id')} score={row.get('distance')} delta={row['distance'] - radius:+.6f}")
    return len(bad)


def reproduce(client: Client, collection: str, field: str, vector: list[float],
              filter_string: str, radius: float, limit: int) -> int:
    schema = describe(client, collection)
    dim, metric = field_info(schema, field)
    if len(vector) != dim:
        raise SystemExit(f"--vector has {len(vector)} values but {field!r} has dimension {dim}")
    print(f"target={client.base} collection={collection} field={field} metric={metric} dim={dim}")
    print(f"filter={filter_string!r} radius={radius} limit={limit}\n")

    print("== cases")
    radius_only = search(client, collection, field, vector, metric, filter_string, radius, limit)
    leaked = report("filter + radius only", radius_only, radius)

    with_upper = search(
        client, collection, field, vector, metric, filter_string, radius, limit, RANGE_FILTER_CEILING
    )
    fixed = report("filter + radius + explicit range_filter", with_upper, radius)

    no_filter = search(client, collection, field, vector, metric, None, radius, limit)
    unfiltered = report("radius only, no filter", no_filter, radius)

    print("\n== analysis")
    print(f"  radius-only with a filter leaks rows below the radius: {leaked > 0}")
    print(f"  adding range_filter removes them: {fixed == 0}")
    print(f"  the same radius-only query without a filter is clean: {unfiltered == 0}")

    if leaked and fixed == 0 and unfiltered == 0:
        print("\nREPRODUCED: filtered radius-only range search returns boundary candidates below radius.")
        print("Workaround: send range_filter alongside radius (3e38 keeps the upper bound open),")
        print("or drop the scalar filter for the range probe.")
        return 0
    print("\nNOT REPRODUCED on this target/filter/vector; try --filter or --from-run.")
    return 1


def replay_run(client: Client, path: str) -> int:
    """Replay every archived range_bounds case, then replay it with range_filter added."""
    with open(path, encoding="utf-8") as handle:
        records = json.load(handle)
    selected = [
        record
        for record in records
        if any(
            violation.get("kind") == "range_bounds"
            for violation in ((record.get("oracle") or {}).get("violations") or [])
        )
    ]
    print(f"run={path}  archived range_bounds cases: {len(selected)}")
    leaked_total = 0
    fixed_total = 0
    for record in selected:
        body = (record.get("request") or {}).get("body") or {}
        params = ((body.get("searchParams") or {}).get("params") or {})
        radius = float(params.get("radius", 0.0))
        original = client.post("/v2/vectordb/entities/search", body)
        leaked = len(bad_rows(original, radius))

        patched = json.loads(json.dumps(body))
        patched.setdefault("searchParams", {}).setdefault("params", {})["range_filter"] = RANGE_FILTER_CEILING
        replay = client.post("/v2/vectordb/entities/search", patched)
        fixed = len(bad_rows(replay, radius))

        leaked_total += int(leaked > 0)
        fixed_total += int(leaked > 0 and fixed == 0)
        print(
            f"  {record['query']['query_id']} radius={radius} original_below={leaked:3d} "
            f"with_range_filter={fixed:3d}"
        )
    print(f"\nleaked in {leaked_total}/{len(selected)}; fixed by range_filter in {fixed_total}/{len(selected)}")
    return 0 if selected and fixed_total == len(selected) else 1


def parse_vector(text: str) -> list[float]:
    text = text.strip()
    if text.startswith("["):
        return [float(value) for value in json.loads(text)]
    return [float(part) for part in text.split(",") if part.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uri", default=DEFAULT_URI)
    parser.add_argument("--token", default=DEFAULT_TOKEN)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--vector-field", default=DEFAULT_FIELD)
    parser.add_argument("--filter", default=DEFAULT_FILTER)
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--vector", default=None, help="JSON array or comma-separated floats")
    parser.add_argument("--from-run", default=None, help="replay the archived range_bounds cases")
    args = parser.parse_args()

    client = Client(args.uri, args.token)
    if args.from_run:
        return replay_run(client, args.from_run)
    vector = parse_vector(args.vector) if args.vector else list(ARCHIVED_VECTOR)
    return reproduce(client, args.collection, args.vector_field, vector, args.filter, args.radius, args.limit)


if __name__ == "__main__":
    sys.exit(main())
