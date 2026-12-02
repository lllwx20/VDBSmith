"""What does the random phase actually emit? (dry run: no requests are sent)

Prints the endpoint and the sub-kind mix, so "search or query" is answered with numbers from the
generator rather than from reading the adapter by eye.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vdbsmith.adapters.milvus import MILVUS_VOCABULARY, MilvusAdapter  # noqa: E402
from vdbsmith.engine import FuzzEngine  # noqa: E402
from vdbsmith.expressions import shape  # noqa: E402
from vdbsmith.generator import QueryGenerator  # noqa: E402
from vdbsmith.models import Phase  # noqa: E402
from vdbsmith.state import StateProfile  # noqa: E402


def build_state() -> StateProfile:
    return StateProfile(
        collection="vdbfuzz_demo",
        vector_fields={"embedding": 128},
        metric="COSINE",
        scalar_fields={"year": "int", "category": "string", "active": "bool"},
        output_fields=("year", "category", "active"),
        row_count=1000,
    )


count = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7

adapter = MilvusAdapter()
generator = QueryGenerator(build_state(), seed, vocabulary=MILVUS_VOCABULARY)
# The engine narrows the generator the way a run does; without an executor nothing is sent.
FuzzEngine(generator, adapter)

endpoints: collections.Counter = collections.Counter()
kinds: collections.Counter = collections.Counter()
subkinds: collections.Counter = collections.Counter()
shapes: collections.Counter = collections.Counter()
limits: collections.Counter = collections.Counter()
for query in generator.generate(count, Phase.RANDOM):
    request = adapter.serialize(query)
    endpoints[request.path] += 1
    kinds[query.kind.value] += 1
    if query.kind.value == "filtered_vector":
        shapes["tree" if shape(query.filter) not in {"==", "!=", ">", ">=", "<", "<="} else "single comparison"] += 1
    bucket = "1..20" if query.limit <= 20 else ("21..1000" if query.limit <= 1000 else ("1001..16374" if query.limit < 16375 else "16375..16384"))
    limits[bucket] += 1
    params = query.search_params
    if "radius" in params or "range_filter" in params:
        subkinds["range search (radius/range_filter)"] += 1
    if query.offset is not None:
        subkinds["paginated (offset)"] += 1
    if query.nq() > 1:
        subkinds[f"batch (nq={query.nq()})"] += 1
    if query.filter is None:
        subkinds["plain top-k (no filter)"] += 1

print(f"{count} random queries, seed={seed}")
print("\nendpoint:")
for path, hits in endpoints.most_common():
    print(f"  {path:40s} {hits:5d}")
print("\nkind:")
for name, hits in kinds.most_common():
    print(f"  {name:40s} {hits:5d}")
print("\nfilter shape (filtered queries only):")
for name, hits in shapes.most_common():
    print(f"  {name:40s} {hits:5d}")
print("\nrequest-level axes (a query can carry several):")
for name, hits in subkinds.most_common():
    print(f"  {name:40s} {hits:5d}  {hits / count:6.1%}")
print("\nlimit buckets:")
for name in ("1..20", "21..1000", "1001..16374", "16375..16384"):
    print(f"  {name:40s} {limits[name]:5d}  {limits[name] / count:6.1%}")
