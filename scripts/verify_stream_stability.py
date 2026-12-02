"""Guard the generator's random stream against accidental drift.

The exact order in which the generator draws from its RNG is a compatibility contract:
``query_id`` values are derived from query content, so any change to the draw order
silently changes every id, which breaks coverage attribution, crash reproduction and
cross-run comparison. The draw order is also *not* visible in any output, so nothing else
in the test suite can catch a drift.

This script reimplements the pre-refactor generator and verifies that the current
implementation reproduces it exactly across a grid of states, seeds and phases, for both
generation and mutation.

Usage:
    python scripts/verify_stream_stability.py            # verify, exit 1 on drift
    python scripts/verify_stream_stability.py --verbose  # show the first divergence

Run this after any change to ``axes.py`` / ``generator.py`` that touches value domains.
When a drift is *intended* (for example a later step widening a limit domain), this
script is expected to fail: update the oracle in the same commit and say so explicitly.

Two intended drifts are already folded into the oracle below:

* **Invalid-phase limits were widened** from ``(0, -1)`` to ``(0, -1, 16385)``. The random
  phase stopped drawing limits a backend rejects, so the deterministic ``invalid`` phase is
  where the rejected top-k now lives. The number of RNG draws is unchanged; only the drawn
  value domain moved.
* **The query id payload** no longer includes optional request axes that were never set
  (``offset``, ``extra_vectors``, and later ``group_by``/``group_size``/``strict_group_size``/
  ``order_by``/``group_by_fields``/``aggregations``/``filter_template``/``sub_requests``/
  ``rerank``). Ids stay stable across that model growth, so the oracle computes ids the same way;
  the id rule itself is pinned by ``tests/test_models.py``.
* **The kind pool comes from the backend vocabulary** instead of being ``tuple(QueryKind)``. The
  old default offered the unimplemented ``hybrid`` kind to every backend and relied on the engine
  to narrow it afterwards; now the vocabulary declares it, and the shipped backend declares two
  kinds. The number of RNG draws is unchanged -- only which value a draw lands on.
* **Dependent search parameters are raised after the draw.** Milvus rejects ``ef < limit + offset``
  and ``refine_k < 1``, so ``bound_search_params`` raises them before the id is hashed. It consumes
  no RNG values, so the draw order below is unaffected; the oracle applies the same step.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.generator import QueryGenerator  # noqa: E402
from vdbsmith.models import Filter, Phase, QueryKind, QuerySpec  # noqa: E402
from vdbsmith.adapters.base import bound_search_params  # noqa: E402
from vdbsmith.adapters.milvus import MILVUS_TOPK_MAX, MILVUS_VOCABULARY  # noqa: E402
from vdbsmith.state import StateProfile  # noqa: E402

STATES: dict[str, StateProfile] = {
    "full": StateProfile(
        collection="demo",
        vector_fields={"embedding": 8},
        metric="COSINE",
        scalar_fields={"year": "int", "category": "string", "active": "bool"},
        row_count=50,
        output_fields=("category",),
        search_params={"ef": 64},
    ),
    "no_scalars": StateProfile(collection="demo", vector_fields={"embedding": 4}, metric="L2", row_count=0),
    "strings_only": StateProfile(collection="demo", vector_fields={"embedding": 3}, scalar_fields={"label": "string"}),
    "bools_only": StateProfile(collection="demo", vector_fields={"embedding": 2}, scalar_fields={"flag": "bool"}),
    "ints_only": StateProfile(collection="demo", vector_fields={"embedding": 5}, scalar_fields={"n": "int"}, row_count=1000),
}
PHASES = (Phase.VALID, Phase.BOUNDARY, Phase.INVALID)
SEEDS = range(6)


class OriginalGenerator:
    """The pre-refactor implementation, kept here as the stream oracle.

    This is intentionally a copy rather than an import: the point is to freeze the old
    behaviour so a change to the live implementation shows up as a difference.
    """

    def __init__(self, state: StateProfile, seed: int = 0):
        state.validate()
        self.state = state
        self.random = random.Random(seed)
        # Narrowed on purpose: the current generator takes this pool from the backend vocabulary,
        # which does not offer a kind no shipped backend can serialize.
        self.supported_kinds = (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR)
        self.supports_filter = True

    def generate(self, count: int, phase: Phase = Phase.VALID):
        phase = Phase(phase)
        if count < 0:
            raise ValueError("count must be non-negative")
        for _ in range(count):
            yield self._one(phase)

    def _one(self, phase: Phase) -> QuerySpec:
        kind = self.random.choice(self.supported_kinds)
        vector_field, dimension = self.random.choice(list(self.state.vector_fields.items()))
        vector = [self.random.uniform(-1.0, 1.0) for _ in range(dimension)]
        limit = self.random.choice([1, 5, 10, 20])
        metric = self.state.metric
        filter_spec = (
            self._filter()
            if self.supports_filter and (kind == QueryKind.FILTERED_VECTOR or phase != Phase.VALID)
            else None
        )
        text = self.random.choice(["vector database", "search", "coverage"])

        if phase == Phase.BOUNDARY:
            limit = self.random.choice([1, max(1, self.state.row_count), 10000])
            if self.supports_filter and filter_spec is None and self.state.scalar_fields:
                filter_spec = self._filter()
        elif phase == Phase.INVALID:
            # Widened on purpose: the rejected top-k bound moved here when the random phase
            # stopped drawing values a backend turns down before searching.
            limit = self.random.choice([0, -1, MILVUS_TOPK_MAX + 1])

        query = QuerySpec(
            query_id="",
            kind=kind,
            phase=phase,
            collection=self.state.collection,
            vector_field=vector_field,
            vector=vector,
            limit=limit,
            metric=metric,
            filter=filter_spec,
            text=text if kind == QueryKind.HYBRID else None,
            search_params=dict(self.state.search_params),
            output_fields=self.state.output_fields,
        )
        return self._with_id(query)

    def mutate(self, parent: QuerySpec, phase: Phase) -> QuerySpec:
        phase = Phase(phase)
        for _ in range(8):
            child = self._mutate_once(parent, phase)
            if self._content(child) != self._content(parent):
                return child
        return child

    def _mutate_once(self, parent: QuerySpec, phase: Phase) -> QuerySpec:
        choices = ["vector", "filter"] if self.supports_filter and self.state.scalar_fields else ["vector"]
        mutation = self.random.choice([*choices, "limit"])
        changes: dict = {"query_id": "", "parent_id": parent.query_id, "phase": parent.phase}
        if mutation == "vector":
            vector = list(parent.vector)
            index = self.random.randrange(len(vector))
            replacement = self.random.uniform(-1.0, 1.0)
            while replacement == vector[index]:
                replacement = self.random.uniform(-1.0, 1.0)
            vector[index] = replacement
            changes["vector"] = vector
        elif mutation == "limit":
            candidates = [1, 5, 10, 20] if phase == Phase.VALID else [0, 1, 10000, -1]
            remaining = [value for value in candidates if value != parent.limit]
            changes["limit"] = self.random.choice(remaining or candidates)
        else:
            changed = self._filter()
            while changed == parent.filter:
                changed = self._filter()
            changes["filter"] = changed
            changes["kind"] = QueryKind.FILTERED_VECTOR
        return self._with_id(replace(parent, **changes))

    @staticmethod
    def _content(query: QuerySpec) -> dict:
        payload = query.to_dict()
        for key in ("query_id", "parent_id", "phase"):
            payload.pop(key, None)
        return payload

    def _filter(self) -> Filter | None:
        if not self.state.scalar_fields:
            return None
        name, field_type = self.random.choice(list(self.state.scalar_fields.items()))
        if field_type == "int":
            value = self.random.choice([0, 1, 10, 100])
            operator = self.random.choice(["eq", "gt", "lt"])
        elif field_type == "bool":
            value, operator = self.random.choice([True, False]), "eq"
        else:
            value, operator = self.random.choice(["a", "book", ""]), "eq"
        return Filter(name, operator, value)

    @staticmethod
    def _with_id(query: QuerySpec) -> QuerySpec:
        # Mirrors the current generator's post-draw step: dependent search parameters are raised
        # to the values Milvus accepts for the page. It consumes no RNG values, so the draw order
        # this script guards stays comparable.
        if query.search_params:
            query = replace(
                query,
                search_params=bound_search_params(
                    MILVUS_VOCABULARY,
                    query.search_params,
                    query.limit + (query.offset or 0),
                ),
            )
        identity = query.to_dict()
        identity.pop("query_id", None)
        identity.pop("parent_id", None)
        # Optional request axes are left out while unset, mirroring the current identity rule: the
        # model grew, the ids of the shapes that already existed did not have to move.
        for key, default in (
            ("offset", None),
            ("extra_vectors", ()),
            ("group_by", None),
            ("group_size", None),
            ("strict_group_size", None),
            ("order_by", ()),
            ("group_by_fields", ()),
            ("aggregations", ()),
            ("filter_template", None),
            ("equivalent_filter", None),
            ("literal_chaos", False),
            ("search_chaos", False),
            ("json_array_filter", False),
            ("sub_requests", ()),
            ("rerank", None),
            ("search_aggregation", None),
            ("facet", None),
            ("analyzer_texts", ()),
            ("analyzer_field", None),
            ("analyzer_params", None),
            ("with_detail", False),
            ("partition_names", ()),
            ("with_hash", False),
            ("text_field", None),
            ("text_predicate", None),
            ("negative", None),
            ("expected_codes", ()),
            ("expected_status", ()),
            ("expected_message", None),
            ("selectivity", None),
            ("op", None),
            ("op_args", ()),
        ):
            if identity.get(key) == default:
                identity.pop(key, None)
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return replace(query, query_id=f"q-{digest}")


def spec_from_dict(payload: dict) -> QuerySpec:
    data = dict(payload)
    data["kind"] = QueryKind(data["kind"])
    data["phase"] = Phase(data["phase"])
    if data["filter"] is not None:
        data["filter"] = Filter(**data["filter"])
    data["output_fields"] = tuple(data["output_fields"])
    return QuerySpec(**data)


def digest(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def compare_case(state_name: str, state: StateProfile, seed: int, phase: Phase) -> tuple[bool, bool]:
    """Return (generation matches, mutation matches) for one grid cell."""
    # The current generator takes its value domains from the backend vocabulary -- the invalid
    # phase's rejected limits are a backend declaration now -- so the guard runs the shipped
    # backend's vocabulary on both sides. The frozen oracle hard-codes the same values.
    original = OriginalGenerator(state, seed)
    current = QueryGenerator(state, seed, vocabulary=MILVUS_VOCABULARY)

    original_queries = list(original.generate(25, phase))
    current_queries = list(current.generate(25, phase))
    generation_ok = [q.to_dict() for q in original_queries] == [q.to_dict() for q in current_queries]

    original = OriginalGenerator(state, seed)
    current = QueryGenerator(state, seed, vocabulary=MILVUS_VOCABULARY)
    for _ in original.generate(25, phase):
        pass
    for _ in current.generate(25, phase):
        pass
    parents = [spec_from_dict(q.to_dict()) for q in current_queries[:10]]
    original_mutations = [original.mutate(parent, phase).to_dict() for parent in parents]
    current_mutations = [current.mutate(parent, phase).to_dict() for parent in parents]
    return generation_ok, digest(original_mutations) == digest(current_mutations)


def main() -> int:
    verbose = "--verbose" in sys.argv
    generation_total = generation_ok = mutation_total = mutation_ok = 0
    for state_name, state in sorted(STATES.items()):
        for seed in SEEDS:
            for phase in PHASES:
                gen_ok, mut_ok = compare_case(state_name, state, seed, phase)
                generation_total += 1
                mutation_total += 1
                generation_ok += gen_ok
                mutation_ok += mut_ok
                if verbose and not (gen_ok and mut_ok):
                    print(f"  DRIFT {state_name} seed={seed} phase={phase.value} gen={gen_ok} mut={mut_ok}")
    print(f"generation: {generation_ok}/{generation_total} identical")
    print(f"mutation  : {mutation_ok}/{mutation_total} identical")
    stable = generation_ok == generation_total and mutation_ok == mutation_total
    print("RESULT:", "stream unchanged" if stable else "STREAM DRIFTED")
    return 0 if stable else 1


if __name__ == "__main__":
    raise SystemExit(main())
