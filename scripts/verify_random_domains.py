"""Offline check of the ``random`` phase's value domains.

Runs no requests: it regenerates the phase's queries and asserts the properties the phase is
now supposed to hold -- an accepted top-k, and a ``range_filter``/``radius`` pair in the order
the configured metric requires -- then prints the distribution so a change in the mix is
visible in review. Run it after touching :mod:`vdbsmith.randomgen`:

    python scripts/verify_random_domains.py [count] [seed] [metric]
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vdbsmith.models import Phase, QueryKind  # noqa: E402
from vdbsmith.adapters.milvus import MILVUS_VOCABULARY  # noqa: E402
from vdbsmith.generator import QueryGenerator  # noqa: E402
from vdbsmith.negatives import NEGATIVE_CASES  # noqa: E402
from vdbsmith.transforms import parse_aggregation  # noqa: E402
from vdbsmith.selectivity import SELECTIVITY_BANDS  # noqa: E402
from vdbsmith.state import ColumnProfile, StateProfile  # noqa: E402


def build_state(metric: str) -> StateProfile:
    """The schema ``milvus_config.json`` prepares, so the check matches a real run."""
    return StateProfile(
        collection="vdbfuzz_demo",
        vector_fields={"embedding": 128},
        metric=metric,
        scalar_fields={"year": "int", "category": "string", "active": "bool"},
        output_fields=("year", "category", "active"),
    )


def build_m1_state() -> StateProfile:
    """The schema ``milvus_config_m1.example.json`` prepares: grouping and hybrid families."""
    return StateProfile(
        collection="vdbfuzz_m1",
        vector_fields={"embedding": 128, "image_dense": 32},
        metric="COSINE",
        vector_metrics={"embedding": "COSINE", "image_dense": "IP"},
        text_vector_fields=frozenset({"text_sparse", "text_en_sparse"}),
        text_fields=("text", "text_en"),
        text_sources={"text": "text_sparse", "text_en": "text_en_sparse"},
        scalar_fields={"doc_id": "int", "price": "int", "category": "string"},
        output_fields=("doc_id", "price", "category"),
        row_count=1200,
    )


def check_family_domains(count: int, seed: int, problems: list[str]) -> tuple[int, int, int]:
    """Grouped/hybrid queries drawn for the M1 schema must stay inside the measured domains."""
    generator = QueryGenerator(
        build_m1_state(), seed, vocabulary=MILVUS_VOCABULARY, group_rate=0.15, hybrid_rate=0.10
    )
    generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
    queries = list(generator.generate(count, Phase.RANDOM))
    group_by_spec = MILVUS_VOCABULARY.group_by
    hybrid_spec = MILVUS_VOCABULARY.hybrid_search
    range_spec = MILVUS_VOCABULARY.range_search
    grouped = hybrid = 0
    sources = set(build_m1_state().vector_fields) | set(build_m1_state().text_vector_fields)
    for query in queries:
        if query.group_by is not None:
            grouped += 1
            if query.kind is QueryKind.QUERY:
                problems.append(f"{query.query_id}: a scalar query was converted to grouped")
            if query.group_by not in build_m1_state().scalar_fields:
                problems.append(f"{query.query_id}: group field {query.group_by!r} not in schema")
            if group_by_spec is not None and not 1 <= query.group_size <= group_by_spec.group_size_max:
                problems.append(f"{query.query_id}: group_size {query.group_size} outside the measured bound")
            if not 1 <= query.limit <= 16384:
                problems.append(f"{query.query_id}: grouped limit {query.limit} outside [1, 16384]")
            if query.offset is not None and query.offset + query.limit > 16384:
                problems.append(f"{query.query_id}: grouped offset+limit {query.offset + query.limit} over the window")
            if range_spec is not None and (
                range_spec.lower in query.search_params or range_spec.upper in query.search_params
            ):
                problems.append(f"{query.query_id}: a grouped query still carries a range pair")
            for item in query.order_by:
                if item.direction not in ("asc", "desc"):
                    problems.append(f"{query.query_id}: bogus order direction {item.direction}")
        if query.kind is QueryKind.HYBRID:
            hybrid += 1
            if not query.sub_requests:
                problems.append(f"{query.query_id}: hybrid without sub-requests")
            if query.rerank is None or query.rerank.strategy not in (hybrid_spec.rerankers if hybrid_spec else {}):
                problems.append(f"{query.query_id}: unknown reranker {query.rerank.strategy if query.rerank else None}")
            for sub_request in query.sub_requests:
                if sub_request.anns_field not in sources:
                    problems.append(f"{query.query_id}: sub field {sub_request.anns_field!r} not a source")
                if not 1 <= sub_request.limit <= 16384:
                    problems.append(f"{query.query_id}: sub limit {sub_request.limit} outside [1, 16384]")
            if query.rerank is not None:
                if query.rerank.strategy == "rrf" and not 1 <= query.rerank.params.get("k", 0) <= 16383:
                    problems.append(f"{query.query_id}: rrf k {query.rerank.params.get('k')} outside [1, 16383]")
                if query.rerank.strategy == "weighted":
                    weights = query.rerank.params.get("weights", [])
                    if len(weights) != len(query.sub_requests) or not all(0 <= w <= 1 for w in weights):
                        problems.append(f"{query.query_id}: bad weights {weights}")
            union = sum(sub.limit for sub in query.sub_requests)
            if query.limit != 0 and not 1 <= query.limit <= union:
                problems.append(f"{query.query_id}: top limit {query.limit} outside [1, union {union}]")
    return grouped, hybrid, len(queries)


def check_query_aggregation_domains(count: int, seed: int, problems: list[str]) -> tuple[int, int]:
    """Query-side aggregation draws must obey the rules measured on Milvus 3.0.3.

    The rules are the ones the adapter also refuses to break: an aggregation function the backend
    accepts, grouping keys that exist in the schema, an explicit positive limit whenever
    ``orderByFields`` is present, and ``limit = 0`` for a ``count(*)`` combined with another
    aggregate (that shape cannot be paginated).
    """
    state = build_m1_state()
    spec = MILVUS_VOCABULARY.query_aggregation
    generator = QueryGenerator(
        state,
        seed,
        vocabulary=MILVUS_VOCABULARY,
        scalar_query_rate=1.0,
        query_agg_rate=1.0,
    )
    generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
    queries = list(generator.generate(count, Phase.RANDOM))
    shapes = 0
    allowed = {spec.count_function, *spec.numeric_functions}
    for query in queries:
        if not (query.aggregations or query.group_by_fields or query.order_by):
            continue
        shapes += 1
        for expression in query.aggregations:
            parsed = parse_aggregation(expression)
            if parsed is None:
                problems.append(f"{query.query_id}: {expression!r} is not an aggregation expression")
                continue
            function, argument = parsed
            if function not in allowed:
                problems.append(f"{query.query_id}: {function} is not an accepted aggregation")
            if function != spec.count_function and argument not in state.scalar_fields:
                problems.append(f"{query.query_id}: aggregate over undeclared field {argument!r}")
        for field in query.group_by_fields:
            if field not in state.scalar_fields:
                problems.append(f"{query.query_id}: group key {field!r} is not a declared scalar field")
        if query.order_by and query.limit <= 0:
            problems.append(f"{query.query_id}: orderByFields with limit {query.limit}")
        if (
            spec.count_with_others_requires_unbounded_limit
            and not query.group_by_fields
            and len(query.aggregations) > 1
            and f"{spec.count_function}(*)" in query.aggregations
            and query.limit != 0
        ):
            problems.append(f"{query.query_id}: paginated count(*)+aggregate (limit={query.limit})")
    return shapes, len(queries)


def check_search_aggregation_domains(count: int, seed: int, problems: list[str]) -> tuple[int, int]:
    """Faceted-search draws must obey the bounds measured on Milvus 3.0.3.

    Every rule here is one the adapter also refuses to break: declared bucket fields, a positive
    size, ``size * topHits.size`` inside the entry budget, an operator the backend accepts for the
    field's type, an order key that is the reserved alias or one of the level's own metric aliases,
    declared sort fields, no ``offset`` and no grouping axes (both refused next to an aggregation),
    and a nested level that buckets by a field its parent does not.
    """
    spec = MILVUS_VOCABULARY.search_aggregation
    state = build_m1_state()
    generator = QueryGenerator(
        state, seed, vocabulary=MILVUS_VOCABULARY, search_agg_rate=1.0
    )
    generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
    queries = list(generator.generate(count, Phase.RANDOM))
    plans = 0
    for query in queries:
        plan = query.search_aggregation
        if plan is None:
            continue
        plans += 1
        if query.kind is not QueryKind.SEARCH_AGG:
            problems.append(f"{query.query_id}: a plan outside the SEARCH_AGG kind ({query.kind.value})")
        if query.offset is not None:
            problems.append(f"{query.query_id}: a faceted search carries offset {query.offset}")
        if query.group_by is not None or query.order_by:
            problems.append(f"{query.query_id}: a faceted search carries grouping axes")
        level = plan
        if plan.entries(query.nq()) > spec.entry_budget:
            problems.append(
                f"{query.query_id}: {plan.entries(query.nq())} entries over budget {spec.entry_budget}"
            )
        while level is not None:
            if not level.fields:
                problems.append(f"{query.query_id}: a bucket level has no field")
            for field in level.fields:
                if field not in state.scalar_fields:
                    problems.append(f"{query.query_id}: bucket field {field!r} is not declared")
            if level.size < 1:
                problems.append(f"{query.query_id}: bucket size {level.size}")
            if level.search_size and not level.size <= level.search_size <= spec.entry_budget:
                problems.append(f"{query.query_id}: searchSize {level.search_size}")
            aliases = set(level.aliases())
            if len(aliases) != len(level.metrics):
                problems.append(f"{query.query_id}: duplicate metric aliases")
            for metric in level.metrics:
                if metric.op not in spec.operators:
                    problems.append(f"{query.query_id}: operator {metric.op!r} is not accepted")
                kind = state.scalar_fields.get(metric.field)
                if kind not in ("int", "float") and metric.op in spec.numeric_operators:
                    problems.append(
                        f"{query.query_id}: {metric.op} over the {kind} field {metric.field!r}"
                    )
            for item in level.order:
                if item.key != spec.key_alias and item.key not in aliases:
                    problems.append(f"{query.query_id}: order key {item.key!r} is neither _key nor an alias")
                if item.direction not in ("asc", "desc"):
                    problems.append(f"{query.query_id}: order direction {item.direction!r}")
            if level.top_hits is not None:
                if level.top_hits.size < 1:
                    problems.append(f"{query.query_id}: topHits.size {level.top_hits.size}")
                for sort in level.top_hits.sort:
                    if sort.field not in state.scalar_fields:
                        problems.append(f"{query.query_id}: sort field {sort.field!r} is not declared")
            sub = level.sub
            if sub is not None and not set(sub.fields).isdisjoint(level.fields):
                problems.append(f"{query.query_id}: a nested level repeats its parent's bucket field")
            level = sub
    return plans, len(queries)


def check_analyzer_domains(count: int, seed: int, problems: list[str]) -> int:
    """Analyzer requests must be text-bearing, single-selector, and inside the declared domain."""
    generator = QueryGenerator(
        build_m1_state(),
        seed,
        vocabulary=MILVUS_VOCABULARY,
        analyzer_rate=1.0,
        scalar_query_rate=0.0,
        group_rate=0.0,
        hybrid_rate=0.0,
        query_agg_rate=0.0,
        expr_param_rate=0.0,
        search_agg_rate=0.0,
    )
    generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
    queries = list(generator.generate(count, Phase.RANDOM))
    spec = MILVUS_VOCABULARY.analyzer
    for index, query in enumerate(queries):
        if query.kind is not QueryKind.ANALYZER:
            problems.append(f"analyzer[{index}]: kind is {query.kind.value}")
            continue
        if not query.analyzer_texts or any(not isinstance(text, str) for text in query.analyzer_texts):
            problems.append(f"analyzer[{index}]: bad texts {query.analyzer_texts!r}")
        if (query.analyzer_field is None) == (query.analyzer_params is None):
            problems.append(
                f"analyzer[{index}]: expected exactly one selector, got "
                f"field={query.analyzer_field!r} params={query.analyzer_params!r}"
            )
        if query.analyzer_field is not None and query.analyzer_field not in ("text", "text_en"):
            problems.append(f"analyzer[{index}]: undeclared field {query.analyzer_field!r}")
        if query.analyzer_params is not None and spec is not None and query.analyzer_params not in spec.analyzer_params:
            problems.append(f"analyzer[{index}]: undeclared params {query.analyzer_params!r}")
        if not isinstance(query.with_detail, bool) or not isinstance(query.with_hash, bool):
            problems.append(f"analyzer[{index}]: flags are not bool")
    return len(queries)


def check_fts_domains(count: int, seed: int, problems: list[str]) -> int:
    """BM25 queries must carry text, the function-output sparse field, and a valid top-k."""
    generator = QueryGenerator(
        build_m1_state(),
        seed,
        vocabulary=MILVUS_VOCABULARY,
        fts_rate=1.0,
        scalar_query_rate=0.0,
        group_rate=0.0,
        hybrid_rate=0.0,
        query_agg_rate=0.0,
        expr_param_rate=0.0,
        search_agg_rate=0.0,
        analyzer_rate=0.0,
    )
    generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
    queries = list(generator.generate(count, Phase.RANDOM))
    for index, query in enumerate(queries):
        if query.kind is not QueryKind.FTS:
            problems.append(f"fts[{index}]: kind is {query.kind.value}")
            continue
        if not isinstance(query.text, str) or not query.text:
            problems.append(f"fts[{index}]: empty text")
        if not query.text_field:
            problems.append(f"fts[{index}]: no source text field")
        expected_sparse = build_m1_state().text_sources.get(query.text_field or "")
        if query.vector_field != expected_sparse:
            problems.append(
                f"fts[{index}]: annsField {query.vector_field!r} does not match source "
                f"{query.text_field!r} -> {expected_sparse!r}"
            )
        if not 1 <= query.limit <= 16384:
            problems.append(f"fts[{index}]: limit {query.limit} outside [1, 16384]")
        if query.offset is not None and not 1 <= query.offset + query.limit <= 16384:
            problems.append(
                f"fts[{index}]: offset {query.offset} + limit {query.limit} outside the window"
            )
        if query.metric != "BM25":
            problems.append(f"fts[{index}]: metric is {query.metric!r}")
    return len(queries)


def check_selectivity_domains(count: int, seed: int, problems: list[str]) -> int:
    """Every eligible query must carry a known band and a filter, with no stale template."""
    state = build_m1_state()
    state.columns.update(
        {
            "doc_id": ColumnProfile(
                field="doc_id",
                values=tuple(range(200)),
                minimum=0,
                maximum=199,
                distinct=200,
                sampled=1200,
                counts={index: 1 for index in range(200)},
            ),
            "price": ColumnProfile(
                field="price",
                values=tuple(range(0, 2000, 10)),
                minimum=0,
                maximum=1990,
                distinct=200,
                sampled=1200,
                counts={value: 6 for value in range(0, 2000, 10)},
            ),
            "category": ColumnProfile(
                field="category",
                values=("a", "b", "c"),
                distinct=3,
                sampled=1200,
                counts={"a": 400, "b": 400, "c": 400},
            ),
        }
    )
    generator = QueryGenerator(
        state,
        seed,
        vocabulary=MILVUS_VOCABULARY,
        selectivity_rate=1.0,
        scalar_query_rate=0.2,
        group_rate=0.2,
        hybrid_rate=0.0,
        query_agg_rate=0.2,
        expr_param_rate=0.0,
        search_agg_rate=0.2,
        analyzer_rate=0.0,
        fts_rate=0.0,
    )
    generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
    queries = list(generator.generate(count, Phase.RANDOM))
    for index, query in enumerate(queries):
        if query.selectivity is None:
            problems.append(f"selectivity[{index}]: no band was applied")
            continue
        if query.selectivity not in SELECTIVITY_BANDS:
            problems.append(f"selectivity[{index}]: unknown band {query.selectivity!r}")
        if query.filter is None:
            problems.append(f"selectivity[{index}]: band without a filter")
        if query.filter_template is not None:
            problems.append(f"selectivity[{index}]: stale filter template survived")
    return len(queries)


def check_negative_domains(count: int, seed: int, problems: list[str]) -> int:
    """Every negative probe must carry a known case and its measured expected-code set."""
    generator = QueryGenerator(
        build_m1_state(),
        seed,
        vocabulary=MILVUS_VOCABULARY,
        negative_rate=1.0,
        scalar_query_rate=0.2,
        group_rate=0.2,
        hybrid_rate=0.0,
        query_agg_rate=0.2,
        expr_param_rate=0.0,
        search_agg_rate=0.2,
        analyzer_rate=0.0,
        fts_rate=0.0,
    )
    generator.supported_kinds = MILVUS_VOCABULARY.supported_kinds
    cases = {case.name: case.expected_codes for case in NEGATIVE_CASES}
    queries = list(generator.generate(count, Phase.RANDOM))
    for index, query in enumerate(queries):
        if query.negative is None:
            problems.append(f"negative[{index}]: no negative case was applied")
            continue
        if query.negative not in cases:
            problems.append(f"negative[{index}]: unknown case {query.negative!r}")
        elif tuple(query.expected_codes) != cases[query.negative]:
            problems.append(
                f"negative[{index}]: expected codes {query.expected_codes} do not match the case"
            )
        if not query.expected_codes:
            problems.append(f"negative[{index}]: missing expected codes")
    return len(queries)


def main() -> int:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    metric = sys.argv[3] if len(sys.argv) > 3 else "COSINE"

    vocabulary = MILVUS_VOCABULARY
    ceiling = vocabulary.topk_max
    range_spec = vocabulary.range_search
    scalar_spec = vocabulary.scalar_query
    generator = QueryGenerator(build_state(metric), seed, vocabulary=vocabulary)
    generator.supported_kinds = vocabulary.supported_kinds
    queries = list(generator.generate(count, Phase.RANDOM))

    limits = [query.limit for query in queries]
    pairs = [query.search_params for query in queries if range_spec.upper in query.search_params]

    problems: list[str] = []
    for query in queries:
        scalar = query.kind is QueryKind.QUERY
        if scalar:
            # A scalar query is nothing but its predicate, carries no index parameters, and has its
            # own limit conventions: `limit = 0` means every row instead of being invalid.
            if query.filter is None:
                problems.append(f"{query.query_id}: scalar query without a predicate")
            if query.search_params:
                problems.append(f"{query.query_id}: scalar query carries search parameters {query.search_params}")
            if query.extra_vectors:
                problems.append(f"{query.query_id}: scalar query carries extra vectors")
            if not scalar_spec.limit_zero_means_all and query.limit == 0:
                problems.append(f"{query.query_id}: limit 0 is not accepted by this backend")
            if not 0 <= query.limit <= scalar_spec.effective_limit_cap(ceiling):
                problems.append(f"{query.query_id}: scalar limit {query.limit} outside the family's bound")
            if query.offset is not None and scalar_spec.window_limit is not None:
                if query.offset + query.limit > scalar_spec.window_limit:
                    problems.append(
                        f"{query.query_id}: offset+limit {query.offset + query.limit} outside the query window"
                    )
            continue
        if not 1 <= query.limit <= ceiling:
            problems.append(f"{query.query_id}: limit {query.limit} outside [1, {ceiling}]")
        params = query.search_params
        if range_spec.upper not in params:
            continue
        if range_spec.lower not in params:
            problems.append(f"{query.query_id}: {range_spec.upper} without {range_spec.lower}")
            continue
        # The backend's own rule decides which order is one it will search with.
        similarity = bool(vocabulary.similarity(metric))
        if not range_spec.accepts(params[range_spec.upper], params[range_spec.lower], similarity):
            problems.append(
                f"{query.query_id}: {metric} rejects {range_spec.upper}={params[range_spec.upper]} "
                f"{range_spec.lower}={params[range_spec.lower]}"
            )

    kinds = collections.Counter(query.kind.value for query in queries)
    buckets = collections.Counter()
    for limit in [query.limit for query in queries if query.kind is not QueryKind.QUERY]:
        if limit <= 20:
            buckets["1..20"] += 1
        elif limit <= 1000:
            buckets["21..1000"] += 1
        elif limit < ceiling - 9:
            buckets[f"1001..{ceiling - 10}"] += 1
        else:
            buckets[f"{ceiling - 9}..{ceiling} (ceiling)"] += 1

    print(f"{count} random queries, seed={seed}, metric={metric}")
    for name, hits in kinds.most_common():
        print(f"  kind {name:24s} {hits:5d}  {hits / count:6.1%}")
    print(f"  limit: min={min(limits)} max={max(limits)} distinct={len(set(limits))}")
    for name, hits in buckets.most_common():
        print(f"    {name:28s} {hits:5d}  {hits / count:6.1%}")
    print(f"  range pairs: {len(pairs)} of {count} queries ({len(pairs) / count:.1%})")

    if problems:
        print(f"\nFAIL: {len(problems)} invariant violation(s)")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1
    grouped, hybrid, total = check_family_domains(count, seed, problems)
    print(f"\nM1 family domains: {grouped} grouped and {hybrid} hybrid of {total} queries")
    aggregated, queried = check_query_aggregation_domains(count, seed, problems)
    print(f"M1 aggregation domains: {aggregated} aggregated/ordered of {queried} scalar queries")
    if problems:
        print(f"\nFAIL: {len(problems)} family invariant violation(s)")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1
    plans, searches = check_search_aggregation_domains(count, seed, problems)
    print(f"M1 faceted-search domains: {plans} bucketed of {searches} random queries")
    if problems:
        print(f"\nFAIL: {len(problems)} faceted-search invariant violation(s)")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1
    analyzers = check_analyzer_domains(count, seed, problems)
    print(f"analyzer domains: {analyzers} analyzer requests of {count} random queries")
    if problems:
        print(f"\nFAIL: {len(problems)} analyzer invariant violation(s)")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1
    fts = check_fts_domains(count, seed, problems)
    print(f"FTS domains: {fts} BM25 requests of {count} random queries")
    if problems:
        print(f"\nFAIL: {len(problems)} FTS invariant violation(s)")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1
    negatives = check_negative_domains(count, seed, problems)
    print(f"negative domains: {negatives} negative probes of {count} random queries")
    if problems:
        print(f"\nFAIL: {len(problems)} negative-probe invariant violation(s)")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1
    selectivities = check_selectivity_domains(count, seed, problems)
    print(f"selectivity domains: {selectivities} bounded filters of {count} random queries")
    if problems:
        print(f"\nFAIL: {len(problems)} selectivity invariant violation(s)")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1
    print("OK: every limit is inside the accepted range and every range pair is ordered for the metric")
    print("OK: every grouped/hybrid query stays inside its measured domains")
    print("OK: every aggregated query obeys the measured grouping/ordering/pagination rules")
    print("OK: every faceted search stays inside the measured bucket/entry/operator bounds")
    print("OK: every analyzer request carries texts and exactly one selector")
    print("OK: every BM25 query carries text, a sparse annsField and a valid limit")
    print("OK: every negative probe has a case and its measured expected-code set")
    print("OK: every selectivity probe has a known band, a filter and no stale template")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
