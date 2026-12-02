"""Command-line entry point."""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from .adapters import AdapterError, available_adapters, resolve_adapter
from .backends import available_backends, resolve_backend
from .engine import FuzzEngine
from .executor import HttpExecutor
from .feedback import JsonlCoverageCollector
from .generator import QueryGenerator
from .models import Phase
from .randomgen import DEFAULT_SCALAR_QUERY_RATE
from .runconfig import RunConfig
from .runlog import FAILURES_FILE, persist_run
from .state import StateProfile

#: Built-in default for every setting a run config may carry. A run config value sits between an
#: explicit command-line flag and this table; ``count`` and ``row_count`` stay ``None`` when unset
#: because their default depends on the phase and the target.
RUN_DEFAULTS: dict[str, Any] = {
    "vdb": "milvus",
    "config": "",
    "collection": "demo",
    "vector_field": "embedding",
    "dimension": 8,
    "metric": "COSINE",
    "scalar_fields": "{}",
    "output_fields": "[]",
    "search_params": "{}",
    "seed": 0,
    "phase": Phase.VALID.value,
    "target": "",
    "send": False,
    "profile": False,
    "coverage_file": "",
    "output_dir": "",
    "errors_only": True,
    "quiet": False,
    "scheduling": True,
    "feature_probes": False,
    "stateful_ops": 0,
    "stateful_queries": 0,
    "stateful_workers": 1,
    "stateful_conflict_every": 5,
    "state_config": "",
    "oracle_rate": 0.1,
    "scalar_query_rate": DEFAULT_SCALAR_QUERY_RATE,
    "reversed_range_rate": 0.0,
    "group_rate": 0.0,
    "hybrid_rate": 0.0,
    "query_agg_rate": 0.0,
    "expr_param_rate": 0.0,
    "search_agg_rate": 0.0,
    "analyzer_rate": 0.0,
    "fts_rate": 0.0,
    "facet_rate": 0.0,
    "facet_filter_rate": 0.5,
    "facet_exact_rate": 1.0,
    "negative_rate": 0.0,
    "selectivity_rate": 0.0,
    "text_match_rate": 0.0,
    "expr_equiv_rate": 0.0,
    "literal_chaos_rate": 0.0,
    "search_chaos_rate": 0.0,
    "json_array_rate": 0.0,
    "lifecycle_rate": 0.0,
    "lifecycle_gc_wait": 0.0,
    "lifecycle_settle": 0.0,
}


def _read_config_text(path: str | Path) -> str:
    """Read a JSON config, tolerating the UTF-8 BOM Windows editors and PowerShell emit."""
    return Path(path).read_text(encoding="utf-8-sig")


def _scene_variants() -> tuple[str, ...]:
    """Every schema variant any registered backend's scene can draw, sorted and de-duplicated."""
    names = {
        variant
        for runtime in available_backends().values()
        for variant in runtime.schema_variants
    }
    return tuple(sorted(names))


def _json_argument(parser: argparse.ArgumentParser, flag: str, raw: str) -> Any:
    """Parse a JSON-valued flag, reporting a usage error instead of raising a traceback.

    Quoting a JSON object on the Windows command line is easy to get wrong -- PowerShell
    strips the inner double quotes of ``'{"year":"int"}'`` -- and a traceback tells the user
    nothing about how to fix it.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        parser.error(f"{flag} must be valid JSON ({error}); on Windows prefer a --config file")


def fallback_count(phase: Phase, seed: int) -> int:
    """The query count used when ``--count`` is omitted.

    The random phase also randomises how many queries a run issues. The draw comes from a
    dedicated RNG so it never shifts the generator's own stream, and it stays reproducible
    from ``--seed``.
    """
    if phase is not Phase.RANDOM:
        return 10
    return random.Random(f"count:{seed}").randint(1, 50)


def apply_run_config(parser: argparse.ArgumentParser, args: argparse.Namespace) -> RunConfig | None:
    """Merge a ``--run-config`` file into the parsed arguments, then fill the built-in defaults.

    Precedence: an explicit flag, then the file, then the built-in default. Every overridable flag
    defaults to ``None`` so "unset" is distinguishable from "set to the default value". JSON-valued
    settings are turned back into the strings the rest of the CLI already parses, which keeps one
    code path for both sources.
    """
    run_config: RunConfig | None = None
    if args.run_config:
        try:
            run_config = RunConfig.from_file(args.run_config)
        except ValueError as error:
            parser.error(f"--run-config: {error}")
    for name, default in RUN_DEFAULTS.items():
        if getattr(args, name) is not None:
            continue
        configured = getattr(run_config, name) if run_config is not None else None
        setattr(args, name, configured if configured is not None else default)
    if args.count is None and run_config is not None:
        args.count = run_config.count
    if args.row_count is None and run_config is not None:
        args.row_count = run_config.row_count
    for name in ("scalar_fields", "output_fields", "search_params"):
        value = getattr(args, name)
        if not isinstance(value, str):
            setattr(args, name, json.dumps(value))
    return run_config


#: What a scene runs when no ``--run-config`` is given. The CLI defaults describe the
#: deterministic phases (valid/boundary/invalid), which only ever draw vector searches; a scene is
#: meant to exercise the whole surface, so it starts from the full-mode profile instead. A value
#: the caller set explicitly is left alone -- only settings still at their built-in default are
#: replaced, and the change is printed.
SCENE_PROFILE: dict[str, Any] = {
    "phase": Phase.RANDOM.value,
    "oracle_rate": 1.0,
    "scheduling": False,
    "scalar_query_rate": 0.15,
    "query_agg_rate": 0.3,
    "expr_param_rate": 0.2,
    "group_rate": 0.2,
    "hybrid_rate": 0.25,
    "search_agg_rate": 0.25,
    "analyzer_rate": 0.1,
    "fts_rate": 0.2,
    "facet_rate": 0.2,
    "facet_filter_rate": 0.5,
    "facet_exact_rate": 1.0,
    "negative_rate": 0.1,
    "selectivity_rate": 0.2,
    "text_match_rate": 0.3,
    "expr_equiv_rate": 0.2,
    "literal_chaos_rate": 0.3,
    "search_chaos_rate": 0.5,
    "lifecycle_rate": 0.05,
}


def apply_scene_config(args: argparse.Namespace, run_config: RunConfig | None) -> dict[str, Any]:
    """Fill the scene's own settings from the run config, leaving explicit flags intact.

    A scene used to need a second handful of flags on top of the workload ones. They are declared
    next to the workload now, so a scene run is one file: the collection shape, the seeding shape
    and the fuzzing shape in one place.
    """
    if run_config is None or not run_config.scene:
        return {}
    mapping = {
        "schema_variant": "schema_variant",
        "rows": "scene_rows",
        "batch": "scene_batch",
        "prefix": "scene_prefix",
        "keep": "scene_keep",
        "sweep": "scene_sweep",
        "flush_batches": "scene_flush_batches",
    }
    # The built-in defaults, not `None`: a scene flag with a non-empty default cannot otherwise
    # be told apart from one the caller set to that same value.
    defaults = {
        "schema_variant": "dense_text",
        "scene_rows": None,
        "scene_batch": None,
        "scene_prefix": "vdbsmith_s_",
        "scene_keep": False,
        "scene_sweep": False,
        "scene_flush_batches": False,
    }
    changed: dict[str, Any] = {}
    for key, attribute in mapping.items():
        if key not in run_config.scene:
            continue
        if getattr(args, attribute) != defaults[attribute]:
            continue
        value = run_config.scene[key]
        setattr(args, attribute, value)
        changed[attribute] = value
    return changed


def apply_scene_profile(args: argparse.Namespace) -> dict[str, Any]:
    """Fill the full-mode workload settings a scene needs, leaving explicit choices intact."""
    changed: dict[str, Any] = {}
    for name, value in SCENE_PROFILE.items():
        if getattr(args, name) == RUN_DEFAULTS[name]:
            setattr(args, name, value)
            changed[name] = value
    return changed


def _assemble_engine(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    state: StateProfile,
    setup_config: Any | None,
) -> tuple[FuzzEngine, str]:
    """Build the adapter, the executor and the engine for one state profile.

    Split out of ``main`` because a scene run builds its state after creating the collection, and
    both paths must wire the rates identically -- a second copy of this block is how the two modes
    drift apart.
    """
    try:
        adapter = resolve_adapter(args.vdb)()
    except (AdapterError, TypeError) as error:
        parser.error(str(error))
    if setup_config is not None:
        adapter.configure(setup_config)
    runtime = resolve_backend(args.vdb)
    target = args.target or (runtime.target(setup_config) if runtime and setup_config else "")
    default_headers = runtime.headers(setup_config) if runtime and setup_config else {}
    timeout = runtime.timeout(setup_config) if runtime and setup_config else 10.0
    executor = (
        HttpExecutor(target, timeout=timeout, default_headers=default_headers)
        if args.send
        else None
    )
    if args.send and not target:
        parser.error("--target is required when --send is set unless --config is provided")
    engine = FuzzEngine(
        QueryGenerator(
            state,
            args.seed,
            reversed_range_rate=args.reversed_range_rate,
            scalar_query_rate=args.scalar_query_rate,
            group_rate=args.group_rate,
            hybrid_rate=args.hybrid_rate,
            query_agg_rate=args.query_agg_rate,
            expr_param_rate=args.expr_param_rate,
            search_agg_rate=args.search_agg_rate,
            analyzer_rate=args.analyzer_rate,
            fts_rate=args.fts_rate,
            facet_rate=args.facet_rate,
            facet_filter_rate=args.facet_filter_rate,
            facet_exact_rate=args.facet_exact_rate,
            negative_rate=args.negative_rate,
            selectivity_rate=args.selectivity_rate,
            text_match_rate=args.text_match_rate,
            expr_equiv_rate=args.expr_equiv_rate,
            literal_chaos_rate=args.literal_chaos_rate,
            search_chaos_rate=args.search_chaos_rate,
            json_array_rate=args.json_array_rate,
            lifecycle_rate=args.lifecycle_rate,
        ),
        adapter,
        executor,
        oracle_rate=args.oracle_rate,
        lifecycle_settle=args.lifecycle_settle,
        scheduling_seed=args.seed,
        scheduling_enabled=args.scheduling,
        report_known_issues=args.report_known_issues,
    )
    return engine, target


def _force_utf8_streams() -> None:
    """Make the outcome JSON printable on a console whose encoding cannot represent it.

    A literal-chaos filter can carry an emoji, and Windows redirects stdout through the ANSI code
    page (GBK here), where printing it raises UnicodeEncodeError *after* a full run has already
    been executed. The archive is already on disk by then, but the command still fails, so the
    streams are switched to UTF-8 with replacement instead.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def main() -> None:
    _force_utf8_streams()
    parser = argparse.ArgumentParser(description="Generate structured vector database query workloads")
    parser.add_argument(
        "--vdb",
        default=None,
        help=(
            "backend to generate for: a registered name ("
            + ", ".join(sorted(available_adapters()))
            + ") or an import path such as my_package.backend:MyAdapter"
        ),
    )
    parser.add_argument("--collection", default=None)
    parser.add_argument("--vector-field", default=None)
    parser.add_argument("--dimension", type=int, default=None)
    parser.add_argument("--metric", default=None, help="metric configured for the target collection/index")
    parser.add_argument("--scalar-fields", default=None, help='JSON schema, for example \'{"year":"int","category":"string"}\'')
    parser.add_argument("--output-fields", default=None, help='JSON array of return fields, for example \'["category","year"]\'')
    parser.add_argument("--search-params", default=None, help="backend-specific search parameters as JSON")
    parser.add_argument("--count", type=int, default=None, help="number of queries; random under --phase random when omitted")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--phase", choices=[phase.value for phase in Phase], default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument(
        "--send",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="send generated requests to the target (--no-send overrides a run config that enables it)",
    )
    parser.add_argument("--coverage-file", default=None, help="JSONL coverage records from an external collector")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory to archive this run in; a new timestamped subdirectory is created per run",
    )
    parser.add_argument(
        "--errors-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="archive only failed queries (default); --no-errors-only archives every outcome",
    )
    parser.add_argument(
        "--quiet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="do not print the full outcome JSON to stdout; the archive and summary remain",
    )
    parser.add_argument(
        "--row-count",
        type=int,
        default=None,
        help="rows in the target collection; drives the top-k boundaries the random phase probes",
    )
    parser.add_argument(
        "--profile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="read the row count and scalar value samples from the target (needs --config), so filter literals come from the data",
    )
    parser.add_argument(
        "--oracle-rate",
        type=float,
        default=None,
        help="share of queries that also get a companion request for the cross-response oracle checks (0 disables)",
    )
    parser.add_argument(
        "--scalar-query-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase queries that are scalar-only queries instead of vector searches "
            f"(default {DEFAULT_SCALAR_QUERY_RATE}); needs a backend with a scalar query endpoint"
        ),
    )
    parser.add_argument(
        "--reversed-range-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase queries that carry a range_filter/radius pair in the order "
            "their metric rejects (default 0: such a query executes no search at all)"
        ),
    )
    parser.add_argument(
        "--group-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase search queries that carry grouping axes (groupingField/"
            "groupSize/strictGroupSize/orderByFields); needs a backend with a grouping spec "
            "(default 0)"
        ),
    )
    parser.add_argument(
        "--hybrid-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase search queries that are hybrid requests (N sub-searches plus "
            "a reranker); needs a backend with a hybrid spec and at least two vector sources "
            "(default 0)"
        ),
    )
    parser.add_argument(
        "--query-agg-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase scalar queries that carry query-side grouping/aggregation "
            "(groupByFields, count(*)/sum/avg/min/max, orderByFields); needs a backend with a "
            "query-aggregation spec (default 0)"
        ),
    )
    parser.add_argument(
        "--expr-param-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase filtered queries that send 1-2 filter leaves as typed "
            "exprParams values instead of inline literals; needs a backend with a filter-template "
            "spec (default 0)"
        ),
    )
    parser.add_argument(
        "--search-agg-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase search queries that are faceted searches (searchAggregation: "
            "buckets over scalar keys with metrics, order, topHits and subAggregation); needs a "
            "backend with a search-aggregation spec and scalar fields (default 0)"
        ),
    )
    parser.add_argument(
        "--selectivity-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase queries whose filter is replaced by a coarse selectivity band "
            "(zero / one / small / half / all) built from the profiled per-value counts; designed "
            "to hit pushdown, range and aggregation boundaries (default 0)"
        ),
    )
    parser.add_argument(
        "--text-match-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase queries that get a TEXT_MATCH/PHRASE_MATCH predicate on an "
            "enable_match text field; needs a profiled token index (default 0)"
        ),
    )
    parser.add_argument(
        "--expr-equiv-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase queries whose filter gets a semantics-preserving rewrite "
            "(double negation, operand swap, De Morgan, IN expansion); the two query endpoints "
            "must return the same ids (default 0)"
        ),
    )
    parser.add_argument(
        "--lifecycle-settle",
        type=float,
        default=None,
        help=(
            "seconds to wait after each lifecycle deletion, so the level-zero compaction "
            "trigger can run inside the measured window; default 0"
        ),
    )
    parser.add_argument(
        "--lifecycle-gc-wait",
        type=float,
        default=None,
        help=(
            "seconds to wait after the lifecycle teardown drops its collections, so the "
            "collection garbage collector runs inside the measured window; default 0"
        ),
    )
    parser.add_argument(
        "--lifecycle-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase queries replaced by a management operation "
            "(create/insert/index/load/flush/compact/drop); default 0 keeps the run query-only"
        ),
    )
    parser.add_argument(
        "--json-array-rate",
        type=float,
        default=None,
        help=(
            "share of random filters replaced by a JSON/Array expression "
            "(JSON path, array_contains, array_length, element access); default 0"
        ),
    )
    parser.add_argument(
        "--search-chaos-rate",
        type=float,
        default=None,
        help=(
            "share of searches using the search-chaos corpus (zero/constant/unit/extreme/sparse "
            "vectors, larger nq, and unusual valid search-parameter combinations); default 0"
        ),
    )
    parser.add_argument(
        "--literal-chaos-rate",
        type=float,
        default=None,
        help=(
            "share of filter literals drawn from the adversarial corpus (quotes, backslashes, "
            "Unicode, wildcard markers, long-but-valid strings); default 0"
        ),
    )
    parser.add_argument(
        "--negative-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase queries that get one deliberately invalid mutation (top-k, "
            "group size, reversed range, unknown field, malformed analyzer config, ...); the "
            "expected refusal codes are attached and unexpected codes/acceptances become findings "
            "(default 0)"
        ),
    )
    parser.add_argument(
        "--fts-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase search queries that are BM25 full-text searches (raw text "
            "against the sparse field of an analysed text field); needs a full-text-search spec "
            "and a text source (default 0)"
        ),
    )
    parser.add_argument(
        "--facet-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase queries that are direct facet-count requests over one indexed "
            "scalar field; needs a backend with a facet spec and scalar fields (default 0)"
        ),
    )
    parser.add_argument(
        "--facet-filter-rate",
        type=float,
        default=None,
        help=(
            "share of facet requests that carry a filter on the facet field itself; such filters "
            "let the exact-count oracle reuse the profiled column counts (default 0.5)"
        ),
    )
    parser.add_argument(
        "--facet-exact-rate",
        type=float,
        default=None,
        help=(
            "share of facet requests that ask for exact counts; non-exact requests keep only "
            "structural facet checks (default 1.0)"
        ),
    )
    parser.add_argument(
        "--analyzer-rate",
        type=float,
        default=None,
        help=(
            "share of random-phase queries that are run_analyzer requests (token streams rather "
            "than rows); needs a backend with an analyzer spec (default 0)"
        ),
    )
    parser.add_argument(
        "--no-scheduling",
        dest="scheduling",
        action="store_false",
        default=None,
        help=(
            "keep every dimension's weight at 1.0 for the whole run (disables the decay that "
            "shrinks a family after it stops producing new features)"
        ),
    )
    parser.add_argument(
        "--feature-probes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "run native backend feature probes (Qdrant: filter truth table) alongside the fuzz "
            "workload and archive the report"
        ),
    )
    parser.add_argument(
        "--stateful-ops",
        type=int,
        default=None,
        help="run this many stateful write/read operations before the fuzz workload",
    )
    parser.add_argument(
        "--stateful-queries",
        type=int,
        default=None,
        help="generated read queries per stateful write step (0 keeps the write/read-only stage)",
    )
    parser.add_argument(
        "--stateful-workers",
        type=int,
        default=None,
        help="concurrent writers in the interleaved stateful stage (1 keeps a single writer)",
    )
    parser.add_argument(
        "--stateful-conflict-every",
        type=int,
        default=None,
        help="run a same-id conflicting upsert round every N stateful steps (0 disables)",
    )
    parser.add_argument(
        "--state-config",
        default=None,
        help="dataset config for the stateful stage (defaults to the backend's state fixture)",
    )
    parser.add_argument(
        "--report-known-issues",
        action="store_true",
        default=False,
        help=(
            "count already-tracked/fixed upstream issues (hybrid empty-result 1805 and REST query "
            "negative-limit acceptance) as failures again; by default they are recorded in "
            "known_issue_counts and excluded from failed"
        ),
    )
    parser.add_argument("--prepare", action="store_true", help="create and seed the target described by --config")
    parser.add_argument("--config", default=None, help="backend connection and dataset JSON config")
    parser.add_argument(
        "--scene",
        action="store_true",
        help=(
            "run one self-contained scene: create a seed-derived collection, seed it, build its "
            "index, load it, profile it, fuzz it and drop it -- all in this process"
        ),
    )
    parser.add_argument(
        "--schema-variant",
        default="dense_text",
        choices=_scene_variants() + ("random",),
        help="schema a scene creates (random draws one from the seed); ignored without --scene",
    )
    parser.add_argument("--scene-rows", type=int, default=None, help="rows a scene seeds (default: the variant's)")
    parser.add_argument("--scene-batch", type=int, default=None, help="insert batch size of a scene")
    parser.add_argument("--scene-prefix", default="vdbsmith_s_", help="name prefix of a scene's collection")
    parser.add_argument("--scene-keep", action="store_true", help="keep the scene collection (debugging only)")
    parser.add_argument("--scene-sweep", action="store_true", help="drop stale scene collections before creating one")
    parser.add_argument(
        "--scene-flush-batches",
        action="store_true",
        help="flush after every insert batch, so the scene collection has several segments",
    )
    parser.add_argument(
        "--run-config",
        default="",
        help="JSON file with the run settings (phase, count, seed, rates, send/profile, output dir); flags override it",
    )
    args = parser.parse_args()
    run_config = apply_run_config(parser, args)
    if not 0.0 <= args.reversed_range_rate <= 1.0:
        parser.error("--reversed-range-rate must be within [0, 1]")
    if not 0.0 <= args.scalar_query_rate <= 1.0:
        parser.error("--scalar-query-rate must be within [0, 1]")
    if not 0.0 <= args.group_rate <= 1.0:
        parser.error("--group-rate must be within [0, 1]")
    if not 0.0 <= args.hybrid_rate <= 1.0:
        parser.error("--hybrid-rate must be within [0, 1]")
    if not 0.0 <= args.query_agg_rate <= 1.0:
        parser.error("--query-agg-rate must be within [0, 1]")
    if not 0.0 <= args.expr_param_rate <= 1.0:
        parser.error("--expr-param-rate must be within [0, 1]")
    if not 0.0 <= args.search_agg_rate <= 1.0:
        parser.error("--search-agg-rate must be within [0, 1]")
    if not 0.0 <= args.analyzer_rate <= 1.0:
        parser.error("--analyzer-rate must be within [0, 1]")
    if not 0.0 <= args.fts_rate <= 1.0:
        parser.error("--fts-rate must be within [0, 1]")
    if not 0.0 <= args.facet_rate <= 1.0:
        parser.error("--facet-rate must be within [0, 1]")
    if not 0.0 <= args.facet_filter_rate <= 1.0:
        parser.error("--facet-filter-rate must be within [0, 1]")
    if not 0.0 <= args.facet_exact_rate <= 1.0:
        parser.error("--facet-exact-rate must be within [0, 1]")
    if not 0.0 <= args.negative_rate <= 1.0:
        parser.error("--negative-rate must be within [0, 1]")
    if not 0.0 <= args.selectivity_rate <= 1.0:
        parser.error("--selectivity-rate must be within [0, 1]")
    if not 0.0 <= args.text_match_rate <= 1.0:
        parser.error("--text-match-rate must be within [0, 1]")
    if not 0.0 <= args.expr_equiv_rate <= 1.0:
        parser.error("--expr-equiv-rate must be within [0, 1]")
    if not 0.0 <= args.literal_chaos_rate <= 1.0:
        parser.error("--literal-chaos-rate must be within [0, 1]")
    if not 0.0 <= args.search_chaos_rate <= 1.0:
        parser.error("--search-chaos-rate must be within [0, 1]")
    if not 0.0 <= args.json_array_rate <= 1.0:
        parser.error("--json-array-rate must be within [0, 1]")
    if not 0.0 <= args.lifecycle_rate <= 1.0:
        parser.error("--lifecycle-rate must be within [0, 1]")
    if args.lifecycle_gc_wait < 0:
        parser.error("--lifecycle-gc-wait must be non-negative")
    if not 0.0 <= args.oracle_rate <= 1.0:
        parser.error("--oracle-rate must be within [0, 1]")
    if args.row_count is not None and args.row_count < 0:
        parser.error("--row-count must be non-negative")
    phase = Phase(args.phase)
    # An omitted --count is 10 normally; under the random phase even the run size is random,
    # drawn from its own RNG so a seed still reproduces the exact same workload.
    count = args.count if args.count is not None else fallback_count(phase, args.seed)

    if args.scene:
        if args.prepare:
            parser.error("--scene and --prepare are mutually exclusive")
        if args.feature_probes:
            parser.error("--feature-probes is not supported with --scene yet")
        runtime = resolve_backend(args.vdb)
        if runtime is None or runtime.scene_runner is None:
            parser.error(f"--scene is not supported for backend {args.vdb!r}")
        scene_settings = apply_scene_config(args, run_config)
        if scene_settings:
            print(
                "scene config: "
                + ", ".join(f"{name}={value}" for name, value in scene_settings.items()),
                file=sys.stderr,
            )
        if not args.run_config:
            applied = apply_scene_profile(args)
            if applied:
                print(
                    "scene profile: " + ", ".join(f"{name}={value}" for name, value in applied.items()),
                    file=sys.stderr,
                )
        code = runtime.run_scene(
            args,
            parser,
            lambda state, setup: _assemble_engine(parser, args, state, setup),
            _archive,
        )
        if code:
            raise SystemExit(code)
        return

    runtime = resolve_backend(args.vdb)
    if args.prepare:
        if runtime is None or runtime.preparer is None:
            parser.error(f"--prepare is not supported for backend {args.vdb!r}")
        try:
            config_path = args.config or runtime.default_config
            if not config_path:
                parser.error(f"backend {args.vdb!r} has no default config; pass --config")
            config_data = json.loads(_read_config_text(config_path))
            declared = config_data.get("vdb")
            if declared and declared not in {args.vdb, runtime.name}:
                parser.error(
                    f"{config_path} declares vdb={declared!r}, but --vdb is {args.vdb!r}"
                )
            config = runtime.parse_config(config_data)
            result = runtime.prepare(config)
        except (OSError, json.JSONDecodeError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    setup_config = None
    if args.config:
        if runtime is None or runtime.config_type is None:
            known = ", ".join(sorted(available_backends())) or "none"
            parser.error(
                f"--config is not supported for backend {args.vdb!r}; backends with a data plane: {known}"
            )
        try:
            config_data = json.loads(_read_config_text(args.config))
            setup_config = runtime.parse_config(config_data)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            parser.error(str(error))
        declared = config_data.get("vdb")
        if declared and declared not in {args.vdb, runtime.name}:
            parser.error(
                f"{args.config} declares vdb={declared!r}, but --vdb is {args.vdb!r}"
            )
        collection = setup_config.collection
        vector_field = setup_config.vector_field
        dimension = setup_config.dimension
        metric = setup_config.metric
        scalar_fields = setup_config.scalar_fields
        output_fields = tuple(scalar_fields)
        vector_fields = {vector.name: vector.dimension for vector in setup_config.vector_fields}
        vector_metrics = {vector.name: vector.metric for vector in setup_config.vector_fields}
        text_vector_fields = frozenset(
            text.function_output for text in setup_config.text_fields if text.function_output
        )
        text_fields = tuple(text.name for text in setup_config.text_fields)
        match_fields = tuple(text.name for text in setup_config.text_fields if text.enable_match)
        text_sources = {
            text.name: text.function_output
            for text in setup_config.text_fields
            if text.function_output
        }
        vocabulary = getattr(runtime.adapter, "vocabulary", None)
        fts_spec = getattr(vocabulary, "full_text_search", None)
        text_sources_are_fields = bool(fts_spec is not None and fts_spec.source_is_field)
        if text_sources_are_fields:
            # Qdrant's BM25 query targets the text payload field directly; there is no
            # function-generated sparse field to name.
            text_sources = {text.name: text.name for text in setup_config.text_fields}
        if getattr(vocabulary, "supports_text_match", True) is False:
            match_fields = ()
    else:
        collection = args.collection
        vector_field = args.vector_field
        dimension = args.dimension
        metric = args.metric
        scalar_fields = _json_argument(parser, "--scalar-fields", args.scalar_fields)
        output_fields = tuple(_json_argument(parser, "--output-fields", args.output_fields))
        vector_fields = {vector_field: dimension}
        vector_metrics = {}
        text_vector_fields = frozenset()
        text_fields = ()
        match_fields = ()
        text_sources = {}
        text_sources_are_fields = False

    feature_probe_report: dict[str, Any] | None = None
    if args.feature_probes:
        if setup_config is None:
            parser.error("--feature-probes requires --config")
        if runtime is None or runtime.feature_probes is None:
            parser.error(f"--feature-probes is not supported for backend {args.vdb!r}")
        try:
            feature_probe_report = runtime.feature_probes(setup_config)
        except Exception as error:  # probe failure must not hide the fuzz half
            feature_probe_report = {"ok": False, "error": str(error), "cases": []}
        if feature_probe_report.get("ok"):
            print(
                f"feature probes: {feature_probe_report.get('case_count', 0)} cases passed",
                file=sys.stderr,
            )
        else:
            print(
                "feature probes: FAILED "
                f"({feature_probe_report.get('failed', 0)} case failures, "
                f"{feature_probe_report.get('error', '')})",
                file=sys.stderr,
            )

    stateful_report = _run_stateful_stage(parser, args, runtime, setup_config)

    # Row count precedence: an explicit flag, then what the target reports, then what the config
    # declares, then the model default. The generator probes whichever boundary it is told about,
    # so a declared count that disagrees with the data sends the boundary somewhere useless.
    row_count = args.row_count if args.row_count is not None else (setup_config.row_count if setup_config else 100)
    columns: dict = {}
    text_profiles: dict = {}
    reported_row_count: int | None = None
    row_count_source: str | None = None
    if args.profile:
        if not setup_config:
            parser.error("--profile requires --config")
        if runtime is None or runtime.profiler is None:
            parser.error(f"--profile is not supported for backend {args.vdb!r}")
        profiler = runtime.profiler_for(setup_config)
        try:
            row_count, columns = profiler.profile()
            text_profiles = profiler.text_profiles()
        except (RuntimeError, ValueError) as error:
            parser.error(f"--profile could not read {setup_config.collection}: {error}")
        reported_row_count = profiler.reported_row_count
        row_count_source = profiler.row_count_source
        if reported_row_count is not None and reported_row_count != row_count:
            # Some backends' statistics count rows that were overwritten or deleted until
            # compaction rewrites the segments; the boundary has to follow the rows a query can
            # actually reach (measured on Milvus 3.0.3).
            print(
                f"warning: {setup_config.collection} statistics report {reported_row_count} rows, "
                f"but the live count reaches {row_count}; using {row_count}",
                file=sys.stderr,
            )

    state = StateProfile(
        collection=collection,
        vector_fields=vector_fields,
        metric=metric,
        search_params=_json_argument(parser, "--search-params", args.search_params),
        scalar_fields=scalar_fields,
        json_fields=setup_config.json_fields if setup_config else (),
        json_paths=dict(setup_config.json_paths) if setup_config else {},
        uuid_fields=setup_config.uuid_fields if setup_config else (),
        object_array_paths={
            f"{name}[].{prop}": kind
            for name, properties in (setup_config.object_array_fields if setup_config else {}).items()
            for prop, kind in properties.items()
        },
        array_fields=setup_config.array_fields if setup_config else {},
        output_fields=output_fields,
        row_count=row_count,
        columns=columns,
        vector_metrics=vector_metrics,
        text_vector_fields=text_vector_fields,
        text_fields=text_fields,
        match_fields=match_fields,
        text_sources=text_sources,
        text_sources_are_fields=text_sources_are_fields,
        text_profiles=text_profiles,
    )
    state.validate()
    engine, target = _assemble_engine(parser, args, state, setup_config)
    external = JsonlCoverageCollector(args.coverage_file).load() if args.coverage_file else {}
    context = {
        "vdb": args.vdb,
        "collection": state.collection,
        "phase": phase.value,
        "seed": args.seed,
        "target": target if args.send else None,
        "run_config": args.run_config or None,
        "requested": count,
        "errors_only": args.errors_only,
        "scheduling": args.scheduling,
        "feature_probes": feature_probe_report or {},
        "stateful": stateful_report or {},
        "report_known_issues": args.report_known_issues,
        "reversed_range_rate": args.reversed_range_rate,
        "scalar_query_rate": args.scalar_query_rate,
        "group_rate": args.group_rate,
        "hybrid_rate": args.hybrid_rate,
        "query_agg_rate": args.query_agg_rate,
        "expr_param_rate": args.expr_param_rate,
        "search_agg_rate": args.search_agg_rate,
        "analyzer_rate": args.analyzer_rate,
        "fts_rate": args.fts_rate,
        "facet_rate": args.facet_rate,
        "facet_filter_rate": args.facet_filter_rate,
        "facet_exact_rate": args.facet_exact_rate,
        "negative_rate": args.negative_rate,
        "selectivity_rate": args.selectivity_rate,
        "text_match_rate": args.text_match_rate,
        "expr_equiv_rate": args.expr_equiv_rate,
        "literal_chaos_rate": args.literal_chaos_rate,
        "search_chaos_rate": args.search_chaos_rate,
        "json_array_rate": args.json_array_rate,
        "row_count": state.row_count,
        "row_count_reported": reported_row_count,
        "row_count_source": row_count_source,
        "profiled_columns": len(state.columns),
        "text_fields_profiled": len(state.text_profiles),
        "text_tokens": sum(len(profile.token_ids) for profile in state.text_profiles.values()),
        "oracle_rate": args.oracle_rate,
    }
    try:
        outcomes = engine.run(count, phase, external)
    except BaseException:
        # The engine turns serialization failures into outcomes, but the run can still stop
        # early (Ctrl-C, or an executor that raises outside its own error handling). Archive
        # whatever was produced first: a partial run on disk beats a lost one.
        _archive(engine, args, context)
        raise

    _archive(engine, args, context)
    if not args.quiet:
        print(json.dumps(outcomes, indent=2, ensure_ascii=False))


def _state_query_reader(
    state_config: Any,
    runtime: Any,
    seed: int,
) -> Any:
    """Build a callback that runs one normal generated query against the state collection."""
    from .executor import HttpExecutor
    from .generator import QueryGenerator
    from .models import Phase, QueryKind
    from .oracles import query_filter_companion_for
    from .state import StateProfile

    adapter = runtime.adapter()
    state = StateProfile(
        collection=state_config.collection,
        vector_fields={vector.name: vector.dimension for vector in state_config.vector_fields},
        metric=state_config.metric,
        scalar_fields=dict(state_config.scalar_fields),
        output_fields=("id", *state_config.scalar_fields),
        row_count=state_config.row_count,
    )
    generator = QueryGenerator(
        state,
        seed=seed,
        vocabulary=adapter.vocabulary,
        supported_kinds=(QueryKind.VECTOR, QueryKind.FILTERED_VECTOR, QueryKind.QUERY),
    )
    executor = HttpExecutor(
        runtime.target(state_config),
        runtime.timeout(state_config),
        runtime.headers(state_config),
    )

    def send(query: Any) -> tuple[set[int] | None, str | None]:
        try:
            request = adapter.serialize(query)
        except (AdapterError, ValueError, TypeError) as error:
            return None, f"state query serialization failed: {error}"
        result = executor.execute(request)
        if not result.succeeded:
            return None, f"state query failed: status={result.status} code={result.vdb_code}"
        rows = adapter.rows(result)
        if rows is None:
            return None, "state query returned no row shape"
        id_field = adapter.vocabulary.id_field
        return {
            int(row[id_field])
            for row in rows
            if isinstance(row, dict) and isinstance(row.get(id_field), int)
        }, None

    def read(ledger: Any) -> str | None:
        try:
            query = next(generator.generate(1, Phase.RANDOM))
        except StopIteration:
            return "generator produced no state query"
        returned, error = send(query)
        if error:
            return error
        assert returned is not None
        unexpected = returned - set(ledger.records)
        if unexpected:
            return f"state query returned ids absent from ledger: {sorted(unexpected)[:6]}"
        if query.kind is QueryKind.FILTERED_VECTOR and query.filter is not None:
            companion = query_filter_companion_for(query, adapter.vocabulary)
            if companion is not None:
                expected, error = send(companion)
                if error:
                    return f"filter companion failed: {error}"
                assert expected is not None
                invented = returned - expected
                if invented:
                    return f"filtered state query invented ids: {sorted(invented)[:6]}"
                if (
                    query.search_params.get("exact") is True
                    and len(expected) <= query.limit
                ):
                    missing = expected - returned
                    if missing:
                        return (
                            "exact filtered state query missed ids: "
                            f"{sorted(missing)[:6]}"
                        )
        return None

    return read


def _run_stateful_stage(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    runtime: Any,
    main_config: Any,
) -> dict[str, Any] | None:
    """Run the write/read statefuzz stage as part of the same CLI invocation."""
    if not args.stateful_ops:
        return None
    if args.stateful_ops < 0:
        parser.error("--stateful-ops must be non-negative")
    if args.stateful_queries < 0:
        parser.error("--stateful-queries must be non-negative")
    if args.stateful_workers < 1:
        parser.error("--stateful-workers must be >= 1")
    if args.stateful_conflict_every < 0:
        parser.error("--stateful-conflict-every must be non-negative")
    if runtime is None or runtime.state_backend is None:
        parser.error(f"--stateful-ops is not supported for backend {args.vdb!r}")
    path = args.state_config or runtime.default_state_config
    if not path:
        parser.error(f"backend {args.vdb!r} has no default state config; pass --state-config")
    try:
        document = json.loads(_read_config_text(path))
        state_config = runtime.parse_config(document)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(f"--state-config: {error}")
    if main_config is not None and getattr(state_config, "collection", None) == getattr(
        main_config, "collection", None
    ):
        parser.error("--stateful-ops must not target the fuzz collection; use a separate state config")
    from .statefuzz import StateFuzzer, StateFuzzError

    try:
        backend = runtime.statefuzz_backend(state_config)
        fuzzer = StateFuzzer(
            backend,
            seed=args.seed,
            operations=args.stateful_ops,
            reset=True,
            workers=args.stateful_workers,
            conflict_every=args.stateful_conflict_every,
        )
        reader = (
            _state_query_reader(state_config, runtime, args.seed)
            if args.stateful_queries > 0
            else None
        )
        result = (
            fuzzer.run_interleaved(reader, args.stateful_queries)
            if reader is not None
            else fuzzer.run()
        )
    except (StateFuzzError, RuntimeError, ValueError) as error:
        print(f"stateful stage: FAILED ({error})", file=sys.stderr)
        return {"ok": False, "error": str(error), "config": path}
    print(
        f"stateful stage: operations={result.get('operations')} "
        f"checks={result.get('checks')} queries={result.get('queries', 0)} "
        f"alive={result.get('alive')}",
        file=sys.stderr,
    )
    return {"ok": True, "config": path, "result": result}


def _archive(engine: FuzzEngine, args: argparse.Namespace, context: dict[str, Any]) -> None:
    """Persist the outcomes produced so far, if the run was asked to be archived."""
    context["request_counts"] = {
        "http": getattr(engine.executor, "requests", 0) if engine.executor else 0,
        "generated": len(getattr(engine, "outcomes", []) or []),
    }
    context["write_verification"] = {
        "row_count_checks": getattr(engine, "stats_checks", 0),
        "row_count_mismatch": getattr(engine, "stats_mismatch", 0),
        "partition_checks": getattr(engine, "partition_checks", 0),
        "partition_leaks": getattr(engine, "partition_leaks", 0),
    }
    context["delete_verification"] = {
        "checks": getattr(engine, "delete_checks", 0),
        "leaks": getattr(engine, "delete_leaks", 0),
    }
    context["response_checks"] = getattr(engine, "response_checks", 0)
    context["check_skips"] = dict(getattr(engine, "check_skips", {}) or {})
    teardown = engine.teardown_lifecycle()
    if teardown and teardown.get("dropped") and getattr(args, "lifecycle_gc_wait", 0):
        # Deleting a collection only marks its segments; the collector that frees them
        # runs on its own schedule. Waiting here keeps that work inside the window the
        # run is measuring instead of leaving it to whatever happens next.
        time.sleep(float(args.lifecycle_gc_wait))
    if teardown:
        context["teardown"] = teardown
        if teardown.get("failed"):
            print(f"warning: lifecycle teardown left {teardown['failed']}", file=sys.stderr)
    if not args.output_dir:
        return
    outcomes = list(getattr(engine, "outcomes", []) or [])
    if not outcomes:
        return
    location = persist_run(args.output_dir, outcomes, context, errors_only=args.errors_only)
    probes = context.get("feature_probes") or {}
    if probes.get("suites") or probes.get("cases"):
        (location.directory / "feature_probes.json").write_text(
            json.dumps(probes, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    stateful = context.get("stateful") or {}
    if stateful:
        (location.directory / "stateful.json").write_text(
            json.dumps(stateful, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    summary = json.loads(location.summary.read_text(encoding="utf-8"))
    # "0 archived" with a summary-only directory is the good outcome: nothing failed. Going to
    # stderr keeps stdout a pure JSON document for piping and tests.
    record = location.records.name if location.records else f"no {FAILURES_FILE}"
    print(
        f"{len(outcomes)} queries run, {summary['failed']} failed, "
        f"{summary['archived']} archived as {record} in {location.directory}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
