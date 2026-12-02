"""Persist one fuzz run to disk without overwriting earlier runs.

Actors: a single ``persist_run`` call per CLI invocation. It creates a directory named after
the run's UTC start time plus phase (``20260101T120000Z-valid``) and appends one line to
``index.md`` in the parent output directory so a series of runs stays reviewable in order.

Two modes, and every run writes a ``summary.json`` either way:

* ``errors_only=True`` (what the CLI uses by default) archives only the outcomes that failed --
  a backend rejection, a transport failure, an HTTP error, or an adapter that could not build a
  request. A rejection the engine attributes to a degenerate request (an unbounded scalar query
  with no predicate that selects anything) is counted apart and not archived: it follows from the
  input, not from the backend. Successes are counted in the summary but not written out, so a long
  run's archive stays small enough to read. The failures land in ``failures.json``; a run with
  nothing to report writes the summary and no failure file at all.
* ``errors_only=False`` archives every outcome as ``outcomes.json``.

Two contracts matter:

* **No run is ever overwritten.** If the timestamp directory already exists -- two runs inside
  the same second, or a manual re-run after copying a directory -- a numeric suffix is added.
  The returned path is therefore always a fresh directory that this call created.
* **The summary always describes the whole run**, not just the archived subset: ``count``,
  ``failed``, ``vdb_code_counts`` and the rest cover every query issued, so filtering the
  archive never hides how much was tested. Use ``--output-dir`` for machine-readable archival;
  stdout still carries the full JSON.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Archive file names, fixed so consumers can rely on them.
OUTCOMES_FILE = "outcomes.json"
FAILURES_FILE = "failures.json"
# Summary file name, fixed for the same reason.
SUMMARY_FILE = "summary.json"
# Human-readable run log, appended to across runs.
INDEX_FILE = "index.md"


@dataclass(frozen=True)
class RunLocation:
    """Where one run was written.

    ``records`` points at whichever archive file this mode produced, and is ``None`` for an
    errors-only run that found nothing to report.
    """

    directory: Path
    records: Path | None
    summary: Path
    errors_only: bool = False

    @property
    def outcomes(self) -> Path | None:
        """Deprecated alias for :attr:`records`, kept for callers written before the modes."""
        return self.records

    @property
    def failures(self) -> Path | None:
        """The failure file, which exists only in errors-only mode."""
        return self.records if self.errors_only else None


def has_adapter_error(outcome: dict[str, Any]) -> bool:
    """Whether the adapter refused to build a request for this outcome."""
    return bool(outcome.get("adapter_error"))


def has_transport_error(outcome: dict[str, Any]) -> bool:
    """Whether the request never produced an HTTP response."""
    result = outcome.get("result")
    return bool(result) and bool(result.get("error"))


def has_backend_error(outcome: dict[str, Any]) -> bool:
    """Whether the backend answered, but with a failure: bad HTTP status or non-zero code."""
    result = outcome.get("result")
    if not result:
        return False
    code = result.get("vdb_code")
    if code not in (None, 0, "0"):
        return True
    status = result.get("status")
    return status is not None and status >= 400


def has_oracle_violation(outcome: dict[str, Any]) -> bool:
    """Whether a self-consistency check caught something the backend got wrong.

    The request succeeded and the backend reported no error, so nothing else in this module would
    have noticed: an invariant violation is the only evidence that a confident answer is wrong.
    """
    oracle = outcome.get("oracle")
    return bool(oracle) and bool(oracle.get("violations"))


def has_expected_rejection(outcome: dict[str, Any]) -> bool:
    """Whether the engine flagged a rejection that follows from the request or a ruled behaviour.

    Two measured shapes are tagged: a scalar query with ``limit = 0`` whose predicate is absent or
    constant (an unbounded scan, which Milvus refuses), and an ``avg`` aggregate over an empty
    result set (``1100 division by zero``, ruled a server behaviour rather than a defect). The
    reason is recorded on the outcome so a run can report how often each happened without reporting
    either as a finding.
    """
    return bool(outcome.get("expected_rejection"))


def has_known_issue(outcome: dict[str, Any]) -> bool:
    """Whether the outcome demonstrates an upstream issue that already has a fix/tracker."""
    return bool(outcome.get("known_issue"))


#: Bug classes that are failures even though they carry no non-zero backend code: an invalid probe
#: that was accepted, a 5xx whose body still said ``code 0``, or a 200 whose body has no code.
NON_CODE_BUG_CLASSES = frozenset({"server_error", "unexpected_acceptance", "unparseable_response"})


def is_failure(outcome: dict[str, Any]) -> bool:
    """Whether an outcome is worth archiving when only failures are kept.

    A request that reached the backend and succeeded is not a failure, and neither is a query the
    backend accepted but that found no matching rows -- unless an oracle check says the underlying
    answer was wrong. A rejection already attributed to a degenerate request is not a failure
    either, but nothing else is excused: a transport failure, an adapter that could not build the
    request, an oracle violation, an unexpected acceptance and a server error all still count.
    """
    if (
        has_adapter_error(outcome)
        or has_transport_error(outcome)
        or has_oracle_violation(outcome)
    ):
        return True
    if has_known_issue(outcome):
        # A known upstream issue is reported separately; it is not a new finding on this build.
        return False
    if outcome.get("bug_class") in NON_CODE_BUG_CLASSES:
        return True
    return has_backend_error(outcome) and not has_expected_rejection(outcome)


def _timestamp_slug(moment: datetime) -> str:
    return moment.strftime("%Y%m%dT%H%M%SZ")


def unique_run_directory(root: Path, moment: datetime | None = None, label: str | None = None) -> Path:
    """Create and return a directory for this run, never reusing an existing one.

    ``label`` (usually the generation phase) is appended to the timestamp so a directory
    listing distinguishes a valid run from a boundary or invalid one at a glance.
    """
    moment = moment or datetime.now(timezone.utc)
    root = Path(root)
    base = _timestamp_slug(moment)
    if label:
        base = f"{base}-{_slug(label)}"
    candidate = root / base
    suffix = 1
    while candidate.exists():
        candidate = root / f"{base}-{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _slug(text: str) -> str:
    """Reduce arbitrary text to a filesystem-safe lowercase token."""
    cleaned = "".join(character if character.isalnum() else "-" for character in text.lower())
    return "-".join(part for part in cleaned.split("-") if part) or "run"


def summarize(outcomes: list[dict[str, Any]], context: dict[str, Any]) -> dict[str, Any]:
    """Aggregate one run's outcomes into a compact record.

    The ``vdb_code`` histogram is the headline number: a backend that answers HTTP 200 for
    rejected queries (Milvus) is only distinguishable through it.
    """
    codes: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    lifecycle_ops: Counter[str] = Counter()
    adapter_errors: Counter[str] = Counter()
    violation_kinds: Counter[str] = Counter()
    expected_rejections: Counter[str] = Counter()
    bug_classes: Counter[str] = Counter()
    known_issues: Counter[str] = Counter()
    selectivities: Counter[str] = Counter()
    coverage: Counter[str] = Counter()
    check_counts: Counter[str] = Counter()
    chaos_kinds: Counter[str] = Counter()
    literal_chaos_kinds: Counter[str] = Counter()
    violations = 0
    checks = 0
    errors = 0
    failed = 0
    retained = 0
    latencies: list[float] = []
    messages: dict[str, str] = {}

    for outcome in outcomes:
        query = outcome.get("query") or {}
        result = outcome.get("result")
        kinds[str(query.get("kind"))] += 1
        if (outcome.get("query") or {}).get("op"):
            lifecycle_ops[outcome["query"]["op"]] += 1
        if outcome.get("new_coverage_or_feature"):
            retained += 1
        if is_failure(outcome):
            failed += 1
        reason = outcome.get("expected_rejection")
        if reason:
            expected_rejections[str(reason)] += 1
        bug = outcome.get("bug_class")
        if bug:
            bug_classes[str(bug)] += 1
        known = outcome.get("known_issue")
        if known:
            known_issues[str(known)] += 1
        selectivity = query.get("selectivity")
        if selectivity:
            selectivities[str(selectivity)] += 1
        if query.get("filter"):
            coverage["filtered"] += 1
        if query.get("group_by"):
            coverage["grouped"] += 1
        if query.get("group_by_fields"):
            coverage["query_grouping"] += 1
        if query.get("aggregations"):
            coverage["query_aggregation"] += 1
        if query.get("filter_template"):
            coverage["expr_params"] += 1
        if query.get("offset") is not None:
            coverage["offset"] += 1
        params = query.get("search_params") or {}
        if isinstance(params, dict) and ("radius" in params or "range_filter" in params):
            coverage["range"] += 1
        if query.get("text_predicate"):
            coverage["text_predicate"] += 1
        if query.get("equivalent_filter"):
            coverage["filter_equivalence"] += 1
        if query.get("literal_chaos"):
            coverage["literal_chaos"] += 1
            literal_chaos_kinds[str(query.get("kind"))] += 1
        if query.get("search_chaos"):
            coverage["search_chaos"] += 1
            chaos_kinds[str(query.get("kind"))] += 1
        if query.get("json_array_filter"):
            coverage["json_array_filter"] += 1
        if query.get("search_aggregation"):
            coverage["search_aggregation"] += 1
        facet = query.get("facet")
        if isinstance(facet, dict):
            coverage["facet"] += 1
            if query.get("filter") is not None:
                coverage["facet_filtered"] += 1
            if facet.get("exact"):
                coverage["facet_exact"] += 1
        if query.get("negative"):
            coverage["negative"] += 1
        if selectivity:
            coverage["selectivity"] += 1
        if query.get("sub_requests"):
            coverage["hybrid_subrequests"] += 1
        if query.get("extra_vectors"):
            coverage["nq_gt1"] += 1
        if query.get("analyzer_texts"):
            coverage["analyzer"] += 1
        oracle = outcome.get("oracle") or {}
        if oracle.get("checked"):
            checks += 1
        for name in oracle.get("checked") or []:
            check_counts[str(name)] += 1
        for violation in oracle.get("violations") or []:
            violations += 1
            violation_kinds[str(violation.get("kind"))] += 1
        failure = outcome.get("adapter_error")
        if failure:
            # The adapter refused to build a request, so nothing was sent. Counting this
            # apart from a transport error is what tells "we could not ask" from "the
            # database did not answer".
            adapter_errors[str(failure.get("type"))] += 1
        if result is None:
            statuses["not_serialized" if failure else "not_sent"] += 1
            continue
        # Only sent requests reach here, so every entry has a backend code or an explicit
        # "none" (an unparseable body), and the histogram never mixes in unsent queries.
        code = result.get("vdb_code")
        codes["none" if code is None else str(code)] += 1
        statuses[str(result.get("status"))] += 1
        if result.get("error"):
            errors += 1
        if isinstance(result.get("elapsed_ms"), int | float):
            latencies.append(float(result["elapsed_ms"]))
        if code not in (None, 0, "0") and result.get("vdb_message"):
            messages.setdefault(str(code), str(result["vdb_message"]))

    return {
        "started_utc": context.get("started_utc"),
        "collection": context.get("collection"),
        "vdb": context.get("vdb"),
        "phase": context.get("phase"),
        "count": len(outcomes),
        "seed": context.get("seed"),
        # The file the run's settings came from, when one was used, so the archive says how the
        # workload was declared as well as what it did.
        "run_config": context.get("run_config"),
        # The random phase's one opt-in for queries it knows the backend rejects; recorded so a
        # run's failure count can be read against the setting that produced it.
        "reversed_range_rate": context.get("reversed_range_rate"),
        "scalar_query_rate": context.get("scalar_query_rate"),
        "group_rate": context.get("group_rate"),
        "hybrid_rate": context.get("hybrid_rate"),
        # The two newer families: query-side aggregation and exprParams filter templates.
        "query_agg_rate": context.get("query_agg_rate"),
        "expr_param_rate": context.get("expr_param_rate"),
        # The faceted-search family: buckets instead of rows, so a run's failure count is only
        # readable next to the rate that asked for it.
        "search_agg_rate": context.get("search_agg_rate"),
        # The analyzer family: token streams instead of rows.
        "analyzer_rate": context.get("analyzer_rate"),
        "fts_rate": context.get("fts_rate"),
        "facet_rate": context.get("facet_rate"),
        "facet_filter_rate": context.get("facet_filter_rate"),
        "facet_exact_rate": context.get("facet_exact_rate"),
        "negative_rate": context.get("negative_rate"),
        "selectivity_rate": context.get("selectivity_rate"),
        "text_match_rate": context.get("text_match_rate"),
        "expr_equiv_rate": context.get("expr_equiv_rate"),
        "literal_chaos_rate": context.get("literal_chaos_rate"),
        "search_chaos_rate": context.get("search_chaos_rate"),
        "json_array_rate": context.get("json_array_rate"),
        "scheduling": context.get("scheduling"),
        "feature_probes": context.get("feature_probes") or {},
        "stateful": context.get("stateful") or {},
        # Similarly for the inputs that decide how meaningful the workload is: the collection size
        # the boundaries were drawn around, whether the target was profiled, and how many queries
        # were paired with a companion for the cross-response checks.
        "row_count": context.get("row_count"),
        # What the target's statistics claimed, when that disagreed with the rows a query can
        # actually reach; ``row_count_source`` says which number the run used.
        "row_count_reported": context.get("row_count_reported"),
        "row_count_source": context.get("row_count_source"),
        "profiled_columns": context.get("profiled_columns"),
        "text_fields_profiled": context.get("text_fields_profiled"),
        "text_tokens": context.get("text_tokens"),
        "oracle_rate": context.get("oracle_rate"),
        "target": context.get("target"),
        "sent": sum(1 for outcome in outcomes if outcome.get("result") is not None),
        "failed": failed,
        # Refusals the engine attributed to a degenerate request shape. Reported apart so a run's
        # failure count still says how much of the workload the backend answered badly.
        "expected_rejections": sum(expected_rejections.values()),
        "expected_rejection_counts": dict(sorted(expected_rejections.items())),
        "bug_class_counts": dict(sorted(bug_classes.items())),
        "unexpected_acceptances": bug_classes.get("unexpected_acceptance", 0),
        "known_issue_counts": dict(sorted(known_issues.items())),
        "known_issues": sum(known_issues.values()),
        "report_known_issues": bool(context.get("report_known_issues")),
        "selectivity_counts": dict(sorted(selectivities.items())),
        "retained_by_novelty": retained,
        "oracle_checks": checks,
        "oracle_violations": violations,
        "response_checks": int(context.get("response_checks") or 0),
        "check_skips": dict(sorted((context.get("check_skips") or {}).items())),
        "violation_counts": dict(sorted(violation_kinds.items())),
        "transport_errors": errors,
        "serialization_errors": sum(adapter_errors.values()),
        "adapter_error_counts": dict(sorted(adapter_errors.items())),
        "vdb_code_counts": dict(sorted(codes.items())),
        "http_status_counts": dict(sorted(statuses.items())),
        "kind_counts": dict(sorted(kinds.items())),
        "lifecycle_op_counts": dict(sorted(lifecycle_ops.items())),
        "setup": context.get("setup") or {},
        "delete_verification": context.get("delete_verification") or {},
        "write_verification": context.get("write_verification") or {},
        "request_counts": context.get("request_counts") or {},
        "teardown": context.get("teardown") or {},
        "coverage_counts": dict(sorted(coverage.items())),
        "search_chaos_kind_counts": dict(sorted(chaos_kinds.items())),
        "literal_chaos_kind_counts": dict(sorted(literal_chaos_kinds.items())),
        "check_counts": dict(sorted(check_counts.items())),
        "latency_ms": {
            "min": round(min(latencies), 3) if latencies else None,
            "max": round(max(latencies), 3) if latencies else None,
            "mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
        },
        "first_message_per_code": messages,
    }


def persist_run(
    output_root: str | Path,
    outcomes: list[dict[str, Any]],
    context: dict[str, Any] | None = None,
    errors_only: bool = True,
) -> RunLocation:
    """Archive a run into a fresh timestamped directory under ``output_root``.

    ``errors_only`` defaults to on, matching the CLI: only failed outcomes are written. Any
    caller -- including the CLI, which also passes ``context["errors_only"]`` -- can switch it
    off to archive every outcome. The summary always covers the entire run, so a filtered
    archive still reports how many queries were issued and how they were received.
    """
    context = dict(context or {})
    started = datetime.now(timezone.utc)
    context.setdefault("started_utc", started.isoformat(timespec="seconds"))
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    directory = unique_run_directory(root, started, label=context.get("phase"))

    summary = summarize(outcomes, context)
    summary["errors_only"] = errors_only
    summary["archived"] = 0

    records: Path | None = None
    if errors_only:
        failures = [outcome for outcome in outcomes if is_failure(outcome)]
        if failures:
            summary["archived"] = len(failures)
            records = directory / FAILURES_FILE
            records.write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        summary["archived"] = len(outcomes)
        records = directory / OUTCOMES_FILE
        records.write_text(json.dumps(outcomes, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_path = directory / SUMMARY_FILE
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    _append_index(root, directory, summary, errors_only)
    return RunLocation(directory=directory, records=records, summary=summary_path, errors_only=errors_only)


def _append_index(root: Path, directory: Path, summary: dict[str, Any], errors_only: bool) -> None:
    """Append one row per run so ``index.md`` lists every run in chronological order."""
    index = root / INDEX_FILE
    name = directory.name
    # Plain ASCII: the index is read by shells and editors that may not agree on UTF-8. When
    # nothing reached the backend the HTTP histogram is the informative one, so fall back to it.
    codes = ", ".join(f"{code}x{count}" for code, count in summary["vdb_code_counts"].items())
    if not codes:
        codes = ", ".join(f"{status}x{count}" for status, count in summary["http_status_counts"].items()) or "none"
    # Link the archive file when there is one, and the summary otherwise, so every run in the
    # table is reachable without guessing whether it had failures.
    target = f"{name}/{FAILURES_FILE}" if errors_only and summary["archived"] else f"{name}/{SUMMARY_FILE}"
    if not index.exists():
        index.write_text(
            "| run | collection | phase | count | failed | archived | vdb_code | retained |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n",
            encoding="utf-8",
        )
    row = (
        f"| [{name}]({target}) | {summary.get('collection')} | {summary.get('phase')} "
        f"| {summary.get('count')} | {summary.get('failed')} | {summary.get('archived')} "
        f"| {codes} | {summary.get('retained_by_novelty')} |\n"
    )
    with index.open("a", encoding="utf-8") as handle:
        handle.write(row)
