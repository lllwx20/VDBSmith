"""Invariants for run persistence.

Run archival is tested against a real directory tree because the properties under test are
filesystem ones: a fresh directory per run, an append-only index, and JSON that round-trips.
The tree lives under ``output/`` (already ignored by the repository) rather than the system
temp directory, which the sandbox may deny.
"""

from __future__ import annotations

import json
import shutil
import unittest
from datetime import datetime, timezone
from pathlib import Path

from support import PROJECT_ROOT, run_cli_json

from vdbsmith.runlog import (
    FAILURES_FILE,
    INDEX_FILE,
    OUTCOMES_FILE,
    SUMMARY_FILE,
    is_failure,
    persist_run,
    summarize,
    unique_run_directory,
)

OUTPUT_ROOT = PROJECT_ROOT / "output" / "test-runs"


def outcome(kind: str = "vector", code: int | None = 0, status: int | None = 200, retained: bool = False, message: str | None = None) -> dict:
    return {
        "query": {"kind": kind, "limit": 5},
        "request": {"method": "POST", "path": "/v2/vectordb/entities/search"},
        "result": None if status is None else {
            "status": status,
            "elapsed_ms": 2.0,
            "response_bytes": 10,
            "error": None,
            "body": "",
            "vdb_code": code,
            "vdb_message": message,
        },
        "new_coverage_or_feature": retained,
    }


class UniqueRunDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.root = OUTPUT_ROOT / "unique"
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_directory_is_named_after_the_utc_start_time(self):
        moment = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        directory = unique_run_directory(self.root, moment)
        self.assertEqual(directory.name, "20260102T030405Z")
        self.assertTrue(directory.is_dir())

    def test_a_second_run_in_the_same_second_gets_a_new_directory(self):
        moment = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        first = unique_run_directory(self.root, moment)
        second = unique_run_directory(self.root, moment)
        third = unique_run_directory(self.root, moment)
        self.assertEqual([first.name, second.name, third.name], ["20260102T030405Z", "20260102T030405Z-1", "20260102T030405Z-2"])

    def test_label_distinguishes_the_phase_in_the_directory_name(self):
        moment = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        first = unique_run_directory(self.root, moment, label="invalid")
        second = unique_run_directory(self.root, moment, label="invalid")
        self.assertEqual([first.name, second.name], ["20260102T030405Z-invalid", "20260102T030405Z-invalid-1"])

    def test_label_is_reduced_to_a_safe_token(self):
        moment = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        self.assertEqual(unique_run_directory(self.root, moment, label="Boundary Phase").name, "20260102T030405Z-boundary-phase")
        self.assertEqual(unique_run_directory(self.root, moment, label="///").name, "20260102T030405Z-run")

    def test_existing_directory_is_never_reused(self):
        moment = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        first = unique_run_directory(self.root, moment)
        (first / "marker.txt").write_text("keep me", encoding="utf-8")
        second = unique_run_directory(self.root, moment)
        self.assertNotEqual(first, second)
        self.assertEqual((first / "marker.txt").read_text(encoding="utf-8"), "keep me")


class SummaryTests(unittest.TestCase):
    def test_backend_codes_are_histogrammed_separately_from_http_statuses(self):
        summary = summarize(
            [outcome(code=0), outcome(code=1100, message="topk [0] is invalid"), outcome(code=1100)],
            {"collection": "demo", "phase": "invalid"},
        )
        self.assertEqual(summary["vdb_code_counts"], {"0": 1, "1100": 2})
        self.assertEqual(summary["http_status_counts"], {"200": 3})
        self.assertEqual(summary["first_message_per_code"], {"1100": "topk [0] is invalid"})

    def test_response_checks_and_skip_reasons_are_reported(self):
        summary = summarize(
            [outcome(code=0)],
            {
                "response_checks": 7,
                "check_skips": {"empty_response": 2, "unsuccessful_response": 1},
            },
        )
        self.assertEqual(summary["response_checks"], 7)
        self.assertEqual(
            summary["check_skips"],
            {"empty_response": 2, "unsuccessful_response": 1},
        )

    def test_coverage_counts_record_optional_query_dimensions(self):
        item = outcome(kind="hybrid")
        item["query"].update(
            {
                "filter": {"field": "price"},
                "group_by_fields": ["category"],
                "aggregations": ["count(*)"],
                "filter_template": {"p0": 1},
                "offset": 3,
                "search_params": {"radius": 1.0},
                "text_predicate": {"field": "text"},
                "search_aggregation": {"fields": ["category"]},
                "negative": "topk_zero",
                "selectivity": "small",
                "sub_requests": [{}],
                "extra_vectors": [[0.1]],
                "analyzer_texts": ["hello"],
            }
        )
        summary = summarize([item], {})
        self.assertEqual(
            summary["coverage_counts"],
            {
                "analyzer": 1,
                "expr_params": 1,
                "filtered": 1,
                "hybrid_subrequests": 1,
                "negative": 1,
                "nq_gt1": 1,
                "offset": 1,
                "query_aggregation": 1,
                "query_grouping": 1,
                "range": 1,
                "search_aggregation": 1,
                "selectivity": 1,
                "text_predicate": 1,
            },
        )

    def test_unsent_outcomes_are_recorded_as_not_sent(self):
        summary = summarize([outcome(status=None), outcome(code=0)], {})
        self.assertEqual(summary["sent"], 1)
        self.assertEqual(summary["http_status_counts"]["not_sent"], 1)
        # An unsent request has no backend code, so it must not invent one in the histogram.
        self.assertEqual(summary["vdb_code_counts"], {"0": 1})

    def test_transport_errors_and_retention_are_counted(self):
        broken = outcome(status=None)
        broken["result"] = {"status": None, "elapsed_ms": 1.0, "response_bytes": 0, "error": "refused", "vdb_code": None}
        summary = summarize([broken, outcome(retained=True)], {})
        self.assertEqual(summary["transport_errors"], 1)
        self.assertEqual(summary["retained_by_novelty"], 1)

    def test_latency_summary_is_omitted_when_nothing_was_sent(self):
        summary = summarize([outcome(status=None)], {})
        self.assertIsNone(summary["latency_ms"]["mean"])

    def test_known_issues_are_counted_apart_from_failures(self):
        known = outcome(code=1805, message="type of primary key(id) is not supported")
        known["known_issue"] = "hybrid_empty_result_1805"
        summary = summarize([known], {})
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["known_issues"], 1)
        self.assertEqual(summary["known_issue_counts"], {"hybrid_empty_result_1805": 1})
        # Without the tag the same response is a normal unexpected rejection.
        self.assertTrue(is_failure({"result": known["result"], "bug_class": "unexpected_rejection"}))

    def test_expected_rejections_are_counted_apart_from_failures(self):
        degenerate = outcome(kind="query", code=1100, message="empty expression should be used with limit")
        degenerate["expected_rejection"] = "unbounded_scalar_query_without_predicate"
        summary = summarize([degenerate, outcome(code=0)], {})
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["expected_rejections"], 1)
        self.assertEqual(
            summary["expected_rejection_counts"],
            {"unbounded_scalar_query_without_predicate": 1},
        )
        # The refusal is still in the code histogram: the run did observe it.
        self.assertEqual(summary["vdb_code_counts"], {"0": 1, "1100": 1})

    def test_the_row_count_provenance_travels_with_the_summary(self):
        context = {"row_count": 1200, "row_count_reported": 2400, "row_count_source": "count(*)"}
        summary = summarize([outcome(code=0)], context)
        self.assertEqual(summary["row_count"], 1200)
        self.assertEqual(summary["row_count_reported"], 2400)
        self.assertEqual(summary["row_count_source"], "count(*)")


class PersistRunTests(unittest.TestCase):
    def setUp(self):
        self.root = OUTPUT_ROOT / "persist"
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_full_mode_outcomes_and_summary_are_written_and_round_trip(self):
        outcomes = [outcome(code=0), outcome(code=1801, message="cannot find a vector field")]
        location = persist_run(self.root, outcomes, {"collection": "demo", "phase": "invalid", "seed": 7}, errors_only=False)
        self.assertFalse(location.errors_only)
        self.assertEqual(location.records.name, OUTCOMES_FILE)
        self.assertEqual(json.loads(location.records.read_text(encoding="utf-8")), outcomes)
        summary = json.loads(location.summary.read_text(encoding="utf-8"))
        self.assertEqual(summary["collection"], "demo")
        self.assertEqual(summary["seed"], 7)
        self.assertEqual(summary["vdb_code_counts"], {"0": 1, "1801": 1})
        self.assertEqual(summary["archived"], 2)
        self.assertIsNotNone(summary["started_utc"])

    def test_each_run_lands_in_its_own_directory(self):
        first = persist_run(self.root, [outcome()], {"collection": "demo"}, errors_only=False)
        second = persist_run(self.root, [outcome(), outcome()], {"collection": "demo"}, errors_only=False)
        self.assertNotEqual(first.directory, second.directory)
        self.assertTrue(first.records.is_file())
        self.assertTrue(second.records.is_file())
        self.assertEqual(len(json.loads(second.records.read_text(encoding="utf-8"))), 2)

    def test_index_lists_every_run_in_order(self):
        for phase in ("valid", "boundary", "invalid"):
            persist_run(self.root, [outcome(code=1100)], {"collection": "demo", "phase": phase})
        index = (self.root / INDEX_FILE).read_text(encoding="utf-8")
        self.assertEqual(index.count("1100x1"), 3)
        self.assertLess(index.index("valid"), index.index("boundary"))
        self.assertLess(index.index("boundary"), index.index("invalid"))

    def test_empty_run_in_full_mode_holds_both_files(self):
        location = persist_run(self.root, [], {"collection": "demo"}, errors_only=False)
        self.assertEqual(sorted(path.name for path in location.directory.iterdir()), [OUTCOMES_FILE, SUMMARY_FILE])


class ErrorsOnlyTests(unittest.TestCase):
    """The default archive keeps failures only; the summary still describes the whole run."""

    def setUp(self):
        self.root = OUTPUT_ROOT / "errors-only"
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_successful_queries_are_not_written_out(self):
        outcomes = [outcome(code=0), outcome(code=0), outcome(code=1100, message="topk [0] is invalid")]
        location = persist_run(self.root, outcomes, {"collection": "demo", "phase": "invalid"})
        self.assertTrue(location.errors_only)
        self.assertEqual(location.records.name, FAILURES_FILE)
        archived = json.loads(location.records.read_text(encoding="utf-8"))
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0]["result"]["vdb_code"], 1100)

    def test_summary_still_describes_every_query(self):
        outcomes = [outcome(code=0), outcome(code=0), outcome(code=1100), outcome(code=1100)]
        location = persist_run(self.root, outcomes, {"collection": "demo", "phase": "invalid"})
        summary = json.loads(location.summary.read_text(encoding="utf-8"))
        self.assertEqual(summary["count"], 4)
        self.assertEqual(summary["failed"], 2)
        self.assertEqual(summary["archived"], 2)
        self.assertEqual(summary["vdb_code_counts"], {"0": 2, "1100": 2})
        self.assertTrue(summary["errors_only"])

    def test_a_clean_run_writes_the_summary_and_no_failure_file(self):
        location = persist_run(self.root, [outcome(code=0), outcome(code=0)], {"collection": "demo", "phase": "valid"})
        self.assertIsNone(location.records)
        self.assertEqual(sorted(path.name for path in location.directory.iterdir()), [SUMMARY_FILE])
        summary = json.loads(location.summary.read_text(encoding="utf-8"))
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["archived"], 0)

    def test_index_keeps_every_run_reachable_including_clean_ones(self):
        persist_run(self.root, [outcome(code=0)], {"collection": "demo", "phase": "valid"})
        persist_run(self.root, [outcome(code=1100)], {"collection": "demo", "phase": "invalid"})
        index = (self.root / INDEX_FILE).read_text(encoding="utf-8")
        # The clean run has no failure file, so the table must link its summary instead.
        self.assertIn(f"/{SUMMARY_FILE})", index)
        self.assertIn(f"/{FAILURES_FILE})", index)
        self.assertIn("| 1 | 0 | 0 |", index)

    def test_errors_only_is_controlled_by_the_argument_not_the_context(self):
        # The context is descriptive metadata; the mode comes from the caller's argument, which
        # is what the CLI passes down from --errors-only / --no-errors-only.
        location = persist_run(self.root, [outcome(code=0)], {"collection": "demo", "errors_only": False})
        self.assertTrue(location.errors_only)
        self.assertIsNone(location.records)
        recorded = persist_run(self.root, [outcome(code=0)], {"collection": "demo", "errors_only": True}, errors_only=False)
        self.assertFalse(recorded.errors_only)
        self.assertEqual(recorded.records.name, OUTCOMES_FILE)

    def test_an_expected_rejection_is_not_archived(self):
        degenerate = outcome(kind="query", code=1100, message="empty expression should be used with limit")
        degenerate["expected_rejection"] = "unbounded_scalar_query_without_predicate"
        location = persist_run(self.root, [degenerate, outcome(code=1100)], {"collection": "demo", "phase": "random"})
        archived = json.loads(location.records.read_text(encoding="utf-8"))
        self.assertEqual(len(archived), 1)
        self.assertNotIn("expected_rejection", archived[0])


class FailurePredicateTests(unittest.TestCase):
    def test_success_is_not_a_failure(self):
        self.assertFalse(is_failure(outcome(code=0, status=200)))

    def test_backend_rejection_is_a_failure(self):
        self.assertTrue(is_failure(outcome(code=1100)))

    def test_transport_error_is_a_failure(self):
        broken = outcome(status=None)
        broken["result"] = {"status": None, "elapsed_ms": 1.0, "response_bytes": 0, "error": "refused", "vdb_code": None}
        self.assertTrue(is_failure(broken))

    def test_http_error_status_is_a_failure_even_without_a_json_code(self):
        self.assertTrue(is_failure(outcome(code=None, status=502)))

    def test_adapter_error_is_a_failure(self):
        refused = outcome(status=None)
        refused["adapter_error"] = {"type": "AdapterError", "message": "nope"}
        self.assertTrue(is_failure(refused))

    def test_unsent_query_without_an_adapter_error_is_not_a_failure(self):
        self.assertFalse(is_failure(outcome(status=None)))

    def test_an_expected_rejection_is_not_a_failure(self):
        degenerate = outcome(kind="query", code=1100)
        degenerate["expected_rejection"] = "unbounded_scalar_query_without_predicate"
        self.assertFalse(is_failure(degenerate))

    def test_an_expected_rejection_does_not_excuse_a_transport_error(self):
        broken = outcome(kind="query", code=1100)
        broken["result"]["error"] = "connection refused"
        broken["expected_rejection"] = "unbounded_scalar_query_without_predicate"
        self.assertTrue(is_failure(broken))

    def test_an_expected_rejection_does_not_excuse_an_adapter_error(self):
        refused = outcome(kind="query", code=1100)
        refused["adapter_error"] = {"type": "AdapterError", "message": "nope"}
        refused["expected_rejection"] = "unbounded_scalar_query_without_predicate"
        self.assertTrue(is_failure(refused))


class CliOutputDirTests(unittest.TestCase):
    def setUp(self):
        self.root = OUTPUT_ROOT / "cli"
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_errors_only_is_the_default_so_a_clean_dry_run_writes_only_a_summary(self):
        exit_code, payload, _ = run_cli_json(["--count", "3", "--seed", "7", "--output-dir", str(self.root)])
        self.assertIsNone(exit_code)
        self.assertEqual(len(payload), 3)
        runs = [path for path in self.root.iterdir() if path.is_dir()]
        self.assertEqual(len(runs), 1)
        self.assertEqual(sorted(path.name for path in runs[0].iterdir()), [SUMMARY_FILE])
        summary = json.loads((runs[0] / SUMMARY_FILE).read_text(encoding="utf-8"))
        self.assertEqual(summary["count"], 3)
        self.assertEqual(summary["failed"], 0)

    def test_no_errors_only_archives_every_outcome(self):
        exit_code, payload, _ = run_cli_json(["--count", "3", "--seed", "7", "--no-errors-only", "--output-dir", str(self.root)])
        self.assertIsNone(exit_code)
        run = next(path for path in self.root.iterdir() if path.is_dir())
        archived = json.loads((run / OUTCOMES_FILE).read_text(encoding="utf-8"))
        self.assertEqual(archived, payload)

    def test_quiet_suppresses_the_stdout_outcome_list(self):
        exit_code, payload, _ = run_cli_json(
            ["--count", "3", "--seed", "7", "--quiet", "--output-dir", str(self.root)]
        )
        self.assertIsNone(exit_code)
        self.assertIsNone(payload)

    def test_two_runs_produce_two_directories(self):
        run_cli_json(["--count", "2", "--seed", "7", "--output-dir", str(self.root)])
        run_cli_json(["--count", "2", "--seed", "7", "--output-dir", str(self.root)])
        runs = [path for path in self.root.iterdir() if path.is_dir()]
        self.assertEqual(len(runs), 2)
        self.assertTrue((self.root / INDEX_FILE).is_file())

    def test_archived_summary_records_the_run_context(self):
        run_cli_json(
            ["--vdb", "milvus", "--count", "2", "--seed", "9", "--phase", "invalid", "--output-dir", str(self.root)]
        )
        run = next(path for path in self.root.iterdir() if path.is_dir())
        summary = json.loads((run / SUMMARY_FILE).read_text(encoding="utf-8"))
        self.assertEqual(summary["phase"], "invalid")
        self.assertEqual(summary["seed"], 9)
        self.assertEqual(summary["vdb"], "milvus")
        self.assertEqual(summary["sent"], 0)
        self.assertIsNone(summary["target"])
        self.assertEqual(summary["reversed_range_rate"], 0.0)
        self.assertTrue(run.name.endswith("-invalid"))

    def test_archived_summary_records_a_non_default_reversed_range_rate(self):
        # The setting explains why a random run reports rejected range pairs, so it travels with
        # the archive instead of living only in the command that was typed.
        run_cli_json(
            [
                "--phase", "random", "--count", "2", "--seed", "9",
                "--reversed-range-rate", "0.5", "--output-dir", str(self.root),
            ]
        )
        run = next(path for path in self.root.iterdir() if path.is_dir())
        summary = json.loads((run / SUMMARY_FILE).read_text(encoding="utf-8"))
        self.assertEqual(summary["reversed_range_rate"], 0.5)

    def test_without_output_dir_nothing_is_written(self):
        run_cli_json(["--count", "2"])
        self.assertFalse(self.root.exists())


class FailureArchivingTests(unittest.TestCase):
    """Failures must reach disk, not just the console."""

    def setUp(self):
        self.root = OUTPUT_ROOT / "failures"
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_serialization_failure_is_archived_and_counted(self):
        from support import StubExecutor, make_state

        from vdbsmith.adapters import ADAPTERS
        from vdbsmith.adapters.base import AdapterError
        from vdbsmith.engine import FuzzEngine
        from vdbsmith.generator import QueryGenerator
        from vdbsmith.models import Phase

        class FailingAdapter(ADAPTERS["milvus"]):
            def serialize(self, query):
                raise AdapterError("cannot express this query")

        engine = FuzzEngine(QueryGenerator(make_state(), 3), FailingAdapter(), StubExecutor())
        stages = engine.run(2, Phase.VALID)
        location = persist_run(self.root, stages, {"collection": "demo", "phase": "valid"})
        summary = json.loads(location.summary.read_text(encoding="utf-8"))
        self.assertEqual(summary["serialization_errors"], 2)
        self.assertEqual(summary["adapter_error_counts"], {"AdapterError": 2})
        self.assertEqual(summary["sent"], 0)
        self.assertEqual(summary["http_status_counts"], {"not_serialized": 2})
        self.assertEqual(summary["vdb_code_counts"], {})
        # Errors-only is the default, and every query here failed, so both are archived.
        self.assertEqual(summary["failed"], 2)
        self.assertEqual(len(json.loads(location.records.read_text(encoding="utf-8"))), 2)

    def test_interrupt_still_archives_the_outcomes_produced_so_far(self):
        from unittest.mock import patch

        from support import run_cli

        from vdbsmith.engine import FuzzEngine
        from vdbsmith.models import Phase

        def fake_run(self, count, phase=Phase.VALID, external_edges=None):
            # A partial run: the query that was in flight when the interrupt arrived.
            self.outcomes = [{
                "query": {"kind": "vector"},
                "request": None,
                "result": None,
                "adapter_error": {"type": "AdapterError", "message": "interrupted"},
                "new_coverage_or_feature": False,
            }]
            raise KeyboardInterrupt

        with patch.object(FuzzEngine, "run", fake_run):
            with self.assertRaises(KeyboardInterrupt):
                run_cli(["--count", "5", "--output-dir", str(self.root)])

        runs = [path for path in self.root.iterdir() if path.is_dir()]
        self.assertEqual(len(runs), 1)
        archived = json.loads((runs[0] / FAILURES_FILE).read_text(encoding="utf-8"))
        self.assertEqual(len(archived), 1)
        summary = json.loads((runs[0] / SUMMARY_FILE).read_text(encoding="utf-8"))
        self.assertEqual(summary["count"], 1)
        self.assertEqual(summary["archived"], 1)


class JsonArgumentTests(unittest.TestCase):
    def test_malformed_scalar_fields_is_a_usage_error_not_a_traceback(self):
        from support import run_cli

        exit_code, _, stderr = run_cli(["--count", "1", "--scalar-fields", "{year:int}"])
        self.assertEqual(exit_code, 2)
        self.assertIn("--scalar-fields", stderr)
        self.assertIn("--config", stderr)

    def test_valid_scalar_fields_still_work(self):
        from support import run_cli_json

        exit_code, payload, _ = run_cli_json(["--count", "2", "--seed", "7", "--scalar-fields", '{"year": "int"}'])
        self.assertIsNone(exit_code)
        self.assertEqual(len(payload), 2)


class IndexFallbackTests(unittest.TestCase):
    def setUp(self):
        self.root = OUTPUT_ROOT / "index-fallback"
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_index_reports_transport_outcomes_when_nothing_reached_the_backend(self):
        # Nothing was sent at all, so there is no backend code to report and the index falls
        # back to the HTTP histogram.
        persist_run(self.root, [outcome(status=None)], {"collection": "demo", "phase": "valid"})
        index = (self.root / INDEX_FILE).read_text(encoding="utf-8")
        self.assertIn("not_sentx1", index)

    def test_index_reports_a_transport_error_status_when_a_request_was_attempted(self):
        # A refused connection does produce a result record, so "sent" counts it and the
        # vdb_code histogram (which excludes unsent queries) is the empty one.
        refused = outcome(status=None)
        refused["result"] = {"status": None, "elapsed_ms": 2.0, "response_bytes": 0, "error": "refused", "vdb_code": None}
        location = persist_run(self.root, [refused], {"collection": "demo", "phase": "valid"})
        summary = json.loads(location.summary.read_text(encoding="utf-8"))
        self.assertEqual(summary["sent"], 1)
        self.assertEqual(summary["transport_errors"], 1)
        self.assertEqual(summary["vdb_code_counts"], {"none": 1})
        self.assertEqual(summary["http_status_counts"], {"None": 1})


class OracleAccountingTests(unittest.TestCase):
    """An answer that is wrong but confident is the one thing a status code cannot show."""

    def outcome(self, violations: list[dict] | None = None, checked: list[str] | None = None) -> dict:
        outcome = {
            "query": {"kind": "vector", "limit": 5},
            "request": {"method": "POST", "path": "/search", "headers": {}, "body": {}},
            "result": {
                "status": 200,
                "elapsed_ms": 1.0,
                "response_bytes": 10,
                "error": None,
                "body": '{"code":0}',
                "vdb_code": 0,
                "vdb_message": None,
            },
            "adapter_error": None,
            "new_coverage_or_feature": True,
        }
        if violations is not None or checked is not None:
            outcome["oracle"] = {"checked": checked or ["response"], "violations": violations or []}
        return outcome

    def test_a_violation_is_a_failure_even_though_the_backend_answered_successfully(self):
        clean = self.outcome()
        self.assertFalse(is_failure(clean))
        violated = self.outcome([{"kind": "ordering", "detail": "not sorted"}])
        self.assertTrue(is_failure(violated))

    def test_checks_and_violations_are_summarised_by_kind(self):
        outcomes = [
            self.outcome(),
            self.outcome([{"kind": "ordering", "detail": "a"}]),
            self.outcome([{"kind": "ordering", "detail": "b"}, {"kind": "prefix", "detail": "c"}]),
        ]
        summary = summarize(outcomes, {})
        # Only the two outcomes that carry a report were checked; the first was never inspected.
        self.assertEqual(summary["oracle_checks"], 2)
        self.assertEqual(summary["oracle_violations"], 3)
        self.assertEqual(summary["violation_counts"], {"ordering": 2, "prefix": 1})
        self.assertEqual(summary["failed"], 2)

    def test_a_run_without_an_oracle_reports_zeros(self):
        summary = summarize([self.outcome()], {})
        self.assertEqual(summary["oracle_checks"], 0)
        self.assertEqual(summary["oracle_violations"], 0)
        self.assertEqual(summary["violation_counts"], {})

    def test_a_violating_outcome_is_archived_in_errors_only_mode(self):
        root = OUTPUT_ROOT / "oracle-violation"
        self.addCleanup(shutil.rmtree, root, True)
        outcome = self.outcome([{"kind": "prefix", "detail": "not a prefix"}])
        location = persist_run(root, [outcome], {}, errors_only=True)
        self.assertIsNotNone(location.records)
        archived = json.loads(location.records.read_text(encoding="utf-8"))
        self.assertEqual(archived[0]["oracle"]["violations"][0]["kind"], "prefix")


if __name__ == "__main__":
    unittest.main()
