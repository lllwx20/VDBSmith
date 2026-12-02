"""Generation/execution loop with corpus retention on novelty.

Failures are data, not exceptions. A fuzzer that aborts on the first bad query loses every
outcome it already produced, so an adapter that refuses to serialize a query -- an unsupported
combination, a malformed field -- is recorded as a failed outcome and the loop continues. The
generated query is retained either way, because the target *did* receive nothing and the
serialization rejection is itself a signal worth keeping.

Three layers decide what happens to an outcome:

* **Retention.** Only outcomes that succeeded enter the mutation corpus (see
  :meth:`~vdbsmith.feedback.SeedCorpus.consider`), so the run does not spend its budget
  re-deriving shapes the backend already turned down.
* **Scheduling.** :class:`~vdbsmith.feedback.DimensionScheduler` decays optional axes that stop
  producing new signals, which the generator honours while drawing.
* **Checking.** :mod:`vdbsmith.oracles` compares each response against the query that produced
  it, and -- for a bounded share of queries -- against a companion request that differs in exactly
  one axis. A violated invariant turns an otherwise successful outcome into a failure that gets
  archived, which is the only way a wrong-but-confident answer becomes visible.
"""

from __future__ import annotations

import json
import random
import time
import re
from collections import Counter
from dataclasses import replace
from typing import Any

from .adapters.base import Adapter, AdapterError
from .executor import HttpExecutor
from .expressions import constant_truth
from .feedback import (
    CoverageSignal,
    DimensionScheduler,
    SeedCorpus,
    query_features,
    used_dimensions,
)
from .generator import QueryGenerator
from .models import OpKind, Phase, QueryKind, QuerySpec, RawFilter
from .oracles import (
    CHECK_FACET_REPEAT,
    CHECK_FACET_TOTAL,
    CHECK_FACET_BUCKET,
    CHECK_FILTER_EQUIVALENCE,
    CHECK_FTS_TEXT_MATCH,
    CHECK_FTS_WINDOW,
    CHECK_SEARCH_QUERY,
    CHECK_FILTER_RECALL,
    Observation,
    Violation,
    aggregation_companion_for,
    aggregation_replay_applies,
    analyzer_companions_for,
    check_aggregation_matches_query,
    check_analyzer_equivalence,
    check_group_window,
    check_grouping,
    check_hybrid,
    check_offset_window,
    check_prefix,
    check_query_window,
    check_response,
    check_search_query_subset,
    check_filter_recall,
    check_fts_text_match,
    check_filter_equivalence,
    check_facet_repeatability,
    check_facet_total_count,
    check_facet_bucket_counts,
    check_template_equivalence,
    companion_for,
    fts_companion_for,
    fts_text_companion_for,
    filter_equivalence_companion_for,
    grouped_companion_for,
    hybrid_companions_for,
    query_filter_companion_for,
    query_group_companion_for,
)
from .runlog import is_failure

#: Reason tag for a refusal that follows from the request the generator built, not from the
#: backend: a scalar query asking for every row without a predicate that selects anything.
EXPECTED_REJECTION_UNBOUNDED_SCAN = "unbounded_scalar_query_without_predicate"
#: Reason tag for the measured server behaviour of computing ``avg`` over an empty result set:
#: Milvus answers ``1100 division by zero`` while ``count`` reports 0 and ``sum``/``min``/``max``
#: report null. The user ruled this a server behaviour rather than a defect (2026-10-25), so it is
#: attributed instead of counted as a finding.
EXPECTED_REJECTION_EMPTY_AVG = "empty_result_avg_division_by_zero"

#: Known issues already tracked upstream and fixed on newer builds. They remain useful as
#: regression signals on this build, but are reported separately instead of inflating ``failed``.
KNOWN_ISSUE_HYBRID_EMPTY_1805 = "hybrid_empty_result_1805"
KNOWN_ISSUE_QUERY_NEGATIVE_LIMIT = "query_negative_limit_accepted"
#: The gRPC rate limiter refused a management call. That is deployment throttling, not a
#: defect in the operation: it is counted apart so a burst does not read as a finding.
KNOWN_ISSUE_RATE_LIMITED_1807 = "management_rate_limited_1807"
#: A refresh load issued before the collection finished loading; the backend refuses it
#: correctly, so it is a timing artifact of the stream rather than a finding.
KNOWN_ISSUE_REFRESH_BEFORE_LOADED = "refresh_load_not_ready_101"
#: A create-index call for a field the backend already indexed. The intent (the field has an
#: index) already holds, so it is a redundant request rather than a refusal.
KNOWN_ISSUE_INDEX_ALREADY_1100 = "index_already_exists_1100"


#: Pause after a throttled management call: doubling from 0.5 s, capped at 4 s, reset on the
#: first accepted call. The limiter rejects bursts, so the useful response is to slow the stream
#: down rather than to retry immediately or to count the refusal as a finding.
LIFECYCLE_BACKOFF_START = 0.5
LIFECYCLE_BACKOFF_CAP = 4.0


def next_lifecycle_pause(current: float, code: Any) -> float:
    """The pause a management stream should take next, given the last response code."""
    if code in (1807, "1807"):
        return min(max(LIFECYCLE_BACKOFF_START, current * 2), LIFECYCLE_BACKOFF_CAP)
    return 0.0


def known_issue(query: QuerySpec, result) -> str | None:
    """A known upstream issue this response demonstrates, or ``None``.

    These are not claims that the behavior is correct: they are shapes whose fix already exists
    upstream and whose continued presence on a stale build is counted apart from new findings.
    """
    if result is None:
        return None
    code = getattr(result, "vdb_code", None)
    message = (getattr(result, "vdb_message", None) or "").lower()
    if (
        query.kind is QueryKind.HYBRID
        and str(code) == "1805"
        and "type of primary key" in message
    ):
        return KNOWN_ISSUE_HYBRID_EMPTY_1805
    if code in (1807, "1807") and "limiter" in message:
        return KNOWN_ISSUE_RATE_LIMITED_1807
    if (
        query.kind is QueryKind.QUERY
        and query.negative == "topk_negative"
        and query.limit < 0
        and code in (0, "0")
    ):
        return KNOWN_ISSUE_QUERY_NEGATIVE_LIMIT
    return None


def _averages(query: QuerySpec) -> bool:
    """Whether any of this query's aggregation expressions is an ``avg``."""
    return any(
        re.match(r"^\s*avg\s*\(", expression, re.IGNORECASE)
        for expression in query.aggregations
        if isinstance(expression, str)
    )


def _empty_avg_rejection(query: QuerySpec, code: Any, message: str | None) -> bool:
    """Whether this refusal is the measured ``avg``-over-empty-set behaviour.

    The gate is deliberately narrow: the query must be the scalar-query family, the refusal must
    be the measured parameter-invalid division, and the message must name the division. The
    generator's ungrouped ``avg`` shape is only drawn with ``limit = 0``; grouped aggregations
    need a positive group limit and hit the same empty-set division, so those are attributed too.
    Anything else -- including a division error on a ``sum``-only query -- stays a failure.
    """
    if query.kind is not QueryKind.QUERY:
        return False
    if query.limit != 0 and not query.group_by_fields:
        return False
    if str(code) != "1100" or not _averages(query):
        return False
    return "division by zero" in (message or "").lower()


def expected_rejection(query: QuerySpec, result) -> str | None:
    """Why a backend may refuse this request without the refusal being a defect, or ``None``.

    Two measured behaviours are attributed here, both properties of the request rather than
    backend defects:

    * a scalar query with ``limit = 0`` whose predicate is absent -- or constant, and therefore
      equivalent to absent -- degenerates into an unbounded scan, and Milvus refuses exactly that
      shape ("empty expression should be used with limit");
    * the same family grouping with ``avg`` over no rows answers ``1100 division by zero`` while
      ``count`` is 0 and the other aggregates are null (measured, and ruled a server behaviour).

    Only a rejection is attributed this way; a transport failure, an adapter error or an oracle
    violation still counts, and a request with a real predicate keeps its rejections on the record.
    """
    if result is None:
        return None
    code = getattr(result, "vdb_code", None)
    status = getattr(result, "status", None)
    message = getattr(result, "vdb_message", None) or ""
    if query.negative is not None:
        # A negative probe is a query whose request is deliberately one step away from valid.
        # A case may declare a body code (Milvus), an HTTP status (Qdrant), a message substring,
        # or a combination. Any other refusal stays a finding; a 5xx is never excused.
        if isinstance(status, int) and status >= 500:
            return None
        expected_codes = {str(expected) for expected in query.expected_codes}
        expected_statuses = set(query.expected_status or ())
        expected_message = (query.expected_message or "").lower()
        if not expected_codes and not expected_statuses:
            return None
        code_ok = not expected_codes or str(code) in expected_codes
        status_ok = not expected_statuses or status in expected_statuses
        message_ok = not expected_message or expected_message in message.lower()
        if code_ok and status_ok and message_ok:
            return f"negative:{query.negative}"
        return None

    if (
        query.kind is QueryKind.LIFECYCLE
        and query.op == OpKind.REFRESH_LOAD.value
        and code in (101, "101")
    ):
        # A refresh issued while the load is still settling is refused with "collection not
        # fully loaded". That is the backend answering the question correctly, not a defect:
        # the request asked before the state it required existed.
        return KNOWN_ISSUE_REFRESH_BEFORE_LOADED
    if (
        query.kind is QueryKind.LIFECYCLE
        and query.op == OpKind.CREATE_INDEX.value
        and code in (1100, "1100")
        and "at most one distinct index" in message
    ):
        return KNOWN_ISSUE_INDEX_ALREADY_1100
    if code in (None, 0, "0"):
        return None
    if query.kind is not QueryKind.QUERY:
        return None
    if _empty_avg_rejection(query, getattr(result, "vdb_code", None), getattr(result, "vdb_message", None)):
        return EXPECTED_REJECTION_EMPTY_AVG
    if query.limit != 0:
        return None
    if query.text_predicate is not None:
        # The wire predicate is not empty even though the scalar tree is; this is not an
        # unbounded scan.
        return None
    if query.filter is not None and constant_truth(query.filter) is not True:
        return None
    return EXPECTED_REJECTION_UNBOUNDED_SCAN


def classify_bug(query: QuerySpec, result, adapter_error: dict | None, oracle: dict | None, expected: str | None) -> str | None:
    """The bug class of one outcome, or ``None`` for an ordinary success/expected refusal.

    ``expected`` is the reason from :func:`expected_rejection`; a negative probe that produced a
    code outside its measured set falls through to ``unexpected_error``, and a negative probe that
    produced ``code 0`` becomes ``unexpected_acceptance``. A valid query that the backend refuses
    is ``unexpected_rejection``; a 5xx or an unparseable body is its own class.
    """
    if adapter_error is not None:
        return "serialization"
    if result is None:
        # A dry run (no executor) or a skipped send is not a backend finding; an adapter that
        # could not build the request is caught above.
        return None
    if getattr(result, "error", None):
        return "transport"
    if expected is not None:
        return "expected_negative" if query.negative is not None else "expected_rejection"
    violations = bool(oracle and oracle.get("violations"))
    if violations:
        return "wrong_result"
    code = getattr(result, "vdb_code", None)
    status = getattr(result, "status", None)
    if isinstance(status, int) and status >= 500:
        return "server_error"
    if query.negative is not None:
        if code in (None, 0, "0"):
            return "unexpected_acceptance"
        return "unexpected_error"
    if code not in (None, 0, "0"):
        return "unexpected_rejection"
    if code is None and (getattr(result, "body", "") or "").strip():
        # A 200 whose body cannot be parsed as a status object is a protocol finding; an empty
        # body from a test stub is not (the executor reports the same shape for "nothing to read").
        return "unparseable_response"
    return None


class FuzzEngine:
    def __init__(
        self,
        generator: QueryGenerator,
        adapter: Adapter,
        executor: HttpExecutor | None = None,
        oracle_rate: float = 0.1,
        lifecycle_settle: float = 0.0,
        scheduling_seed: int = 0,
        scheduling_enabled: bool = True,
        report_known_issues: bool = False,
    ):
        if not 0.0 <= oracle_rate <= 1.0:
            raise ValueError(f"oracle_rate must be within [0, 1], got {oracle_rate}")
        if lifecycle_settle < 0:
            raise ValueError(f"lifecycle_settle must be non-negative, got {lifecycle_settle}")
        self.generator = generator
        self.adapter = adapter
        # One object describes the backend's query surface; the generator, the scheduler and the
        # oracle all read it from here instead of each knowing a backend by name. The generator
        # takes every capability from it, so only the schema-dependent narrowing happens here.
        self.vocabulary = adapter.vocabulary
        self.generator.vocabulary = self.vocabulary
        self.generator.supported_kinds = tuple(
            kind
            for kind in self.vocabulary.supported_kinds
            # A filtered search and a scalar query both need something to filter on.
            if kind not in (QueryKind.FILTERED_VECTOR, QueryKind.QUERY)
            or bool(generator.state.scalar_fields)
            # A hybrid request needs the endpoint declared and at least two searchable vector
            # sources (vector fields plus text-data fields), or the generator could never draw one.
            if kind is not QueryKind.HYBRID
            or (
                self.vocabulary.hybrid_search is not None
                and len(generator.state.vector_fields) + len(generator.state.text_vector_fields) >= 2
            )
            # A faceted search needs the aggregation declaration and scalar keys to bucket by;
            # without either the generator has no plan it could draw.
            if kind is not QueryKind.SEARCH_AGG
            or (
                self.vocabulary.search_aggregation is not None
                and bool(generator.state.scalar_fields)
            )
            # A direct facet needs the endpoint declaration and at least one profiled/scalar,
            # array, UUID or nested-JSON key with a type the endpoint accepts.
            if kind is not QueryKind.FACET
            or (
                self.vocabulary.facet is not None
                and any(
                    self.vocabulary.facet.allows_field(field_type)
                    for field_type in {
                        **generator.state.scalar_fields,
                        **generator.state.array_fields,
                        **{name: "string" for name in generator.state.uuid_fields},
                        **generator.state.json_paths,
                        **generator.state.object_array_paths,
                    }.values()
                )
            )
            # An analyzer request needs the endpoint; the field selector is optional (an inline
            # analyzer config works without any analysed field).
            if kind is not QueryKind.ANALYZER or self.vocabulary.analyzer is not None
            # A full-text search needs the BM25 spec and at least one analysed text source.
            if kind is not QueryKind.FTS
            or (
                self.vocabulary.full_text_search is not None
                and bool(generator.state.text_sources or generator.state.text_profiles)
            )
        )
        self.generator.supports_filter = self.vocabulary.supports_filter
        self.generator.supports_batch = self.vocabulary.supports_batch
        self.generator.filter_features = self.vocabulary.filter_features
        self.executor = executor
        self.corpus = SeedCorpus()
        self.report_known_issues = report_known_issues
        self.scheduler = DimensionScheduler()
        #: When false, the dimension scheduler never decays an axis: every family keeps its
        #: configured share for the whole run. Useful for a single-family run, where the decay
        #: would otherwise shrink that family after it stops producing new feature signatures.
        self.scheduling_enabled = scheduling_enabled
        #: Share of eligible queries that also get a companion request for the cross-response
        #: checks. Zero disables the companion traffic (the per-response checks still run).
        self.oracle_rate = oracle_rate
        #: Seconds to wait after a deletion so the level-zero trigger can run in-window.
        self.lifecycle_settle = float(lifecycle_settle)
        self.delete_checks = 0
        self.stats_checks = 0
        self.stats_mismatch = 0
        self.partition_checks = 0
        self.partition_leaks = 0
        self.delete_leaks = 0
        # Scheduling draws from its own RNG: taking them from the generator's stream would change
        # every generated query, and the generated stream is a compatibility contract.
        self.scheduling_random = random.Random(scheduling_seed)
        self._generated = 0
        # Appended as the loop produces outcomes, so a run that stops early -- Ctrl-C, or an
        # executor raising outside its own error handling -- can still be archived.
        self.outcomes: list[dict] = []
        #: How many successful, non-empty responses actually reached ``check_response``. The
        #: archive only keeps reports that have a companion or a violation, so this is the number
        #: that tells a clean run apart from a run whose checks never ran.
        self.response_checks = 0
        #: Why a response did not reach the oracle path (negative probe, backend error, empty page).
        self.check_skips: Counter[str] = Counter()
        self._lifecycle_pause: float = 0.0
        self._compaction_state_unsupported: bool = False

    def run(self, count: int, phase: Phase = Phase.VALID, external_edges: dict[str, CoverageSignal] | None = None) -> list[dict]:
        outcomes = self.outcomes = []
        external_edges = external_edges or {}
        generated = iter(self.generator.generate(count, phase))
        for _ in range(count):
            if self.corpus.seeds and self.generator.random.random() < 0.5:
                parent = self.corpus.choose_weighted(self.scheduling_random)
                query = self.generator.mutate(parent.query, phase) if parent else next(generated)
            else:
                query = next(generated)
            self._generated += 1
            external = external_edges.get(query.query_id, CoverageSignal())
            features = query_features(query)
            signal = CoverageSignal(edges=external.edges, features=external.features | features.features)
            adapter_error: dict | None = None
            result = None
            oracle: dict | None = None
            try:
                request = self.adapter.serialize(query)
            except (AdapterError, ValueError, TypeError) as failure:
                # One query the adapter cannot express must not end the run: record it with the
                # other failures and keep going through the requested budget.
                adapter_error = {
                    "type": type(failure).__name__,
                    "message": str(failure),
                    "adapter": type(self.adapter).__name__,
                    "query_kind": query.kind.value,
                }
                request = None
                signal = CoverageSignal(edges=signal.edges, features=signal.features | {"adapter_error"})
            else:
                result = self.executor.execute(request) if self.executor else None
                if result is not None:
                    extra = {f"http:{result.status}", f"error:{bool(result.error)}"}
                    # A backend that reports its own code (Milvus answers 200 for rejected
                    # queries) otherwise contributes no failure signal at all: every outcome
                    # would collapse into the same "http:200" and "error:False" pair. The code
                    # and not the message is the feature, so distinct rejection reasons stay
                    # separate without making every unseen message novel.
                    code = getattr(result, "vdb_code", None)
                    if code is not None:
                        extra.add(f"vdb_code:{code}")
                    if getattr(result, "vdb_message", None):
                        extra.add("vdb_message:present")
                    signal = CoverageSignal(edges=signal.edges, features=signal.features | extra)
                    oracle = self._check(query, result)
                    if query.kind is QueryKind.LIFECYCLE:
                        # Feed the state machine: a refused management call has to roll its object
                        # back, and an index build is waited for so a later load is not drawn
                        # against an index that is still being created.
                        self.generator.confirm_lifecycle(bool(result.succeeded))
                        if (
                            query.op == OpKind.CREATE_INDEX.value
                            and not result.succeeded
                            and "at most one distinct index"
                            in str(getattr(result, "vdb_message", "")).lower()
                        ):
                            # The refusal says the field already has its index, so the state
                            # machine adopts that fact instead of asking again forever.
                            drawer = getattr(self.generator, "lifecycle_drawer", None)
                            if drawer is not None and query.collection in drawer.objects:
                                drawer.objects[query.collection]["indexed"] = True
                        self._settle_lifecycle(query, result)
                        # The gRPC limiter refuses bursts, so a throttled management call
                        # slows the stream down instead of being retried or counted.
                        self._lifecycle_pause = next_lifecycle_pause(
                            self._lifecycle_pause, getattr(result, "vdb_code", None)
                        )
                        if self._lifecycle_pause:
                            time.sleep(self._lifecycle_pause)
            if query.kind is QueryKind.LIFECYCLE and result is None:
                self.generator.confirm_lifecycle(False)
            expected = expected_rejection(query, result) if result is not None else None
            known = None if self.report_known_issues else known_issue(query, result)
            bug_class = classify_bug(query, result, adapter_error, oracle, expected)
            failed = self._failed(result, adapter_error, oracle, expected, bug_class, known)
            # An outcome that failed does not feed the corpus, and neither does an expected
            # rejection or a known-issue demo: they are reported, but they are still shapes the
            # backend turned down, so mutating them would concentrate the run there. A successful
            # outcome seeds the corpus, and either way the scheduler learns whether the axes this
            # query used paid off.
            retained = self.corpus.consider(
                query,
                signal,
                retainable=not failed and expected is None and known is None,
            )
            if self.scheduling_enabled:
                self.scheduler.observe(
                    used_dimensions(
                        query,
                        self.generator.state.search_params,
                        topk_max=self.vocabulary.topk_max,
                    ),
                    yielded=retained,
                )
                self.generator.weights = self.scheduler.weights()
            outcome = {
                "query": query.to_dict(),
                "request": request.to_dict() if request is not None else None,
                "result": result.__dict__ if result else None,
                "adapter_error": adapter_error,
                "new_coverage_or_feature": retained,
            }
            if oracle is not None:
                outcome["oracle"] = oracle
            if expected is not None:
                outcome["expected_rejection"] = expected
            if bug_class is not None:
                outcome["bug_class"] = bug_class
            if known is not None:
                outcome["known_issue"] = known
            outcomes.append(outcome)
        return outcomes

    @staticmethod
    def _failed(
        result,
        adapter_error: dict | None,
        oracle: dict | None,
        expected_rejection: str | None = None,
        bug_class: str | None = None,
        known_issue: str | None = None,
    ) -> bool:
        """Whether this outcome is a failure, by the same rule the archive uses.

        Kept in step with ``runlog.is_failure`` through the outcome shape it inspects, so the
        engine's retention decision and the run's reported failure count cannot disagree.
        """
        return is_failure(
            {
                "result": result.__dict__ if result is not None else None,
                "adapter_error": adapter_error,
                "oracle": oracle,
                "expected_rejection": expected_rejection,
                "bug_class": bug_class,
                "known_issue": known_issue,
            }
        )

    def teardown_lifecycle(self) -> dict[str, Any]:
        """Drop every collection the lifecycle stream still owns, and report the outcome.

        Cleaning up after the run is part of the method, not an afterthought: a leftover changes
        what the next run measures. The drops are issued exactly like any other management
        operation (same adapter, same executor), so a backend that refuses one is reported in the
        archive rather than silently leaving an object behind.
        """
        drawer = getattr(self.generator, "lifecycle_drawer", None)
        if drawer is None:
            return {}
        queries = drawer.teardown()
        if not queries:
            return {"attempted": 0, "dropped": 0, "failed": {}}
        if self.executor is None:
            return {"attempted": len(queries), "dropped": 0, "failed": {}, "skipped": "dry run"}
        dropped = 0
        failed: dict[str, Any] = {}
        for query in queries:
            try:
                result = self.executor.execute(self.adapter.serialize(query))
                ok = result.succeeded
                detail = result.vdb_code
                alias_names: list[str] = []
                if not ok and query.op == OpKind.DROP_COLLECTION.value:
                    # A leftover alias blocks the drop. The state machine is supposed to
                    # have removed it first; this is the last line of defence so a run
                    # never leaves a collection behind because of bookkeeping.
                    if "alias" in str(getattr(result, "vdb_message", "")).lower():
                        # The alias may hang off the collection's previous name (a rename
                        # keeps it), so the names are read from the backend, not guessed.
                        listing = QuerySpec(
                            query_id="teardown-list-alias",
                            kind=QueryKind.LIFECYCLE,
                            phase=query.phase,
                            collection=query.collection,
                            vector_field="",
                            vector=[],
                            limit=0,
                            metric="",
                            op=OpKind.LIST_ALIASES.value,
                        )
                        listed = self.executor.execute(self.adapter.serialize(listing))
                        try:
                            payload = json.loads(getattr(listed, "body", "") or "{}")
                            alias_names = [str(name) for name in (payload.get("data") or [])]
                        except (ValueError, TypeError):
                            alias_names = []
                        for alias in alias_names:
                            drop = QuerySpec(
                                query_id="teardown-drop-alias",
                                kind=QueryKind.LIFECYCLE,
                                phase=query.phase,
                                collection=query.collection,
                                vector_field="",
                                vector=[],
                                limit=0,
                                metric="",
                                op=OpKind.DROP_ALIAS.value,
                                op_args=(("aliasName", alias),),
                            )
                            self.executor.execute(self.adapter.serialize(drop))
                        result = self.executor.execute(self.adapter.serialize(query))
                        ok = result.succeeded
                        detail = result.vdb_code
            except (AdapterError, ValueError, TypeError) as error:
                ok = False
                detail = str(error)
            if ok:
                dropped += 1
            else:
                failed[query.collection] = detail
        return {"attempted": len(queries), "dropped": dropped, "failed": failed}

    def _drawer_flags(self, collection: str) -> dict[str, Any]:
        drawer = getattr(self.generator, "lifecycle_drawer", None)
        if drawer is None:
            return {}
        return dict(drawer.objects.get(collection) or {})

    def _count(self, collection: str, partition: str | None = None) -> int | None:
        """The collection's row count, optionally scoped to one partition."""
        probe = QuerySpec(
            query_id="lifecycle-count",
            kind=QueryKind.QUERY,
            phase=Phase.RANDOM,
            collection=collection,
            vector_field="",
            vector=[],
            limit=1,
            metric="",
            filter=RawFilter("id >= 0"),
            output_fields=("count(*)",),
            partition_names=(partition,) if partition else (),
        )
        try:
            answer = self.executor.execute(self.adapter.serialize(probe))
        except (AdapterError, ValueError, TypeError):
            return None
        body = str(getattr(answer, "body", "") or "").replace(" ", "")
        marker = '"count(*)":'
        if marker not in body:
            return None
        digits = ""
        for character in body.split(marker, 1)[1]:
            if character.isdigit():
                digits += character
            else:
                break
        return int(digits) if digits else None

    def _stats(self, collection: str) -> int | None:
        """The row count the backend reports for a collection."""
        probe = QuerySpec(
            query_id="lifecycle-stats",
            kind=QueryKind.LIFECYCLE,
            phase=Phase.RANDOM,
            collection=collection,
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            op=OpKind.COLLECTION_STATISTICS.value,
        )
        try:
            answer = self.executor.execute(self.adapter.serialize(probe))
        except (AdapterError, ValueError, TypeError):
            return None
        body = str(getattr(answer, "body", "") or "").replace(" ", "")
        marker = '"rowCount":'
        if marker not in body:
            return None
        digits = ""
        for character in body.split(marker, 1)[1]:
            if character.isdigit():
                digits += character
            else:
                break
        return int(digits) if digits else None

    def _check_row_count(self, query) -> None:
        """Compare the backend's count with the rows the stream believes it wrote.

        The count endpoint is a second, independent source of truth: a write that reported success
        but never became visible, or a delete that removed more than it said, shows up here even
        when every response body was well formed. The count is eventually consistent, so a
        mismatch is retried before it is recorded.
        """
        flags = self._drawer_flags(query.collection)
        if flags.get("stats_stale"):
            # A truncate resets the stored count asynchronously; the first flush after one
            # says nothing yet, so it is skipped rather than recorded as a mismatch.
            drawer = getattr(self.generator, "lifecycle_drawer", None)
            if drawer is not None and query.collection in drawer.objects:
                drawer.objects[query.collection]["stats_stale"] = False
            return
        expected = len(flags.get("ids") or [])
        self.stats_checks += 1
        for attempt in range(5):
            # The statistics endpoint is not a live counter on this build (measured: a second
            # flush does not move rowCount), so the check reads the rows with a count query.
            actual = self._count(query.collection)
            if actual is None or actual == expected:
                return
            if attempt < 4:
                time.sleep(0.5)
        self.stats_mismatch += 1

    def _check_partition_scope(self, query) -> None:
        """A partition-scoped count of a partition nobody wrote to must be zero.

        Rows go to the default partition, so loading a named partition and asking it for rows is a
        direct check that the scope is honoured: a non-zero answer means the request read the whole
        collection and silently ignored ``partitionNames``.
        """
        flags = self._drawer_flags(query.collection)
        name = flags.get("partition_loaded")
        if not name:
            return
        self.partition_checks += 1
        for attempt in range(4):
            actual = self._count(query.collection, partition=str(name))
            if actual in (None, 0):
                return
            if attempt < 3:
                time.sleep(0.5)
        self.partition_leaks += 1

    def _settle_delete(self, query) -> None:
        """Seal a deletion, verify it, and let the level-zero trigger see it.

        A delete writes a delta log; until the segment is sealed the removal is not visible to a
        sealed-segment search, and the level-zero compactor reacts only once that delta exists as an
        L0 segment. Flushing here is what turns "issued a delete" into work the backend can compact,
        and the wait that follows gives the periodic trigger a chance to run inside this run.
        """
        flush = QuerySpec(
            query_id="lifecycle-delete-flush",
            kind=QueryKind.LIFECYCLE,
            phase=query.phase,
            collection=query.collection,
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            op=OpKind.FLUSH.value,
        )
        try:
            self.executor.execute(self.adapter.serialize(flush))
        except (AdapterError, ValueError, TypeError):
            return
        drawer = getattr(self.generator, "lifecycle_drawer", None)
        removed = list(getattr(drawer, "last_delete_ids", []) or [])
        if removed:
            self.delete_checks += 1
            self.delete_leaks += self._rows_for_ids(query.collection, removed)
        if self.lifecycle_settle > 0:
            time.sleep(self.lifecycle_settle)

    def _rows_for_ids(self, collection: str, ids: list[int]) -> int:
        """How many of these ids a fresh query still returns; a deleted id must not come back."""
        probe = QuerySpec(
            query_id="lifecycle-delete-verify",
            kind=QueryKind.QUERY,
            phase=Phase.RANDOM,
            collection=collection,
            vector_field="",
            vector=[],
            limit=len(ids),
            metric="",
            filter=RawFilter(f"id in [{', '.join(str(value) for value in ids)}]"),
            output_fields=tuple(self.generator.state.scalar_fields)[:1],
        )
        # A delete is applied asynchronously: a query issued immediately afterwards can still see
        # the rows through the previous view. Retry briefly, and only a removal that stays visible
        # counts as a leak.
        for attempt in range(6):
            try:
                answer = self.executor.execute(self.adapter.serialize(probe))
            except (AdapterError, ValueError, TypeError):
                return 0
            body = str(getattr(answer, "body", "") or "").replace(" ", "")
            # Milvus returns the primary key as a number: count the id fields, not the digits.
            visible = sum(
                1 for value in ids if f'"id":{value},' in body or f'"id":{value}}}' in body
            )
            if visible == 0:
                return 0
            if attempt < 5:
                time.sleep(0.5)
        return visible

    def _wait_for_compaction(self, query, result) -> None:
        """Follow the compaction job the backend just accepted until it settles.

        A compaction is asynchronous: the call returns a job id and the work happens afterwards.
        Polling the state is the read half of the operation -- without it the stream reports that it
        compacted and never learns whether that succeeded, and a later row count would be compared
        against a half-applied state.
        """
        payload = self.adapter.payload(result) or {}
        data = payload.get("data")
        job = data.get("compactionID") if isinstance(data, dict) else None
        if job in (None, 0) or self._compaction_state_unsupported:
            return
        probe = QuerySpec(
            query_id="lifecycle-compaction-state",
            kind=QueryKind.LIFECYCLE,
            phase=query.phase,
            collection=query.collection,
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            op=OpKind.GET_COMPACTION_STATE.value,
            op_args=(("jobID", job),),
        )
        for _ in range(20):
            try:
                request = self.adapter.serialize(probe)
            except (AdapterError, ValueError, TypeError):
                return
            answer = self.executor.execute(request)
            if getattr(answer, "status", None) in (404, 405):
                # The deployment exposes no job-state endpoint. One probe is enough to learn
                # that; retrying would add latency to every later compaction for nothing.
                self._compaction_state_unsupported = True
                return
            body = str(getattr(answer, "body", "") or "").lower()
            if '"state":"completed"' in body.replace(" ", "") or '"state": "completed"' in body:
                return
            if not answer.succeeded:
                return
            time.sleep(0.5)

    def _settle_lifecycle(self, query, result) -> None:
        """Wait briefly for a management effect that is not visible when the call returns.

        Building an index answers before the index is usable, and loading a collection whose index
        is still being built is refused with 700 ("index not found"). A bounded probe closes that
        window, so the next operation measures the API rather than a race. The probes are not
        outcomes: they order the stream, they are not counted or archived.
        """
        if self.executor is None or result is None or not result.succeeded:
            return
        if query.op == OpKind.COMPACT.value:
            self._wait_for_compaction(query, result)
            return
        if query.op == OpKind.DELETE.value:
            self._settle_delete(query)
            return
        if query.op == OpKind.LOAD_PARTITION.value:
            self._check_partition_scope(query)
            return
        if query.op == OpKind.FLUSH.value:
            # Row counts are refreshed by a flush; checking before one would compare the
            # backend's stored rows against rows still sitting in a growing segment.
            self._check_row_count(query)
            return
        if query.op != OpKind.CREATE_INDEX.value:
            return
        probe = QuerySpec(
            query_id="lifecycle-settle",
            kind=QueryKind.LIFECYCLE,
            phase=query.phase,
            collection=query.collection,
            vector_field="",
            vector=[],
            limit=0,
            metric="",
            op=OpKind.LIST_INDEXES.value,
        )
        for _ in range(5):
            try:
                request = self.adapter.serialize(probe)
            except (AdapterError, ValueError, TypeError):
                return
            if self.executor.execute(request).succeeded:
                return
            time.sleep(0.3)

    def _check(self, query, result) -> dict | None:
        """Run the oracle checks for one response, plus a companion when the budget allows.

        The per-response checks are free (they only read the body), so they always run. The
        companion costs one extra request and therefore only a bounded share of queries gets one.

        A family whose answer is not a row list (faceted search) returns no rows and exposes its
        body through ``Adapter.payload``; the row-only early exit therefore asks for *either* a row
        list or a payload, so that family is checked while every row-shaped empty response keeps
        the behaviour it had.

        A negative probe is deliberately invalid, so its expected refusal is classified by
        :func:`expected_rejection` instead of being checked against row-level invariants; running
        the row checks on an error body would turn a correctly refused probe into a false
        ``fts_row_count``/``offset_window`` finding. The same applies to any non-successful
        response: the response-shape checks assume a successful row payload.
        """
        if query.negative is not None:
            self.check_skips["negative_probe"] += 1
            return None
        if not getattr(result, "succeeded", False):
            self.check_skips["unsuccessful_response"] += 1
            return None
        if query.kind is QueryKind.FACET:
            rows = []
            payload = self.adapter.facet_payload(result)
        elif query.kind is QueryKind.LIFECYCLE:
            rows = []
            payload = self.adapter.lifecycle_payload(result)
        else:
            rows = (
                self.adapter.grouped_rows(result, query.group_by)
                if query.group_by is not None
                else self.adapter.rows(result)
            )
            payload = self.adapter.payload(result)
        empty = not rows and not payload and query.kind is not QueryKind.FTS
        if empty and query.equivalent_filter is None:
            # An FTS answer may legitimately be empty; the token index can still say it should
            # not have been. An empty filtered result is otherwise skipped, except when the
            # expression-equivalence companion still has something to compare.
            self.check_skips["empty_response"] += 1
            return None
        observation = Observation(
            query=query,
            rows=rows,
            collection_rows=self.generator.state.row_count,
            vocabulary=self.vocabulary,
            columns=self.generator.state.columns,
            payload=payload,
            text_profiles=self.generator.state.text_profiles,
            blocks=self.adapter.blocks(result),
        )
        checked = ["response"]
        violations: list[Violation] = [] if empty else list(check_response(observation))
        if not empty:
            self.response_checks += 1
        companion_record: dict | None = None
        if (
            self.executor is not None
            and self.oracle_rate > 0
            and self.scheduling_random.random() < self.oracle_rate
        ):
            if query.kind is QueryKind.FACET:
                companion_record = self._check_facet(query, observation, violations, checked)
            elif query.kind is QueryKind.SEARCH_AGG:
                # The strongest check this family has: the same grouping answered by the
                # scalar-query endpoint, which recomputes every bucket exactly.
                companion_record = self._check_aggregation(query, observation, violations, checked)
            elif query.kind is QueryKind.ANALYZER:
                # Token sequences must be identical when withDetail/withHash is toggled, and on a
                # repeated identical request.
                companion_record = self._check_analyzer(query, observation, violations, checked)
            elif query.kind is QueryKind.FTS:
                companion_record = self._check_fts(query, observation, violations, checked)
            elif query.filter_template is not None:
                # The strongest check the template family has: the same query with inline
                # literals must answer identically. It takes precedence over the axis-specific
                # companions because it needs no other fact about the query.
                companion_record = self._check_template(query, observation, violations, checked)
            elif query.equivalent_filter is not None:
                companion_record = self._check_filter_equivalence(
                    query, observation, violations, checked
                )
            elif query.kind is QueryKind.HYBRID:
                companion_record = self._check_hybrid(query, observation, violations, checked)
            elif query.kind is QueryKind.QUERY and query.group_by_fields:
                companion_record = self._check_query_groups(query, observation, violations, checked)
            elif query.group_by is not None:
                companion_record = self._check_grouped(query, observation, violations, checked)
            elif query.kind in (QueryKind.VECTOR, QueryKind.FILTERED_VECTOR) and query.filter is not None:
                # Cross-endpoint: every id the filtered search returned must be selected by the
                # same filter on the scalar-query endpoint.
                companion_record = self._check_search_query(query, observation, violations, checked)
            else:
                companion_record = self._check_legacy(query, observation, violations, checked)
        if not violations and companion_record is None:
            # Nothing was checked that could have failed; keep the archive free of empty reports.
            return None
        report: dict = {
            "checked": checked,
            "violations": [violation.to_dict() for violation in violations],
        }
        if companion_record is not None:
            report["companion"] = companion_record
        return report

    def _observe(self, query: QuerySpec, rows: list[dict]) -> Observation:
        return Observation(
            query=query,
            rows=rows,
            collection_rows=self.generator.state.row_count,
            vocabulary=self.vocabulary,
            columns=self.generator.state.columns,
            text_profiles=self.generator.state.text_profiles,
        )

    def _check_hybrid(self, query, observation, violations, checked) -> dict | None:
        """Replay every sub-request as a plain search and check subset + exact rerank scores."""
        companions = hybrid_companions_for(query, self.generator.state.vector_metrics)
        if not companions:
            return None
        sub_observations: list[Observation] = []
        codes: list = []
        for companion in companions:
            companion_result = self._execute_companion(companion)
            if companion_result is None:
                return None
            codes.append(companion_result.vdb_code)
            sub_rows = self.adapter.rows(companion_result)
            if not sub_rows:
                return None
            sub_observations.append(self._observe(companion, sub_rows))
        violations.extend(check_hybrid(observation, sub_observations))
        checked.append("hybrid")
        return {
            "changed": {"sub_limits": [sub.limit for sub in query.sub_requests]},
            "vdb_code": codes,
            "rows": [len(sub.rows) for sub in sub_observations],
        }

    def _check_grouped(self, query, observation, violations, checked) -> dict | None:
        """Compare a grouped response against its ungrouped (or unpaged grouped) companion."""
        companion = grouped_companion_for(query, self.vocabulary)
        if companion is None:
            return None
        companion_result = self._execute_companion(companion)
        if companion_result is None:
            return None
        companion_rows = self.adapter.rows(companion_result)
        if not companion_rows:
            return None
        companion_observation = self._observe(companion, companion_rows)
        if companion.group_by is None:
            violations.extend(check_grouping(observation, companion_observation))
            checked.append("group_consistency")
        else:
            violations.extend(check_group_window(paged=observation, unpaged=companion_observation))
            checked.append("group_offset_window")
        return {
            "changed": {"group_by": companion.group_by, "limit": companion.limit, "offset": companion.offset},
            "vdb_code": companion_result.vdb_code,
            "rows": len(companion_rows),
        }

    def _check_template(self, query, observation, violations, checked) -> dict | None:
        """Re-send the same query with inline literals and compare the two answers."""
        companion = replace(query, filter_template=None, query_id=query.query_id)
        companion_result = self._execute_companion(companion)
        if companion_result is None or not getattr(companion_result, "succeeded", False):
            return None
        companion_rows = self.adapter.rows(companion_result)
        if not companion_rows:
            return None
        companion_observation = self._observe(companion, companion_rows)
        violations.extend(check_template_equivalence(observation, companion_observation))
        checked.append("template_equivalence")
        return {
            "changed": {"filter_template": None},
            "vdb_code": companion_result.vdb_code,
            "rows": len(companion_rows),
        }

    def _check_filter_equivalence(self, query, observation, violations, checked) -> dict | None:
        """Compare the original filter with a semantics-preserving rewrite on the query endpoint."""
        original = filter_equivalence_companion_for(query, query.filter, self.vocabulary)
        variant = filter_equivalence_companion_for(
            query, query.equivalent_filter, self.vocabulary
        )
        if original is None or variant is None:
            return None
        original_result = self._execute_companion(original)
        variant_result = self._execute_companion(variant)
        if (
            original_result is None
            or variant_result is None
            or not getattr(original_result, "succeeded", False)
            or not getattr(variant_result, "succeeded", False)
        ):
            return None
        original_rows = self.adapter.rows(original_result)
        variant_rows = self.adapter.rows(variant_result)
        if original_rows is None or variant_rows is None:
            return None
        violations.extend(
            check_filter_equivalence(
                self._observe(original, original_rows),
                self._observe(variant, variant_rows),
            )
        )
        checked.append(CHECK_FILTER_EQUIVALENCE)
        return {
            "changed": {"filter": "equivalent-rewrite"},
            "vdb_codes": [original_result.vdb_code, variant_result.vdb_code],
            "rows": [len(original_rows), len(variant_rows)],
        }

    def _observe_payload(self, query: QuerySpec, payload: dict) -> Observation:
        """An observation for a family whose answer is a payload, not a row list."""
        return Observation(
            query=query,
            payload=payload,
            collection_rows=self.generator.state.row_count,
            vocabulary=self.vocabulary,
            columns=self.generator.state.columns,
            text_profiles=self.generator.state.text_profiles,
        )

    def _check_facet(self, query, observation, violations, checked) -> dict | None:
        """Re-send an identical facet request and require the same value/count list."""
        companion = replace(query, query_id=query.query_id)
        companion_result = self._execute_companion(companion)
        if companion_result is None or not getattr(companion_result, "succeeded", False):
            return None
        payload = self.adapter.facet_payload(companion_result)
        if not payload:
            return None
        repeated = Observation(
            query=companion,
            rows=[],
            collection_rows=self.generator.state.row_count,
            vocabulary=self.vocabulary,
            payload=payload,
            columns=self.generator.state.columns,
        )
        violations.extend(check_facet_repeatability(observation, repeated))
        checked.append(CHECK_FACET_REPEAT)
        if query.filter is not None and query.facet is not None and query.facet.exact:
            count_request = self.adapter.facet_count_request(query)
            if count_request is not None:
                count_result = self.executor.execute(count_request)
                total = (
                    self.adapter.facet_count(count_result)
                    if count_result is not None
                    else None
                )
                if total is not None:
                    violations.extend(check_facet_total_count(observation, total))
                    checked.append(CHECK_FACET_TOTAL)
            profile = self.generator.state.columns.get(query.facet.field)
            if profile is None or not profile.array:
                bucket_counts: dict = {}
                hits = (
                    (observation.payload.get("result") or {}).get("hits")
                    if isinstance(observation.payload, dict)
                    else None
                )
                for hit in hits if isinstance(hits, list) else []:
                    if not isinstance(hit, dict) or "value" not in hit:
                        continue
                    value = hit["value"]
                    bucket_request = self.adapter.facet_bucket_count_request(query, value)
                    if bucket_request is None:
                        continue
                    bucket_result = self.executor.execute(bucket_request)
                    bucket_total = (
                        self.adapter.facet_count(bucket_result)
                        if bucket_result is not None
                        else None
                    )
                    if bucket_total is not None:
                        bucket_counts[value] = bucket_total
                if bucket_counts:
                    violations.extend(check_facet_bucket_counts(observation, bucket_counts))
                    checked.append(CHECK_FACET_BUCKET)
        return {"changed": {}, "vdb_code": companion_result.vdb_code, "rows": 0}

    def _check_analyzer(self, query, observation, violations, checked) -> dict | None:
        """Replay the analyzer's flag variants and require identical token sequences.

        Three companions are used: ``withDetail`` toggled, ``withHash`` toggled, and the identical
        request. The first two must not change tokenisation (the flags only add fields); the third
        must be byte-for-byte repeatable. Any companion that fails to execute makes the whole
        comparison silent rather than producing a verdict from a partial replay.
        """
        companions = analyzer_companions_for(query)
        if not companions:
            return None
        executions: list[dict] = []
        codes: list = []
        for check_name, companion in companions:
            companion_result = self._execute_companion(companion)
            if companion_result is None or not getattr(companion_result, "succeeded", False):
                return None
            companion_payload = self.adapter.payload(companion_result)
            if not companion_payload:
                return None
            companion_observation = self._observe_payload(companion, companion_payload)
            violations.extend(
                check_analyzer_equivalence(
                    observation,
                    companion_observation,
                    check_name,
                    exact=check_name == "analyzer_repeatability",
                )
            )
            checked.append(check_name)
            codes.append(companion_result.vdb_code)
            executions.append(
                {
                    "with_detail": companion.with_detail,
                    "with_hash": companion.with_hash,
                    "results": len(
                        (companion_payload.get("data") or {}).get("results") or []
                    ),
                }
            )
        return {"changed": executions, "vdb_code": codes}

    def _check_fts(self, query, observation, violations, checked) -> dict | None:
        """Compare a paged FTS window with the same query without an offset.

        The BM25 set itself is checked per response against the profiled token index; this
        companion adds the one cross-response relation the family can promise without assuming
        block stability: ``offset=k, limit=m`` equals rows ``k..k+m`` of the unpaginated order.
        """
        companion = fts_companion_for(query)
        if companion is None:
            # No offset: bridge BM25 to the same filter's TEXT_MATCH query instead.
            if not self.vocabulary.supports_text_match:
                return None
            companion = fts_text_companion_for(query, self.vocabulary)
            if companion is None:
                return None
            companion_result = self._execute_companion(companion)
            if companion_result is None or not getattr(companion_result, "succeeded", False):
                return None
            companion_rows = self.adapter.rows(companion_result)
            if companion_rows is None:
                return None
            companion_observation = self._observe(companion, companion_rows)
            violations.extend(check_fts_text_match(observation, companion_observation))
            checked.append(CHECK_FTS_TEXT_MATCH)
            return {
                "changed": {"kind": "query", "limit": 0, "text_match": query.text},
                "vdb_code": companion_result.vdb_code,
                "rows": len(companion_rows),
            }
        companion_result = self._execute_companion(companion)
        if companion_result is None or not getattr(companion_result, "succeeded", False):
            return None
        companion_rows = self.adapter.rows(companion_result)
        if not companion_rows:
            return None
        companion_observation = self._observe(companion, companion_rows)
        violations.extend(check_offset_window(paged=observation, unpaged=companion_observation))
        checked.append(CHECK_FTS_WINDOW)
        return {
            "changed": {"offset": None},
            "vdb_code": companion_result.vdb_code,
            "rows": len(companion_rows),
        }

    def _check_aggregation(self, query, observation, violations, checked) -> dict | None:
        """Recompute a faceted search's buckets on the scalar-query endpoint and compare them.

        Two endpoints answer the same grouping over the same predicate, so once every bucket holds
        its whole group the answers must agree entity for entity. The gate lives in
        ``check_aggregation_matches_query``: without a complete profile, a page wide enough for
        every group and a per-bucket window at least as large as the biggest group, a bucket is
        legitimately truncated and the check stays silent.
        """
        companion = aggregation_companion_for(
            query,
            self.vocabulary,
            self.generator.state.scalar_fields,
        )
        if companion is None:
            return None
        companion_result = self._execute_companion(companion)
        if companion_result is None:
            return None
        companion_rows = self.adapter.rows(companion_result)
        if not companion_rows:
            return None
        companion_observation = self._observe(companion, companion_rows)
        violations.extend(check_aggregation_matches_query(observation, companion_observation))
        checked.append("search_agg_matches_query")
        return {
            "changed": {"kind": "query", "group_by_fields": list(companion.group_by_fields)},
            "vdb_code": companion_result.vdb_code,
            "rows": len(companion_rows),
            # Whether the buckets were complete enough to compare entity for entity: the archive
            # then says how many of the companions actually produced a verdict.
            "compared": aggregation_replay_applies(observation),
        }

    def _check_query_groups(self, query, observation, violations, checked) -> dict | None:
        """Compare a paged, grouped scalar-query response against its unpaged window.

        Measured on Milvus 3.0.3: ``offset`` skips whole groups and ``orderByFields`` orders them,
        so the paged group sequence must be the same window of the unpaginated one. A grouped
        query without an ordering gets no companion (the server's group order is then not promised
        to be stable), and the check stays silent rather than guessing.
        """
        companion = query_group_companion_for(query, self.vocabulary)
        if companion is None:
            return None
        companion_result = self._execute_companion(companion)
        if companion_result is None:
            return None
        companion_rows = self.adapter.rows(companion_result)
        if not companion_rows:
            return None
        companion_observation = self._observe(companion, companion_rows)
        violations.extend(check_query_window(paged=observation, unpaged=companion_observation))
        checked.append("query_offset_window")
        return {
            "changed": {"limit": companion.limit, "offset": companion.offset},
            "vdb_code": companion_result.vdb_code,
            "rows": len(companion_rows),
        }

    def _check_search_query(self, query, observation, violations, checked) -> dict | None:
        """Compare a filtered search with the scalar-query endpoint's full matching id set."""
        companion = query_filter_companion_for(query, self.vocabulary)
        if companion is None:
            return None
        companion_result = self._execute_companion(companion)
        if companion_result is None or not getattr(companion_result, "succeeded", False):
            return None
        companion_rows = self.adapter.rows(companion_result)
        if companion_rows is None:
            return None
        companion_observation = self._observe(companion, companion_rows)
        violations.extend(check_search_query_subset(observation, companion_observation))
        checked.append(CHECK_SEARCH_QUERY)
        violations.extend(check_filter_recall(observation, companion_observation))
        checked.append(CHECK_FILTER_RECALL)
        return {
            "changed": {"kind": "query", "limit": 0, "output_fields": [self.vocabulary.id_field]},
            "vdb_code": companion_result.vdb_code,
            "rows": len(companion_rows),
        }

    def _check_legacy(self, query, observation, violations, checked) -> dict | None:
        """The original prefix/offset-window companion path."""
        companion = companion_for(query, self.vocabulary)
        if companion is None:
            return None
        companion_result = self._execute_companion(companion)
        if companion_result is None:
            return None
        companion_rows = self.adapter.rows(companion_result)
        if not companion_rows:
            return None
        companion_observation = self._observe(companion, companion_rows)
        if companion.offset is None and query.offset is not None:
            violations.extend(check_offset_window(paged=observation, unpaged=companion_observation))
            checked.append("offset_window")
        else:
            violations.extend(check_prefix(larger=observation, smaller=companion_observation))
            checked.append("prefix")
        # Only the delta is recorded: the companion differs from the primary query in
        # exactly one axis, so the primary query in the archive describes the rest.
        return {
            "changed": {"limit": companion.limit, "offset": companion.offset},
            "vdb_code": companion_result.vdb_code,
            "rows": len(companion_rows),
        }

    def _execute_companion(self, companion):
        try:
            request = self.adapter.serialize(companion)
        except (AdapterError, ValueError, TypeError):
            return None
        return self.executor.execute(request)
