"""Generation/execution loop with a sent-query mutation queue.

Failures are data, not exceptions. A fuzzer that aborts on the first bad query loses every
outcome it already produced, so an adapter that refuses to serialize a query -- an unsupported
combination, a malformed field -- is recorded as a failed outcome and the loop continues.

Each iteration makes one request. With probability ``mutate_rate`` the query is a mutation of a
query the fuzzer has already sent; otherwise it is freshly generated. Mutated queries are selected
from :class:`~vdbsmith.queue.SentQueryQueue`, normalised by the generator, and validated by the
adapter before dispatch. There is no companion traffic and no self-consistency oracle in this
loop: the archive records what was sent and what came back, while novelty drives the scheduler.

Two layers remain from the oracle era because they are not verdicts:

* **Retention.** :class:`~vdbsmith.feedback.SeedCorpus` still tracks whether an outcome discovered
  a new feature or edge, which is the signal the dimension scheduler uses.
* **Attribution.** A refusal that follows from the request shape is tagged by
  :func:`expected_rejection`, and a response that demonstrates an already-tracked issue is tagged
  by :func:`known_issue`. Neither is a correctness check.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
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
from .models import OpKind, Phase, QueryKind, QuerySpec
from .mutations import MAX_MUTATION_ATTEMPTS, MutationContext, MutationRegistry
from .queue import SentQueryQueue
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


@dataclass(frozen=True)
class Origin:
    """Where one iteration's query came from."""

    mode: str
    rule: str | None = None
    parent_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"mode": self.mode}
        if self.rule is not None:
            payload["rule"] = self.rule
        if self.parent_id is not None:
            payload["parent_id"] = self.parent_id
        return payload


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

    Only a rejection is attributed this way; a transport failure or an adapter error still counts,
    and a request with a real predicate keeps its rejections on the record.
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


def classify_bug(query: QuerySpec, result, adapter_error: dict | None, expected: str | None) -> str | None:
    """The bug class of one outcome, or ``None`` for an ordinary success/expected refusal.

    ``expected`` is the reason from :func:`expected_rejection`; a negative probe that produced a
    code outside its measured set falls through to ``unexpected_error``, and a negative probe that
    produced ``code 0`` becomes ``unexpected_acceptance``. A valid query that the backend refuses
    is ``unexpected_rejection``; a 5xx or an unparseable body is its own class. These are request /
    response attributions, not self-consistency verdicts.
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
        mutate_rate: float = 0.4,
        queue_size: int = 0,
        lifecycle_settle: float = 0.0,
        scheduling_seed: int = 0,
        scheduling_enabled: bool = True,
        report_known_issues: bool = False,
    ):
        if not 0.0 <= mutate_rate <= 1.0:
            raise ValueError(f"mutate_rate must be within [0, 1], got {mutate_rate}")
        if queue_size < 0:
            raise ValueError(f"queue_size must be non-negative, got {queue_size}")
        if lifecycle_settle < 0:
            raise ValueError(f"lifecycle_settle must be non-negative, got {lifecycle_settle}")
        self.generator = generator
        self.adapter = adapter
        # One object describes the backend's query surface; the generator, the scheduler and the
        # mutation rules all read it from here instead of each knowing a backend by name. The
        # generator takes every capability from it, so only the schema-dependent narrowing happens
        # here.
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
        #: Share of iterations that mutate a query from the sent-query queue. The rest generate a
        #: fresh query. The queue itself records every dispatched query with FIFO order.
        self.mutate_rate = mutate_rate
        self.queue_size = queue_size
        self.queue = SentQueryQueue(queue_size)
        self.mutation_registry = MutationRegistry(finalize=self.generator.finalize)
        #: Mutation decisions get their own RNG stream: taking them from the generator's stream
        #: would change every fresh query, and the generated stream is a compatibility contract.
        self.mutation_random = random.Random(f"{scheduling_seed}:mutation")
        #: Seconds to wait after a deletion so the level-zero trigger can run in-window.
        self.lifecycle_settle = float(lifecycle_settle)
        self.mutation_decisions = 0
        self.mutation_successes = 0
        self.mutation_fallbacks = 0
        self.mutation_rule_counts: Counter[str] = Counter()
        # Scheduling draws from its own RNG: taking them from the generator's stream would change
        # every generated query, and the generated stream is a compatibility contract.
        self.scheduling_random = random.Random(scheduling_seed)
        self._generated = 0
        # Appended as the loop produces outcomes, so a run that stops early -- Ctrl-C, or an
        # executor raising outside its own error handling -- can still be archived.
        self.outcomes: list[dict] = []
        self._lifecycle_pause: float = 0.0
        self._compaction_state_unsupported: bool = False

    def run(self, count: int, phase: Phase = Phase.VALID, external_edges: dict[str, CoverageSignal] | None = None) -> list[dict]:
        outcomes = self.outcomes = []
        external_edges = external_edges or {}
        generated = iter(self.generator.generate(count, phase))
        for _ in range(count):
            query, request, adapter_error, origin = self._next_query(generated, phase)
            self._generated += 1
            external = external_edges.get(query.query_id, CoverageSignal())
            features = query_features(query)
            signal = CoverageSignal(edges=external.edges, features=external.features | features.features)
            result = None
            if adapter_error is not None:
                signal = CoverageSignal(
                    edges=signal.edges, features=signal.features | {"adapter_error"}
                )
            elif request is not None:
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
            if request is not None:
                # "Sent" means the adapter built a request and the loop dispatched it (or would
                # have, in a dry run). The queue records all of them; adapter failures never made
                # it onto the wire and stay out.
                self.queue.record(query, result)
            expected = expected_rejection(query, result) if result is not None else None
            known = None if self.report_known_issues else known_issue(query, result)
            bug_class = classify_bug(query, result, adapter_error, expected)
            failed = self._failed(result, adapter_error, expected, bug_class, known)
            # A failed outcome does not enter the novelty corpus, and neither does an expected
            # rejection or a known-issue demo: the scheduler should not be encouraged to draw more
            # of a shape the backend turned down. The sent-query queue still records it, because
            # "sent" is a different question from "novel"; a future weighting policy can choose to
            # skip rejected entries when it replaces the FIFO choice.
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
                "generation": origin.to_dict(),
                "new_coverage_or_feature": retained,
            }
            if expected is not None:
                outcome["expected_rejection"] = expected
            if bug_class is not None:
                outcome["bug_class"] = bug_class
            if known is not None:
                outcome["known_issue"] = known
            outcomes.append(outcome)
        return outcomes

    def _serialize(self, query: QuerySpec):
        """Build the request, or return ``(None, adapter_error)`` when the adapter refuses."""
        try:
            return self.adapter.serialize(query), None
        except (AdapterError, ValueError, TypeError) as failure:
            return None, {
                "type": type(failure).__name__,
                "message": str(failure),
                "adapter": type(self.adapter).__name__,
                "query_kind": query.kind.value,
            }

    def _next_query(self, generated, phase: Phase) -> tuple[QuerySpec, Any, dict | None, "Origin"]:
        """Draw the next query: a queue mutation with probability ``mutate_rate``, else fresh.

        A mutation is accepted only after its request serializes. If every candidate parent fails
        (or no mutation rule applies), the iteration falls back to fresh generation and the
        fallback is counted, so the budget is always exhausted with ``count`` outcomes.
        """
        if len(self.queue) and self.mutation_random.random() < self.mutate_rate:
            self.mutation_decisions += 1
            context = MutationContext(self.vocabulary, self.generator.state, phase)
            for _ in range(MAX_MUTATION_ATTEMPTS):
                entry = self.queue.choose(
                    lambda candidate: candidate.query.negative is None
                )
                if entry is None:
                    break
                mutation = self.mutation_registry.mutate(entry.query, context, self.mutation_random)
                if mutation is None:
                    continue
                request, _ = self._serialize(mutation.query)
                if request is None:
                    continue
                self.mutation_successes += 1
                self.mutation_rule_counts[mutation.rule] += 1
                return (
                    mutation.query,
                    request,
                    None,
                    Origin("mutation", mutation.rule, entry.query.query_id),
                )
            self.mutation_fallbacks += 1

        query = next(generated)
        request, adapter_error = self._serialize(query)
        return query, request, adapter_error, Origin("fresh")

    @staticmethod
    def _failed(
        result,
        adapter_error: dict | None,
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

    def _flush_after_delete(self, query) -> None:
        """Seal a deletion so a later operation observes its effect.

        A delete writes a delta log; until the segment is sealed the removal is not visible to a
        sealed-segment search, and the level-zero compactor reacts only once that delta exists as
        an L0 segment. Flushing here keeps the stream from measuring that race; it makes no
        assertion about what the delete did.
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
        if self.lifecycle_settle > 0:
            time.sleep(self.lifecycle_settle)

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

        Building an index answers before the index is usable, and a delete's delta log has to be
        flushed before a later operation can observe it. These are ordering probes, not checks:
        they make no assertion about the response, they only keep the stream from measuring a race.
        """
        if self.executor is None or result is None or not result.succeeded:
            return
        if query.op == OpKind.COMPACT.value:
            self._wait_for_compaction(query, result)
            return
        if query.op == OpKind.DELETE.value:
            self._flush_after_delete(query)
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
