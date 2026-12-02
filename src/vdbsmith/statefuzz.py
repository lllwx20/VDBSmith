"""Minimal stateful write-after-read loop.

The read-only fuzzer cannot observe segment lifecycle, deletes, upserts or reloads. This module
keeps a client-side ledger of the rows it has written, sends one write at a time, and checks the
query/search endpoints against that ledger. It is deliberately sequential: concurrency and
consistency levels are a later extension.

The ledger is the oracle: after every insert/delete/upsert the collection is queried by primary
key, counted, and sampled through a filtered vector search. A mismatch is reported with the
operation, step and expected/actual ids, before the next write makes the cause ambiguous.
"""

from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from threading import Event, Lock, Thread
from typing import Any, Callable, Protocol, Sequence


class StateFuzzError(RuntimeError):
    """A ledger/backend mismatch, with enough context to reproduce the write."""


VECTOR_TOLERANCE = 1e-5


def record_matches(record: StateRecord, row: dict) -> bool:
    """Compare every documented field, including the stored vector."""
    try:
        if int(row.get("id")) != record.id:
            return False
        if int(row.get("doc_id")) != record.doc_id:
            return False
        if int(row.get("price")) != record.price:
            return False
        if str(row.get("category")) != record.category:
            return False
        vector = row.get("embedding")
        if not isinstance(vector, list) or len(vector) != len(record.vector):
            return False
        return all(
            abs(float(actual) - expected) <= VECTOR_TOLERANCE
            for actual, expected in zip(vector, record.vector)
        )
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class ReadSnapshot:
    """One query issued while writes were in flight."""

    start_ns: int
    end_ns: int
    ids: frozenset[int]
    #: Full scalar row map for mixed insert/delete/upsert reads; ``None`` for insert-only.
    rows: dict[int, tuple[int, int, str]] | None = None


def check_mixed_reads(
    snapshots: list[ReadSnapshot],
    states: list[dict[int, tuple[int, int, str]]],
    events: list[tuple[int, int]],
) -> list[str]:
    """Check mixed insert/delete/upsert reads against the allowed prefix states.

    One writer executes operations sequentially; ``events[i]`` is ``(start_ns, ack_ns)`` for
    operation ``i`` and ``states[i]`` is the visible state *before* it, with ``states[-1]`` after
    the last operation. A read may be linearized at any point in its interval, so it must match
    the state before the first overlapping operation or after any overlapping prefix.
    """
    violations: list[str] = []
    for snapshot in snapshots:
        if snapshot.rows is None:
            violations.append(f"mixed read at {snapshot.start_ns} has no row map")
            continue
        last_acked = 0
        for index, (_, ack_ns) in enumerate(events):
            if ack_ns <= snapshot.start_ns:
                last_acked = index + 1
        overlapping = [
            index
            for index, (start_ns, ack_ns) in enumerate(events)
            if start_ns < snapshot.end_ns and ack_ns > snapshot.start_ns
        ]
        candidates = range(last_acked, last_acked + len(overlapping) + 1)
        if not any(states[index] == snapshot.rows for index in candidates):
            violations.append(
                f"mixed read at {snapshot.start_ns} matched none of states "
                f"{list(candidates)} (ids={sorted(snapshot.rows)[:5]})"
            )
    return violations


def check_read_snapshots(
    snapshots: list[ReadSnapshot],
    initial_ids: set[int],
    acked: dict[int, int],
) -> list[str]:
    """Check Strong read-after-write for insert-only concurrent readers.

    A read that starts after an insert's response must see that id. A read may legitimately miss
    writes that were not acknowledged when it started, so the required set is time-dependent.
    Count monotonicity is only required for **non-overlapping** reads: overlapping Strong reads
    may be linearized in either order, so their counts can legitimately differ.
    """
    violations: list[str] = []
    known = set(initial_ids) | set(acked)
    ordered = sorted(snapshots, key=lambda snapshot: snapshot.start_ns)
    last_end_ns = 0
    last_completed_count = len(initial_ids)
    for snapshot in ordered:
        required = set(initial_ids) | {
            row_id for row_id, ack_ns in acked.items() if ack_ns < snapshot.start_ns
        }
        missing = sorted(required - set(snapshot.ids))
        if missing:
            violations.append(
                f"read at {snapshot.start_ns} missed acknowledged ids {missing[:5]}"
            )
        phantom = sorted(set(snapshot.ids) - known)
        if phantom:
            violations.append(f"read at {snapshot.start_ns} returned unacknowledged ids {phantom[:5]}")
        if snapshot.start_ns >= last_end_ns:
            count = len(snapshot.ids)
            if count < last_completed_count:
                violations.append(
                    f"read count went backwards across non-overlapping reads: "
                    f"{last_completed_count} -> {count} at {snapshot.start_ns}"
                )
            last_completed_count = count
        last_end_ns = max(last_end_ns, snapshot.end_ns)
    return violations


@dataclass(frozen=True)
class StateRecord:
    id: int
    vector: tuple[float, ...]
    doc_id: int
    price: int
    category: str

    def payload(self, with_id: bool = True) -> dict:
        value = {
            "embedding": list(self.vector),
            "doc_id": self.doc_id,
            "price": self.price,
            "category": self.category,
        }
        if with_id:
            value["id"] = self.id
        return value


class StateBackend(Protocol):
    """The data-plane operations the statefuzz loop needs from one backend."""

    config: Any

    def reset(self, settle_seconds: float) -> None: ...
    def ensure_loaded(self, settle_seconds: float) -> None: ...
    def all_rows(self, fields: Sequence[str], limit: int = 16384) -> list[dict]: ...
    def rows_by_ids(self, ids: Sequence[int], fields: Sequence[str]) -> list[dict]: ...
    def all_ids(self, limit: int = 16384) -> set[int]: ...
    def count(self) -> int: ...
    def stats_count(self) -> int: ...
    def search(self, vector: Sequence[float], ids: Sequence[int], limit: int) -> list[int]: ...
    def insert(self, records: list[StateRecord]) -> None: ...
    def delete(self, ids: list[int]) -> None: ...
    def upsert(self, record: StateRecord) -> None: ...
    def stored_vector(self, vector: Sequence[float]) -> tuple[float, ...]: ...
    def compact(self, settle_seconds: float) -> dict: ...
    def reload(self, settle_seconds: float) -> dict: ...


@dataclass
class StateLedger:
    """The rows that should currently be visible, keyed by primary key."""
    records: dict[int, StateRecord] = field(default_factory=dict)
    next_id: int = 0

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "StateLedger":
        records = {
            int(row["id"]): StateRecord(
                id=int(row["id"]),
                vector=tuple(float(value) for value in row.get("embedding") or ()),
                doc_id=int(row.get("doc_id", 0)),
                price=int(row.get("price", 0)),
                category=str(row.get("category", "")),
            )
            for row in rows
            if isinstance(row.get("id"), int)
        }
        return cls(records=records, next_id=max(records, default=-1) + 1)

    def alive_ids(self) -> list[int]:
        return sorted(self.records)

    def choose(self, rng: random.Random, count: int) -> list[int]:
        ids = self.alive_ids()
        if not ids:
            return []
        return rng.sample(ids, min(count, len(ids)))

    def add(self, record: StateRecord) -> None:
        self.records[record.id] = record
        self.next_id = max(self.next_id, record.id + 1)

    def remove(self, ids: list[int]) -> None:
        for row_id in ids:
            self.records.pop(row_id, None)


class StateFuzzer:
    """A small, deterministic write/read/check loop over one dedicated collection."""

    def __init__(
        self,
        backend: StateBackend,
        *,
        seed: int = 7,
        operations: int = 100,
        reset: bool = False,
        settle_seconds: float = 1.0,
        workers: int = 1,
        consistency: str = "Strong",
        conflict_every: int = 5,
        readers: int = 0,
        read_mode: str = "insert",
        compact_every: int = 0,
    ):
        if workers < 1:
            raise ValueError("workers must be >= 1")
        if readers < 0:
            raise ValueError("readers must be >= 0")
        if read_mode not in {"insert", "mixed"}:
            raise ValueError(f"unsupported read_mode {read_mode!r}")
        if consistency not in {"Strong", "Session", "Bounded", "Eventually"}:
            raise ValueError(f"unsupported consistency {consistency!r}")
        if conflict_every < 0:
            raise ValueError("conflict_every must be >= 0")
        if readers and consistency != "Strong":
            raise ValueError("read-during-write currently requires consistency=Strong")
        if compact_every < 0:
            raise ValueError("compact_every must be >= 0")
        self.backend = backend
        self.config = backend.config
        self.rng = random.Random(seed)
        self.operations = operations
        self.settle_seconds = settle_seconds
        self.workers = workers
        self.readers = readers
        self.read_mode = read_mode
        self.consistency = consistency
        self.conflict_every = conflict_every
        self.compact_every = compact_every
        self.ledger = StateLedger()
        self.checks = 0
        self.queries = 0
        self.history: list[dict] = []
        self.stats_last: int | None = None
        self.stats_warnings: list[str] = []
        if reset:
            self._reset()
        self._ensure_loaded()
        self._load_ledger()

    # -- collection setup -----------------------------------------------------------------

    def _reset(self) -> None:
        self.backend.reset(self.settle_seconds)

    def _ensure_loaded(self) -> None:
        self.backend.ensure_loaded(self.settle_seconds)

    def _load_ledger(self) -> None:
        rows = self.backend.all_rows(["id", "embedding", "doc_id", "price", "category"])
        self.ledger = StateLedger.from_rows(rows)

    # -- backend helpers ------------------------------------------------------------------

    def _count(self) -> int:
        return self.backend.count()

    def _stats_count(self) -> int:
        return self.backend.stats_count()

    def _search(self, vector: list[float], ids: list[int], limit: int) -> list[int]:
        return self.backend.search(vector, ids, limit)

    def _new_record(self) -> StateRecord:
        row_id = self.ledger.next_id
        # Reserve the id immediately: an insert batch calls this repeatedly before the ledger
        # records are added, and reusing the same id would make the batch overwrite itself.
        self.ledger.next_id = row_id + 1
        vector = tuple(
            self.rng.uniform(-1.0, 1.0) for _ in range(self.config.vector_fields[0].dimension)
        )
        return StateRecord(
            id=row_id,
            vector=self.backend.stored_vector(vector),
            doc_id=self.rng.randrange(30),
            price=self.rng.randrange(1000),
            category=f"state-{self.rng.randrange(13)}",
        )

    # -- operations -----------------------------------------------------------------------

    def _send_insert(self, records: list[StateRecord]) -> None:
        self.backend.insert(records)

    def _send_delete(self, ids: list[int]) -> None:
        if not ids:
            return
        self.backend.delete(ids)

    def _send_upsert(self, record: StateRecord) -> None:
        self.backend.upsert(record)

    def _insert(self, count: int) -> dict:
        records = [self._new_record() for _ in range(count)]
        self._send_insert(records)
        for record in records:
            self.ledger.add(record)
        return {"op": "insert", "ids": [record.id for record in records]}

    def _delete(self, ids: list[int]) -> dict:
        if not ids:
            return {"op": "delete", "ids": []}
        self._send_delete(ids)
        self.ledger.remove(ids)
        return {"op": "delete", "ids": ids}

    def _upsert(self, record: StateRecord) -> dict:
        self._send_upsert(record)
        self.ledger.add(record)
        return {"op": "upsert", "ids": [record.id]}

    def _compact(self) -> dict:
        return self.backend.compact(self.settle_seconds)

    def _reload(self) -> dict:
        return self.backend.reload(self.settle_seconds)

    # -- checks ---------------------------------------------------------------------------

    def _check_once(self) -> None:
        expected_count = len(self.ledger.records)
        actual_count = self._count()
        if actual_count != expected_count:
            raise StateFuzzError(
                f"count mismatch: expected {expected_count}, got {actual_count}"
            )

        all_rows = self.backend.all_rows(["id"], limit=16384)
        distinct = {int(row["id"]) for row in all_rows if isinstance(row.get("id"), int)}
        if len(distinct) != expected_count:
            raise StateFuzzError(
                f"query distinct-id count mismatch: expected {expected_count}, got {len(distinct)}"
            )

        stats = self._stats_count()
        self.stats_last = stats
        if stats and stats < expected_count:
            # get_stats is not consistency-aware and can lag/overcount tombstones. A zero is
            # common on a freshly-created collection and is not a finding; a positive value below
            # the logical count is recorded as a warning, not a hard failure.
            for _ in range(5):
                time.sleep(0.2)
                stats = self._stats_count()
                self.stats_last = stats
                if not stats or stats >= expected_count:
                    break
            if stats and stats < expected_count:
                self.stats_warnings.append(
                    f"stats={stats} below logical={expected_count}"
                )

        alive = self.ledger.alive_ids()
        if alive:
            sample = self.ledger.choose(self.rng, min(5, len(alive)))
            rows = self.backend.rows_by_ids(
                sample,
                ["id", "embedding", "doc_id", "price", "category"],
            )
            by_id = {int(row["id"]): row for row in rows if isinstance(row.get("id"), int)}
            if set(by_id) != set(sample):
                raise StateFuzzError(
                    f"alive visibility mismatch: expected {sorted(sample)}, got {sorted(by_id)}"
                )
            for row_id in sample:
                if not record_matches(self.ledger.records[row_id], by_id[row_id]):
                    raise StateFuzzError(
                        f"field mismatch for id={row_id}: expected {self.ledger.records[row_id]}, "
                        f"got {by_id[row_id]}"
                    )

            record = self.ledger.records[sample[0]]
            searched = self.backend.search(list(record.vector), sample, len(sample))
            if not set(searched).issubset(set(sample)):
                raise StateFuzzError(
                    f"search returned ids outside the ledger sample: {sorted(set(searched) - set(sample))}"
                )

        # Query a few deleted ids (if any) and require them to be absent.
        deleted = [row_id for row_id in range(max(self.ledger.records, default=-1) + 1) if row_id not in self.ledger.records]
        if deleted:
            sample = self.rng.sample(deleted, min(3, len(deleted)))
            rows = self.backend.rows_by_ids(sample, ["id"])
            present = {int(row["id"]) for row in rows if isinstance(row.get("id"), int)}
            if present:
                raise StateFuzzError(f"deleted ids are visible: {sorted(present)}")

    def _check(self) -> None:
        """Check once for Strong, or poll to convergence for the weaker levels.

        REST requests carry no persistent session identifier, so ``Session`` cannot be assumed
        to be read-your-writes across independent requests; it is polled like Bounded/Eventually.
        """
        if self.consistency == "Strong":
            self._check_once()
            self.checks += 1
            return
        deadline = time.monotonic() + max(5.0, self.settle_seconds * 5)
        last: StateFuzzError | None = None
        while time.monotonic() < deadline:
            try:
                self._check_once()
                self.checks += 1
                return
            except StateFuzzError as error:
                last = error
                time.sleep(0.25)
        assert last is not None
        raise last

    # -- run ------------------------------------------------------------------------------

    def run_readers(self) -> dict:
        """Insert while readers continuously query; Strong readers must see every acked insert.

        This is intentionally insert-only: it gives a monotonic snapshot model, so a missing
        acknowledged id or a backwards count is a violation. Delete/upsert read-during-write
        needs interval/linearizability reasoning and is left for the next step.
        """
        self._check()
        initial = set(self.ledger.records)
        acked: dict[int, int] = {row_id: 0 for row_id in initial}
        snapshots: list[ReadSnapshot] = []
        errors: list[str] = []
        guard = Lock()
        stop = Event()

        def reader() -> None:
            while not stop.is_set():
                start_ns = time.monotonic_ns()
                try:
                    ids = self.backend.all_ids(limit=16384)
                except Exception as error:  # reader failures are findings, not test crashes
                    with guard:
                        errors.append(f"reader query failed: {error}")
                    return
                end_ns = time.monotonic_ns()
                ids = frozenset(ids)
                with guard:
                    snapshots.append(ReadSnapshot(start_ns=start_ns, end_ns=end_ns, ids=ids))
                time.sleep(0.01)

        threads = [Thread(target=reader, daemon=True) for _ in range(self.readers)]
        for thread in threads:
            thread.start()
        try:
            for step in range(self.operations):
                records = [self._new_record() for _ in range(self.rng.randint(1, 3))]
                self._send_insert(records)
                ack_ns = time.monotonic_ns()
                for record in records:
                    self.ledger.add(record)
                    acked[record.id] = ack_ns
                self.history.append(
                    {"op": "read-during-write-insert", "step": step, "ids": [r.id for r in records]}
                )
        finally:
            stop.set()
            for thread in threads:
                thread.join(timeout=5)

        if errors:
            raise StateFuzzError("; ".join(errors[:3]))
        violations = check_read_snapshots(snapshots, initial, acked)
        if violations:
            raise StateFuzzError("; ".join(violations[:3]))
        self.checks += 1
        self._check()
        return {
            "collection": self.config.collection,
            "operations": self.operations,
            "workers": self.workers,
            "readers": self.readers,
            "consistency": self.consistency,
            "conflict_every": 0,
            "compact_every": 0,
            "checks": self.checks,
            "alive": len(self.ledger.records),
            "read_snapshots": len(snapshots),
            "read_violations": 0,
            "stats_last": self.stats_last,
            "stats_warnings": self.stats_warnings,
            "history": self.history,
        }

    def _snapshot_rows(self) -> dict[int, tuple[int, int, str]]:
        rows = self.backend.all_rows(["id", "doc_id", "price", "category"], limit=16384)
        return {
            int(row["id"]): (
                int(row.get("doc_id", 0)),
                int(row.get("price", 0)),
                str(row.get("category", "")),
            )
            for row in rows
            if isinstance(row.get("id"), int)
        }

    def _state_rows(self) -> dict[int, tuple[int, int, str]]:
        return {
            row_id: (record.doc_id, record.price, record.category)
            for row_id, record in self.ledger.records.items()
        }

    def run_mixed_readers(self) -> dict:
        """Read-during-write for insert + delete + upsert, checked against prefix states."""
        self._check()
        states: list[dict[int, tuple[int, int, str]]] = [self._state_rows()]
        events: list[tuple[int, int]] = []
        snapshots: list[ReadSnapshot] = []
        errors: list[str] = []
        guard = Lock()
        stop = Event()

        def reader() -> None:
            while not stop.is_set():
                start_ns = time.monotonic_ns()
                try:
                    rows = self._snapshot_rows()
                except Exception as error:
                    with guard:
                        errors.append(f"reader query failed: {error}")
                    return
                end_ns = time.monotonic_ns()
                with guard:
                    snapshots.append(
                        ReadSnapshot(
                            start_ns=start_ns,
                            end_ns=end_ns,
                            ids=frozenset(rows),
                            rows=rows,
                        )
                    )
                time.sleep(0.01)

        threads = [Thread(target=reader, daemon=True) for _ in range(self.readers)]
        for thread in threads:
            thread.start()
        try:
            for step in range(self.operations):
                start_ns = time.monotonic_ns()
                choice = self.rng.random()
                if choice < 0.40:
                    action = "insert"
                    record = self._insert(self.rng.randint(1, 3))
                elif choice < 0.65:
                    action = "delete"
                    record = self._delete(self.ledger.choose(self.rng, self.rng.randint(1, 3)))
                else:
                    action = "upsert"
                    if self.ledger.records and self.rng.random() < 0.5:
                        base = self.ledger.records[self.rng.choice(self.ledger.alive_ids())]
                        record = self._upsert(
                            replace(
                                base,
                                vector=self.backend.stored_vector(
                                    tuple(self.rng.uniform(-1.0, 1.0) for _ in base.vector)
                                ),
                                price=self.rng.randrange(1000),
                                category=f"state-{self.rng.randrange(13)}",
                            )
                        )
                    else:
                        record = self._upsert(self._new_record())
                ack_ns = time.monotonic_ns()
                events.append((start_ns, ack_ns))
                states.append(self._state_rows())
                record["step"] = step
                record["op"] = f"mixed-{action}"
                self.history.append(record)
        finally:
            stop.set()
            for thread in threads:
                thread.join(timeout=5)

        if errors:
            raise StateFuzzError("; ".join(errors[:3]))
        violations = check_mixed_reads(snapshots, states, events)
        if violations:
            raise StateFuzzError("; ".join(violations[:3]))
        self.checks += 1
        self._check()
        return {
            "collection": self.config.collection,
            "operations": self.operations,
            "workers": self.workers,
            "readers": self.readers,
            "read_mode": "mixed",
            "consistency": self.consistency,
            "conflict_every": 0,
            "compact_every": 0,
            "checks": self.checks,
            "alive": len(self.ledger.records),
            "read_snapshots": len(snapshots),
            "read_violations": 0,
            "stats_last": self.stats_last,
            "stats_warnings": self.stats_warnings,
            "history": self.history,
        }

    def _conflict_round(self) -> dict:
        """Two concurrent upserts of the same id must resolve to exactly one full version."""
        if not self.ledger.records:
            self._insert(1)
        base = self.ledger.records[self.rng.choice(self.ledger.alive_ids())]
        variant_a = replace(
            base,
            vector=self.backend.stored_vector(tuple(value + 1.0 for value in base.vector)),
            price=base.price + 100,
            category="conflict-a",
        )
        variant_b = replace(
            base,
            vector=self.backend.stored_vector(tuple(value - 1.0 for value in base.vector)),
            price=base.price + 200,
            category="conflict-b",
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(self._send_upsert, variant_a),
                pool.submit(self._send_upsert, variant_b),
            ]
            for future in futures:
                future.result()

        rows = self.backend.rows_by_ids(
            [base.id],
            ["id", "embedding", "doc_id", "price", "category"],
        )
        deadline = time.monotonic() + max(5.0, self.settle_seconds * 5)
        matches: list[StateRecord] = []
        while True:
            if len(rows) == 1:
                row = rows[0]
                matches = [variant for variant in (variant_a, variant_b) if record_matches(variant, row)]
                if len(matches) == 1:
                    break
            if time.monotonic() >= deadline:
                detail = rows[0] if len(rows) == 1 else f"{len(rows)} rows"
                raise StateFuzzError(
                    f"conflicting upserts did not resolve to a full version for id={base.id}: {detail}"
                )
            time.sleep(0.25)
            rows = self.backend.rows_by_ids(
                [base.id],
                ["id", "embedding", "doc_id", "price", "category"],
            )
        self.ledger.records[base.id] = matches[0]
        return {
            "op": "conflict-upsert",
            "id": base.id,
            "resolved_price": matches[0].price,
            "resolved_category": matches[0].category,
        }

    def _concurrent_round(self) -> dict:
        """Send one round of disjoint writes in parallel, then commit and check.

        Reads are deliberately after the barrier: this tests concurrent write handling and
        post-barrier visibility. Read-during-write linearizability is a separate, stronger
        experiment and is not claimed here.
        """
        plans: list[tuple[str, object]] = []
        reserved: set[int] = set()
        for _ in range(self.workers):
            choice = self.rng.random()
            if choice < 0.40:
                plans.append(("insert", [self._new_record()]))
            elif choice < 0.65:
                available = [row_id for row_id in self.ledger.alive_ids() if row_id not in reserved]
                if available:
                    ids = self.rng.sample(available, 1)
                    reserved.update(ids)
                    plans.append(("delete", ids))
                else:
                    plans.append(("insert", [self._new_record()]))
            elif choice < 0.85:
                available = [row_id for row_id in self.ledger.alive_ids() if row_id not in reserved]
                if available and self.rng.random() < 0.5:
                    base = self.ledger.records[self.rng.choice(available)]
                    reserved.add(base.id)
                    plans.append(
                        (
                            "upsert",
                            replace(
                                base,
                                vector=self.backend.stored_vector(
                                    tuple(self.rng.uniform(-1.0, 1.0) for _ in base.vector)
                                ),
                                price=self.rng.randrange(1000),
                                category=f"state-{self.rng.randrange(13)}",
                            ),
                        )
                    )
                else:
                    plan = self._new_record()
                    reserved.add(plan.id)
                    plans.append(("upsert", plan))
            else:
                plans.append(("read-only", None))

        def send(plan: tuple[str, object]) -> None:
            kind, value = plan
            if kind == "insert":
                self._send_insert(value)
            elif kind == "delete":
                self._send_delete(value)
            elif kind == "upsert":
                self._send_upsert(value)

        writes = [plan for plan in plans if plan[0] != "read-only"]
        with ThreadPoolExecutor(max_workers=max(1, len(writes))) as pool:
            futures = [pool.submit(send, plan) for plan in writes]
            for future in futures:
                future.result()

        for kind, value in writes:
            if kind == "insert":
                for record in value:
                    self.ledger.add(record)
            elif kind == "upsert":
                self.ledger.add(value)
            elif kind == "delete":
                self.ledger.remove(value)
        def plan_ids(kind: str, value: object) -> list[int]:
            if kind == "delete":
                return value
            if kind == "insert":
                return [record.id for record in value]
            if kind == "upsert":
                return [value.id]
            return []

        return {
            "op": "concurrent",
            "workers": self.workers,
            "plans": [{"op": kind, "ids": plan_ids(kind, value)} for kind, value in plans],
        }

    def run_interleaved(
        self,
        query_fn: Callable[[StateLedger], str | None],
        queries_per_step: int = 1,
    ) -> dict:
        """One write, then one generated read against the ledger, repeated.

        This is the main-flow bridge: ``query_fn`` runs the normal generated query on the state
        collection and returns a violation string (or ``None``). The ledger check still owns
        field/count verification; this method adds the query/write interleaving.
        """
        if queries_per_step < 1:
            raise ValueError("queries_per_step must be >= 1")
        self._check()
        for step in range(self.operations):
            if self.workers > 1:
                if self.conflict_every and step % self.conflict_every == self.conflict_every - 1:
                    record = self._conflict_round()
                else:
                    record = self._concurrent_round()
            else:
                choice = self.rng.random()
                if choice < 0.40:
                    record = self._insert(self.rng.randint(1, 3))
                elif choice < 0.65:
                    record = self._delete(self.ledger.choose(self.rng, self.rng.randint(1, 3)))
                elif choice < 0.85:
                    if self.ledger.records and self.rng.random() < 0.5:
                        base = self.ledger.records[self.rng.choice(self.ledger.alive_ids())]
                        record = self._upsert(
                            replace(
                                base,
                                vector=self.backend.stored_vector(
                                    tuple(self.rng.uniform(-1.0, 1.0) for _ in base.vector)
                                ),
                                price=self.rng.randrange(1000),
                                category=f"state-{self.rng.randrange(13)}",
                            )
                        )
                    else:
                        record = self._upsert(self._new_record())
                elif choice < 0.90:
                    record = self._reload()
                else:
                    record = {"op": "read-only"}
            record["step"] = step
            self.history.append(record)
            self._check()
            for query_index in range(queries_per_step):
                error = query_fn(self.ledger)
                self.queries += 1
                if error:
                    raise StateFuzzError(f"step {step} query {query_index}: {error}")
        return {
            "collection": self.config.collection,
            "operations": self.operations,
            "workers": self.workers,
            "consistency": self.consistency,
            "conflict_every": self.conflict_every,
            "compact_every": self.compact_every,
            "checks": self.checks,
            "queries": self.queries,
            "stats_last": self.stats_last,
            "stats_warnings": self.stats_warnings,
            "alive": len(self.ledger.records),
            "history": self.history,
        }

    def run(self) -> dict:
        if self.readers:
            if self.read_mode == "mixed":
                return self.run_mixed_readers()
            return self.run_readers()
        self._check()
        for step in range(self.operations):
            if self.compact_every and step % self.compact_every == self.compact_every - 1:
                record = self._compact()
            elif self.workers > 1:
                if self.conflict_every and step % self.conflict_every == self.conflict_every - 1:
                    record = self._conflict_round()
                else:
                    record = self._concurrent_round()
            else:
                choice = self.rng.random()
                if choice < 0.40:
                    record = self._insert(self.rng.randint(1, 3))
                elif choice < 0.65:
                    record = self._delete(self.ledger.choose(self.rng, self.rng.randint(1, 3)))
                elif choice < 0.85:
                    if self.ledger.records and self.rng.random() < 0.5:
                        base = self.ledger.records[self.rng.choice(self.ledger.alive_ids())]
                        record = self._upsert(
                            replace(
                                base,
                                vector=self.backend.stored_vector(
                                    tuple(self.rng.uniform(-1.0, 1.0) for _ in base.vector)
                                ),
                                price=self.rng.randrange(1000),
                                category=f"state-{self.rng.randrange(13)}",
                            )
                        )
                    else:
                        record = self._upsert(self._new_record())
                elif choice < 0.90:
                    record = self._reload()
                else:
                    record = {"op": "read-only"}
            record["step"] = step
            self.history.append(record)
            try:
                self._check()
            except StateFuzzError as error:
                raise StateFuzzError(f"step {step} after {record}: {error}") from error
        return {
            "collection": self.config.collection,
            "operations": self.operations,
            "workers": self.workers,
            "consistency": self.consistency,
            "conflict_every": self.conflict_every,
            "compact_every": self.compact_every,
            "checks": self.checks,
            "stats_last": self.stats_last,
            "stats_warnings": self.stats_warnings,
            "alive": len(self.ledger.records),
            "history": self.history,
        }
