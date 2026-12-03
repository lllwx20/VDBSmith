"""FIFO queue of every query the fuzzer has sent.

The queue is deliberately simpler than the old novelty corpus: it records *all* dispatched queries
(not only the ones that discovered a new feature), in send order, and hands them back in that same
order.  That is the seed pool for the mutation rules.

Two properties make the queue easy to evolve later:

* **One selection point.** :meth:`SentQueryQueue.choose` is the only place that decides which query
  to mutate.  A future metric-based weighting can replace that method (or add a weighted variant)
  without touching the engine or the mutation registry.
* **FIFO storage.** New entries are appended, and ``choose`` rotates the oldest entry to the back
  after handing it out, so a run walks the queue round-robin in send order instead of repeatedly
  mutating the same query.  ``max_size=0`` keeps every sent query; a positive size evicts the
  oldest entry first.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from .models import QuerySpec


@dataclass
class SentEntry:
    """One distinct query that was dispatched, plus the little the fuzzer tracks about it."""

    query: QuerySpec
    sequence: int
    sends: int = 1
    picks: int = 0
    last_code: Any = None
    accepted: bool | None = None


class SentQueryQueue:
    def __init__(self, max_size: int = 0):
        if max_size < 0:
            raise ValueError("max_size must be non-negative")
        self.max_size = max_size
        self.entries: deque[SentEntry] = deque()
        self._by_id: dict[str, SentEntry] = {}
        self.recorded = 0
        self.repeats = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, query_id: str) -> bool:
        return query_id in self._by_id

    def record(self, query: QuerySpec, result: Any = None) -> bool:
        """Record one dispatched query; return whether it was a new entry.

        A query that was sent more than once (the same content-derived ``query_id``) keeps its
        original FIFO position and only updates its counters: the queue is a queue of queries, not
        a log of sends.
        """
        if not query.query_id:
            raise ValueError("a sent query must have a query_id")
        code = getattr(result, "vdb_code", None) if result is not None else None
        accepted = bool(getattr(result, "succeeded", False)) if result is not None else None
        existing = self._by_id.get(query.query_id)
        if existing is not None:
            existing.sends += 1
            existing.last_code = code
            existing.accepted = accepted
            self.repeats += 1
            return False
        entry = SentEntry(
            query=query,
            sequence=self.recorded,
            last_code=code,
            accepted=accepted,
        )
        self.recorded += 1
        self.entries.append(entry)
        self._by_id[query.query_id] = entry
        if self.max_size and len(self.entries) > self.max_size:
            evicted = self.entries.popleft()
            self._by_id.pop(evicted.query.query_id, None)
            self.evictions += 1
        return True

    def choose(self, predicate: Callable[[SentEntry], bool] | None = None) -> SentEntry | None:
        """The next eligible FIFO entry, rotated to the back; ``None`` when none is eligible.

        With no predicate this is the plain FIFO round-robin.  The engine passes a predicate that
        excludes negative probes: their expected refusal depends on the exact invalid shape, so
        mutating one (or carrying its stale ``negative`` metadata into a different shape) would
        produce a false positive.  A full pass over the queue is made before giving up, and the
        relative order is preserved.
        """
        if not self.entries:
            return None
        for _ in range(len(self.entries)):
            entry = self.entries.popleft()
            self.entries.append(entry)
            if predicate is None or predicate(entry):
                entry.picks += 1
                return entry
        return None

    def stats(self) -> dict[str, int]:
        return {
            "size": len(self.entries),
            "recorded": self.recorded,
            "unique": len(self._by_id),
            "repeats": self.repeats,
            "evictions": self.evictions,
        }
