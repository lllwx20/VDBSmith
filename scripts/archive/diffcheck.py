"""Small differential primitives for lifecycle and nq block probes.

Both probes ask the same question in different words: a logically identical answer must survive
a lifecycle transition (nq=1 blocks) or be equal to the concatenation of the same vectors sent
one at a time (nq>1). Keeping the comparison here makes the scripts replayable and unit-testable
without a live server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Snapshot:
    """A successful row answer, reduced to the ids and scores the differential needs."""

    name: str
    rows: tuple[dict[str, Any], ...]
    code: int = 0
    message: str | None = None

    @classmethod
    def from_payload(cls, name: str, payload: dict[str, Any]) -> "Snapshot":
        data = payload.get("data")
        rows = tuple(row for row in data if isinstance(row, dict)) if isinstance(data, list) else ()
        return cls(
            name=name,
            rows=rows,
            code=int(payload.get("code", 0)),
            message=payload.get("message"),
        )

    def ids(self) -> list[Any]:
        return [row.get("id") for row in self.rows]

    def score_map(self) -> dict[Any, float]:
        result: dict[Any, float] = {}
        for row in self.rows:
            value = row.get("distance", row.get("score"))
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            result[row.get("id")] = float(value)
        return result


@dataclass
class Comparison:
    before: Snapshot
    after: Snapshot
    missing: tuple[Any, ...] = ()
    extra: tuple[Any, ...] = ()
    duplicates_before: tuple[Any, ...] = ()
    duplicates_after: tuple[Any, ...] = ()
    max_score_delta: float | None = None
    order_changed: bool = False
    error: str | None = None
    tolerance: float = 1e-6

    @property
    def ok(self) -> bool:
        return (
            self.error is None
            and not self.missing
            and not self.extra
            and not self.duplicates_before
            and not self.duplicates_after
            and (self.max_score_delta is None or self.max_score_delta <= self.tolerance)
        )


def _duplicates(rows: tuple[dict[str, Any], ...]) -> tuple[Any, ...]:
    seen: set[Any] = set()
    repeated: list[Any] = []
    for row in rows:
        value = row.get("id")
        if value in seen:
            repeated.append(value)
        seen.add(value)
    return tuple(repeated)


def compare_snapshots(before: Snapshot, after: Snapshot, tolerance: float = 1e-6) -> Comparison:
    """Compare id sets and scores; ordering is reported but not itself a failure."""
    left_ids = set(before.ids())
    right_ids = set(after.ids())
    left_scores = before.score_map()
    right_scores = after.score_map()
    common = sorted(set(left_scores) & set(right_scores), key=repr)
    deltas = [abs(left_scores[key] - right_scores[key]) for key in common]
    return Comparison(
        before=before,
        after=after,
        missing=tuple(sorted(left_ids - right_ids, key=repr)),
        extra=tuple(sorted(right_ids - left_ids, key=repr)),
        duplicates_before=_duplicates(before.rows),
        duplicates_after=_duplicates(after.rows),
        max_score_delta=max(deltas) if deltas else None,
        order_changed=before.ids() != after.ids(),
        error=None if before.code == 0 and after.code == 0 else f"codes {before.code}/{after.code}",
        tolerance=tolerance,
    )


def split_blocks(rows: tuple[dict[str, Any], ...], nq: int) -> list[tuple[dict[str, Any], ...]] | None:
    """Split a flat nq response, or return ``None`` when the rows do not divide evenly."""
    if nq < 1 or len(rows) % nq:
        return None
    size = len(rows) // nq
    return [rows[index * size : (index + 1) * size] for index in range(nq)]


def compare_nq(
    batch: Snapshot,
    singles: tuple[Snapshot, ...],
    tolerance: float = 1e-6,
) -> list[Comparison]:
    """Compare every block of one nq request with the same query sent alone."""
    nq = len(singles)
    blocks = split_blocks(batch.rows, nq)
    if blocks is None:
        return [
            Comparison(
                before=batch,
                after=singles[0] if singles else batch,
                error=f"{len(batch.rows)} rows cannot be split into {nq} blocks",
            )
        ]
    return [
        compare_snapshots(Snapshot(name=f"batch[{index}]", rows=block), single, tolerance=tolerance)
        for index, (block, single) in enumerate(zip(blocks, singles))
    ]


def aggregate_comparison(comparisons: list[Comparison]) -> dict[str, Any]:
    """A compact JSON-serializable summary for the probe reports."""
    failures = [item for item in comparisons if not item.ok]
    return {
        "checks": len(comparisons),
        "failures": len(failures),
        "order_changed": sum(1 for item in comparisons if item.order_changed),
        "max_score_delta": max(
            (item.max_score_delta for item in comparisons if item.max_score_delta is not None),
            default=None,
        ),
        "failed": [
            {
                "before": item.before.name,
                "after": item.after.name,
                "missing": list(item.missing[:10]),
                "extra": list(item.extra[:10]),
                "duplicates": list((*item.duplicates_before, *item.duplicates_after)[:10]),
                "max_score_delta": item.max_score_delta,
                "order_changed": item.order_changed,
                "error": item.error,
            }
            for item in failures
        ],
    }
