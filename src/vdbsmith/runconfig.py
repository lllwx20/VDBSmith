"""Run settings loaded from one JSON file, so a workload is declared once.

The command line still wins for a one-off override, but the settings that describe *what a run
does* -- phase, seed, count, send/profile, the family rates and the archive directory -- can live
in a file instead of a dozen flags. The file is deliberately separate from the Milvus data config
(``milvus_config*.json``): that one describes the collection and how to seed it, this one describes
one workload against it.

Example (``run_config.example.json``)::

    {
      "config": "milvus_config_m1.json",
      "phase": "random",
      "count": 200,
      "seed": 2026,
      "profile": true,
      "send": true,
      "mutate_rate": 0.4,
      "queue_size": 0,
      "scalar_query_rate": 0.3,
      "query_agg_rate": 0.5,
      "expr_param_rate": 0.5,
      "output_dir": "output/p0-all"
    }

Precedence, from strongest to weakest: an explicit command-line flag, the run-config value, the
built-in default. Unknown keys are refused rather than ignored, because a typo in a rate name
would otherwise silently leave that family at zero.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from .models import Phase


@dataclass(frozen=True)
class RunConfig:
    """One workload's settings; every field is optional and ``None`` means "not set here"."""

    # -- backend / data ----------------------------------------------------------------
    vdb: str | None = None
    config: str | None = None
    collection: str | None = None
    vector_field: str | None = None
    dimension: int | None = None
    metric: str | None = None
    scalar_fields: dict[str, str] | None = None
    output_fields: list[str] | None = None
    search_params: dict[str, Any] | None = None

    # -- run shape ---------------------------------------------------------------------
    phase: str | None = None
    count: int | None = None
    seed: int | None = None
    target: str | None = None
    send: bool | None = None
    profile: bool | None = None
    coverage_file: str | None = None
    output_dir: str | None = None
    errors_only: bool | None = None
    #: Suppress the full outcome JSON on stdout; the archive and summary are unchanged.
    quiet: bool | None = None
    scheduling: bool | None = None
    #: Share of iterations that mutate a query from the sent-query queue (0.4 = 60/40).
    mutate_rate: float | None = None
    #: Maximum number of sent queries the FIFO queue keeps; 0 keeps every one.
    queue_size: int | None = None
    #: Run native backend feature probes alongside the fuzz workload.
    feature_probes: bool | None = None
    #: Number of stateful write/read operations to run as a separate stage in the same invocation.
    stateful_ops: int | None = None
    #: Generated read queries per stateful write step; 0 keeps the original statefuzz loop.
    stateful_queries: int | None = None
    #: Concurrent writers in the interleaved stateful stage.
    stateful_workers: int | None = None
    #: Run a same-id conflicting upsert round every N stateful steps; 0 disables it.
    stateful_conflict_every: int | None = None
    state_config: str | None = None
    row_count: int | None = None

    # -- family rates ------------------------------------------------------------------
    scalar_query_rate: float | None = None
    query_agg_rate: float | None = None
    expr_param_rate: float | None = None
    search_agg_rate: float | None = None
    analyzer_rate: float | None = None
    fts_rate: float | None = None
    facet_rate: float | None = None
    facet_filter_rate: float | None = None
    facet_exact_rate: float | None = None
    negative_rate: float | None = None
    selectivity_rate: float | None = None
    text_match_rate: float | None = None
    literal_chaos_rate: float | None = None
    search_chaos_rate: float | None = None
    json_array_rate: float | None = None
    lifecycle_rate: float | None = None
    lifecycle_gc_wait: float | None = None
    lifecycle_settle: float | None = None
    group_rate: float | None = None
    hybrid_rate: float | None = None
    reversed_range_rate: float | None = None
    #: Settings that only a scene run uses: the schema variant, the seeding shape and the
    #: collection prefix. Grouped under one key so the run's own knobs stay flat.
    scene: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "RunConfig":
        """Parse and validate one JSON object, naming the offending key on failure."""
        if not isinstance(data, dict):
            raise ValueError("the run config must be a JSON object")
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(
                f"unknown run-config key(s): {', '.join(unknown)}; allowed: {', '.join(sorted(allowed))}"
            )
        values = dict(data)
        _require_strings(values, ("vdb", "config", "collection", "vector_field", "metric",
                                  "target", "coverage_file", "output_dir"))
        _require_bools(values, ("send", "profile", "errors_only", "scheduling"))
        _require_ints(values, ("dimension", "count", "seed", "row_count", "queue_size"))
        _require_rates(values, (
            "mutate_rate", "scalar_query_rate", "query_agg_rate", "expr_param_rate",
            "search_agg_rate", "analyzer_rate", "fts_rate", "facet_rate", "facet_filter_rate", "facet_exact_rate", "negative_rate",
            "selectivity_rate", "text_match_rate", "literal_chaos_rate",
            "search_chaos_rate", "json_array_rate", "lifecycle_rate", "group_rate", "hybrid_rate",
            "reversed_range_rate",
        ))
        if "phase" in values and values["phase"] not in {phase.value for phase in Phase}:
            raise ValueError(
                f"phase must be one of {', '.join(phase.value for phase in Phase)}, got {values['phase']!r}"
            )
        if values.get("dimension") is not None and values["dimension"] < 1:
            raise ValueError("dimension must be positive")
        if values.get("scene") is not None:
            if not isinstance(values["scene"], dict):
                raise ValueError("scene must be a JSON object")
            allowed_scene = {
                "schema_variant", "rows", "batch", "prefix", "keep", "sweep", "flush_batches",
            }
            unknown_scene = sorted(set(values["scene"]) - allowed_scene)
            if unknown_scene:
                raise ValueError(
                    f"unknown scene key(s): {', '.join(unknown_scene)}; "
                    f"allowed: {', '.join(sorted(allowed_scene))}"
                )
        if values.get("count") is not None and values["count"] < 0:
            raise ValueError("count must be non-negative")
        if values.get("row_count") is not None and values["row_count"] < 0:
            raise ValueError("row_count must be non-negative")
        if values.get("queue_size") is not None and values["queue_size"] < 0:
            raise ValueError("queue_size must be non-negative")
        scalar_fields = values.get("scalar_fields")
        if scalar_fields is not None:
            if not isinstance(scalar_fields, dict) or not all(
                isinstance(name, str) and isinstance(kind, str) for name, kind in scalar_fields.items()
            ):
                raise ValueError("scalar_fields must be an object of field name -> type string")
        output_fields = values.get("output_fields")
        if output_fields is not None:
            if not isinstance(output_fields, list) or not all(isinstance(item, str) for item in output_fields):
                raise ValueError("output_fields must be an array of strings")
        if values.get("search_params") is not None and not isinstance(values["search_params"], dict):
            raise ValueError("search_params must be a JSON object")
        return cls(**values)

    @classmethod
    def from_file(cls, path: str | Path) -> "RunConfig":
        """Read a config file, tolerating the UTF-8 BOM Windows editors emit."""
        try:
            text = Path(path).read_text(encoding="utf-8-sig")
        except OSError as error:
            raise ValueError(f"cannot read {path}: {error}") from error
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not valid JSON ({error})") from error
        return cls.from_dict(data)


def _require_strings(values: dict[str, Any], names: tuple[str, ...]) -> None:
    for name in names:
        if name in values and not isinstance(values[name], str):
            raise ValueError(f"{name} must be a string, got {type(values[name]).__name__}")


def _require_bools(values: dict[str, Any], names: tuple[str, ...]) -> None:
    for name in names:
        if name in values and not isinstance(values[name], bool):
            raise ValueError(f"{name} must be true or false, got {type(values[name]).__name__}")


def _require_ints(values: dict[str, Any], names: tuple[str, ...]) -> None:
    for name in names:
        if name in values and (isinstance(values[name], bool) or not isinstance(values[name], int)):
            raise ValueError(f"{name} must be an integer, got {type(values[name]).__name__}")


def _require_rates(values: dict[str, Any], names: tuple[str, ...]) -> None:
    for name in names:
        if name not in values:
            continue
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{name} must be a number, got {type(value).__name__}")
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be within [0, 1], got {value}")
