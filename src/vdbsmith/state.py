"""Description of pre-existing database state and its queryable schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# How many distinct values per column are kept. A high-cardinality column is sampled evenly
# rather than truncated at the front, so the kept values still span the column's range.
COLUMN_VALUE_LIMIT = 512


@dataclass(frozen=True)
class ColumnProfile:
    """What a bounded read of one scalar column showed.

    The generator uses this to draw filter literals that *mean* something: a value that exists,
    one just outside the observed range, and one that is absent are three different experiments,
    and a blind value pool cannot tell them apart. ``minimum``/``maximum`` stay ``None`` for
    types without a useful order (booleans).

    ``counts`` maps each observed value to how often the sample held it; for a grouping field
    it is the per-group cardinality the strict group-size checks need, and it is exact when the
    sample covered the whole collection. For an array column it is the element multiset (``array``
    is true and the sum can exceed ``sampled``); explicit nulls are counted in ``nulls`` and never
    appear in ``counts``.
    """

    field: str
    values: tuple[Any, ...] = ()
    minimum: Any | None = None
    maximum: Any | None = None
    distinct: int = 0
    sampled: int = 0
    counts: dict[Any, int] = field(default_factory=dict)
    #: Explicit nulls/missing values seen; they are excluded from ``counts`` and from facet buckets.
    nulls: int = 0
    #: Whether the column held arrays and ``counts`` is an element multiset (sum may exceed rows).
    array: bool = False


@dataclass(frozen=True)
class TextProfile:
    """The analysed contents of one text field, when a run profiled them.

    ``token_ids`` maps each analysed token to the ids of the documents that contain it (the
    document frequency set the FTS oracle compares against). ``id_tokens`` keeps the per-document
    token sequence for the later TEXT_MATCH/position checks. Produced by ``run_analyzer`` on the
    field itself, so it uses exactly the analyzer the BM25 index uses (measured, §3.11).
    """

    field: str
    sparse_field: str
    documents: int = 0
    token_ids: dict[str, frozenset[int]] = field(default_factory=dict)
    id_tokens: dict[int, tuple[str, ...]] = field(default_factory=dict)

    def union(self, tokens: tuple[str, ...] | list[str]) -> frozenset[int]:
        """Ids of the documents containing at least one of ``tokens`` (BM25 is a union)."""
        found: set[int] = set()
        for token in tokens:
            found.update(self.token_ids.get(token, frozenset()))
        return frozenset(found)


def summarize_columns(
    fields: tuple[str, ...] | list[str],
    rows: list[dict[str, Any]],
    value_limit: int = COLUMN_VALUE_LIMIT,
    array_fields: dict[str, str] | None = None,
) -> dict[str, ColumnProfile]:
    """Summarise ``rows`` into one :class:`ColumnProfile` per requested field.

    Pure: no connection and no schema knowledge beyond the field names, so it is unit-testable
    and reusable by any backend whose read API can return raw rows. ``array_fields`` names columns
    whose value is a list; their ``counts`` maps each element to its occurrence count (so the sum
    can exceed the row count), while nulls stay out of the buckets and are counted separately.
    """
    array_fields = array_fields or {}
    profiles: dict[str, ColumnProfile] = {}
    for name in fields:
        is_array = name in array_fields
        seen: dict[Any, None] = {}
        counts: dict[Any, int] = {}
        sampled = 0
        nulls = 0
        for row in rows:
            if not isinstance(row, dict) or name not in row:
                continue
            sampled += 1
            value = row[name]
            if value is None:
                nulls += 1
                continue
            elements = value if is_array and isinstance(value, list) else (value,)
            for element in elements:
                if element is None:
                    nulls += 1
                    continue
                try:
                    seen.setdefault(element, None)
                    counts[element] = counts.get(element, 0) + 1
                except TypeError:
                    # An unhashable value in a scalar column cannot become a filter literal;
                    # skipping it beats failing the whole profile.
                    continue
        values = tuple(seen)
        if len(values) > value_limit:
            step = len(values) / value_limit
            values = tuple(values[int(index * step)] for index in range(value_limit))
        ordinal = bool(values) and not is_array and (
            all(isinstance(value, int) and not isinstance(value, bool) for value in values)
            or all(isinstance(value, str) for value in values)
        )
        profiles[name] = ColumnProfile(
            field=name,
            values=values,
            minimum=min(seen) if ordinal else None,
            maximum=max(seen) if ordinal else None,
            distinct=len(seen),
            sampled=sampled,
            counts=counts,
            nulls=nulls,
            array=is_array,
        )
    return profiles


@dataclass(frozen=True)
class StateProfile:
    collection: str
    vector_fields: dict[str, int]
    metric: str = "COSINE"
    search_params: dict = field(default_factory=dict)
    scalar_fields: dict[str, str] = field(default_factory=dict)
    #: Declared JSON columns and Array columns (name -> element type), when the target has them.
    json_fields: tuple[str, ...] = ()
    #: Facetable leaf paths inside JSON columns (path -> type).
    json_paths: dict[str, str] = field(default_factory=dict)
    #: UUID-valued columns, stored/indexed as UUID but faceted as string buckets.
    uuid_fields: tuple[str, ...] = ()
    #: Nested array-of-object paths, e.g. ``items[].kind`` -> ``string``.
    object_array_paths: dict[str, str] = field(default_factory=dict)
    array_fields: dict[str, str] = field(default_factory=dict)
    output_fields: tuple[str, ...] = ()
    indexes: tuple[str, ...] = ()
    row_count: int = 100
    # Observed column contents, when a run profiled the target. Empty means "unknown", which the
    # generator treats as "draw from the static pools" rather than "the column holds nothing".
    columns: dict[str, ColumnProfile] = field(default_factory=dict)
    # Per-vector-field metric, for schemas whose fields sort differently (hybrid sub-requests
    # need the right one). A field absent from this map uses ``metric``.
    vector_metrics: dict[str, str] = field(default_factory=dict)
    # Vector fields that take *text* query data (BM25 function fields, measured on Milvus 3.0.3:
    # their query data must be a string). Hybrid sub-requests draw text for these.
    text_vector_fields: frozenset[str] = frozenset()
    # Analysed VarChar fields, when the schema/config declares them. They are valid ``fieldName``
    # targets for the analyzer family; a query uses the field's own analyzer.
    text_fields: tuple[str, ...] = ()
    #: Analysed source field -> the sparse field its BM25 function writes.
    text_sources: dict[str, str] = field(default_factory=dict)
    #: Whether ``text_sources`` names the payload field itself (Qdrant BM25) rather than a
    #: function-generated sparse vector field (Milvus).
    text_sources_are_fields: bool = False
    #: Analysed fields with ``enable_match=True``; only these may carry TEXT_MATCH/PHRASE_MATCH.
    match_fields: tuple[str, ...] = ()
    #: Profiled token index per source field (empty means "not profiled", which silences the FTS
    #: checks rather than guessing).
    text_profiles: dict[str, TextProfile] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.collection:
            raise ValueError("collection must not be empty")
        if not self.vector_fields:
            raise ValueError("at least one vector field and dimension are required")
        if any(dimension < 1 for dimension in self.vector_fields.values()):
            raise ValueError("vector dimensions must be positive")
        if self.row_count < 0:
            raise ValueError("row_count must be non-negative")
        for name, profile in self.columns.items():
            if (
                name not in self.scalar_fields
                and name not in self.array_fields
                and name not in self.json_paths
                and name not in self.uuid_fields
                and name not in self.object_array_paths
            ):
                raise ValueError(f"column profile for undeclared scalar/array/JSON/UUID field: {name!r}")
            if profile.field != name:
                raise ValueError(f"column profile {name!r} describes field {profile.field!r}")
        for name in self.vector_metrics:
            if name not in self.vector_fields:
                raise ValueError(f"metric declared for undeclared vector field: {name!r}")
        overlap = set(self.text_vector_fields) & set(self.vector_fields)
        if overlap:
            raise ValueError(f"fields cannot be both dense-drawn and text-drawn: {sorted(overlap)}")
        overlap = set(self.text_fields) & set(self.vector_fields)
        if overlap:
            raise ValueError(f"fields cannot be both dense-drawn and analysed: {sorted(overlap)}")
        for source, sparse in self.text_sources.items():
            if source not in self.text_fields:
                raise ValueError(f"text source {source!r} is not a declared text field")
            if sparse not in self.text_vector_fields:
                if not (self.text_sources_are_fields and sparse == source):
                    raise ValueError(f"text source {source!r} points at undeclared sparse field {sparse!r}")
        for source, profile in self.text_profiles.items():
            if source not in self.text_fields:
                raise ValueError(f"text profile for undeclared text field {source!r}")
            if profile.field != source:
                raise ValueError(f"text profile {source!r} describes field {profile.field!r}")
        for field_name in self.match_fields:
            if field_name not in self.text_fields:
                raise ValueError(f"match field {field_name!r} is not a declared text field")
