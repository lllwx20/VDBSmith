"""Backend-neutral dataset description and deterministic row generation.

A backend's config used to be ``MilvusSetupConfig``: connection fields and a dataset block in one
dataclass. The dataset half is not Milvus-specific -- vector fields, scalar fields, distributions,
nullable/JSON/array columns and the seed all describe the *data* a target needs. It lives here so a
second backend (Qdrant) can reuse the parser, the validation rules and, most importantly, the exact
same row generator. That matters for a cross-backend comparison: two targets fed by two different
row generators would not be comparable even if the query stream were identical.

``MilvusSetupConfig`` in ``milvus_setup.py`` is now a thin subclass of :class:`DatasetSetupConfig`
and keeps its old name and behaviour. A new backend subclasses this class, adds only its own
connection knobs, and gets ``from_dict``/``validate``/``generate_entity`` for free.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from typing import Any

# Shared word pools for analysed text rows, so BM25 queries can match several rows on purpose.
TEXT_ADJECTIVES: tuple[str, ...] = (
    "white", "black", "blue", "red", "green", "compact", "wireless", "stainless",
    "noise-cancelling", "lightweight", "waterproof", "ergonomic", "portable", "heavy-duty",
)
TEXT_NOUNS: tuple[str, ...] = (
    "headphones", "water bottle", "t-shirt", "keyboard", "mouse", "backpack",
    "lamp", "watch", "camera", "speaker", "chair", "desk", "mug", "notebook",
)


@dataclass(frozen=True)
class VectorFieldConfig:
    """One dense vector field: name, dimension, and the metric its index sorts by."""

    name: str
    dimension: int
    metric: str = "COSINE"
    index_type: str = "AUTOINDEX"


@dataclass(frozen=True)
class TextFieldConfig:
    """One analysed text field, optionally producing a BM25 sparse vector field.

    ``function_output`` names the SPARSE_FLOAT_VECTOR field a ``BM25`` function writes: the
    hybrid family draws raw text queries against it (measured on Milvus 3.0.3: a text query must
    be a string, and only this kind of field accepts one). A backend without BM25 functions
    leaves it ``None`` and treats the field as ordinary payload text.

    ``analyzer_params`` is the REST key for the field's analyzer configuration as a JSON object
    (``{"type": "standard"}``, ``{"type": "english"}``, ``{"tokenizer": "jieba"}``). Measured on
    Milvus 3.0.3: the similarly named ``analyzer`` key is accepted by ``create`` and shown by
    ``describe`` but **silently ignored** -- the field keeps the default analyzer. With
    ``analyzer_params``, ``run_analyzer(fieldName=...)`` and the BM25 index both use it.
    ``enable_match`` turns on the ``TEXT_MATCH``/``PHRASE_MATCH`` predicates for the field
    (measured: without it the server rejects the predicate with 1100 "does not enable match").
    """

    name: str
    max_length: int = 512
    function_output: str | None = None
    enable_match: bool = False
    analyzer_params: dict[str, Any] | None = None


@dataclass(frozen=True)
class DatasetSetupConfig:
    """Connection plus the dataset a run creates, seeds and profiles.

    The fields below are shared by every backend. A backend-specific config subclasses this one
    and adds only its own connection/creation knobs, so the parser and the row generator cannot
    drift between backends.
    """

    uri: str
    token: str
    database: str
    collection: str
    vector_field: str
    dimension: int
    row_count: int
    batch_size: int
    seed: int
    metric: str
    scalar_fields: dict[str, str]
    primary_field: str = "id"
    timeout: float = 30.0
    #: All dense vector fields; the first one is the legacy primary ``vector_field``.
    vector_fields: tuple[VectorFieldConfig, ...] = ()
    #: Analysed text fields; a ``function_output`` turns one into a BM25 sparse source.
    text_fields: tuple[TextFieldConfig, ...] = ()
    #: Grouping field for the M1/P1 workload: the preparer gives it a skewed distribution so
    #: strict/non-strict group semantics are observable.
    group_field: str | None = None
    group_count: int = 20
    #: Data-distribution variant used by the preparer: uniform / ties / nulls / high_card.
    distribution: str = "uniform"
    #: Scalar fields declared nullable; ``nulls`` gives every other row a null value.
    nullable_fields: tuple[str, ...] = ()
    #: Flush after each insert batch, creating multiple segments for the multi-segment variant.
    flush_batches: bool = False
    #: JSON columns (nullable in the matrix), e.g. ``meta``.
    json_fields: tuple[str, ...] = ()
    #: Facetable leaf paths inside JSON columns -> ``int`` or ``string``, e.g.
    #: ``{"meta.color": "string", "meta.n": "int"}``.
    json_paths: dict[str, str] = field(default_factory=dict)
    #: UUID-valued columns; stored as UUID strings and indexed as Qdrant's ``uuid`` payload type.
    uuid_fields: tuple[str, ...] = ()
    #: Array-of-object columns -> ``{property: element_type}``; Qdrant nested paths use
    #: ``items[].kind`` and facet per element.
    object_array_fields: dict[str, dict[str, str]] = field(default_factory=dict)
    #: Array columns -> ``int`` or ``string`` element type, e.g. ``{"tags": "string"}``.
    array_fields: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "DatasetSetupConfig":
        connection = config.get("connection", {})
        dataset = config.get("dataset", {})
        raw_vectors = dataset.get("vector_fields")
        vectors: list[VectorFieldConfig]
        if raw_vectors:
            vectors = [
                VectorFieldConfig(
                    name=str(item.get("name", "")),
                    dimension=int(item.get("dimension", 0)),
                    metric=str(item.get("metric", "COSINE")).upper(),
                    index_type=str(item.get("index_type", "AUTOINDEX")),
                )
                for item in raw_vectors
            ]
        else:
            vectors = [
                VectorFieldConfig(
                    name=str(dataset.get("vector_field", "embedding")),
                    dimension=int(dataset.get("dimension", 0)),
                    metric=str(dataset.get("metric", "COSINE")).upper(),
                )
            ]
        texts: list[TextFieldConfig] = []
        for item in dataset.get("text_fields", []):
            analyzer_params = item.get("analyzer_params")
            if analyzer_params is not None and not isinstance(analyzer_params, dict):
                raise ValueError(
                    f"text field {item.get('name')!r} analyzer_params must be a JSON object"
                )
            texts.append(
                TextFieldConfig(
                    name=str(item.get("name", "")),
                    max_length=int(item.get("max_length", 512)),
                    function_output=str(item["function_output"]) if item.get("function_output") else None,
                    enable_match=bool(item.get("enable_match", False)),
                    analyzer_params=dict(analyzer_params) if analyzer_params is not None else None,
                )
            )
        group = dataset.get("group_field")
        result = cls(
            uri=str(connection.get("uri", "")).rstrip("/"),
            token=str(connection.get("token", "")),
            database=str(connection.get("database", "default")),
            collection=str(dataset.get("collection", "")),
            vector_field=vectors[0].name,
            dimension=vectors[0].dimension,
            row_count=int(dataset.get("row_count", 0)),
            batch_size=int(dataset.get("batch_size", 100)),
            seed=int(dataset.get("seed", 0)),
            metric=vectors[0].metric,
            scalar_fields=dict(dataset.get("scalar_fields", {})),
            primary_field=str(dataset.get("primary_field", "id")),
            timeout=float(connection.get("timeout", 30)),
            vector_fields=tuple(vectors),
            text_fields=tuple(texts),
            group_field=str(group["name"]) if isinstance(group, dict) and group.get("name") else None,
            group_count=int(group.get("groups", 20)) if isinstance(group, dict) else 20,
            distribution=str(dataset.get("distribution", "uniform")),
            nullable_fields=tuple(str(name) for name in dataset.get("nullable_fields", [])),
            flush_batches=bool(dataset.get("flush_batches", False)),
            json_fields=tuple(str(name) for name in dataset.get("json_fields", [])),
            json_paths={
                str(path): str(kind) for path, kind in dict(dataset.get("json_paths", {})).items()
            },
            uuid_fields=tuple(str(name) for name in dataset.get("uuid_fields", [])),
            object_array_fields={
                str(name): {str(prop): str(kind) for prop, kind in dict(props).items()}
                for name, props in dict(dataset.get("object_array_fields", {})).items()
            },
            array_fields={
                str(name): str(kind) for name, kind in dict(dataset.get("array_fields", {})).items()
            },
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not self.uri:
            raise ValueError("connection.uri must contain the HTTP endpoint")
        if not self.collection:
            raise ValueError("dataset.collection must not be empty")
        if not self.vector_fields or any(v.dimension < 1 for v in self.vector_fields):
            raise ValueError("dataset.vector_fields must carry at least one field with a positive dimension")
        if self.row_count < 0:
            raise ValueError("dataset.row_count must be non-negative")
        if self.batch_size < 1:
            raise ValueError("dataset.batch_size must be positive")
        if self.timeout <= 0:
            raise ValueError("connection.timeout must be positive")
        names = [*(v.name for v in self.vector_fields), *(t.name for t in self.text_fields)]
        if self.primary_field in names:
            raise ValueError("primary_field and vector/text fields must be different")
        for text in self.text_fields:
            if text.function_output:
                names.append(text.function_output)
        for name in self.scalar_fields:
            if not name or name in names or name == self.primary_field:
                raise ValueError(f"invalid or reserved scalar field name: {name!r}")
            if self.scalar_fields[name] not in {"int", "string", "bool"}:
                raise ValueError(f"unsupported scalar type for {name}: {self.scalar_fields[name]!r}")
        if self.group_field is not None and self.group_field not in self.scalar_fields:
            raise ValueError(f"group_field {self.group_field!r} must be a declared scalar field")
        if self.distribution not in {"uniform", "ties", "nulls", "all_null", "skewed", "high_card"}:
            raise ValueError(f"unsupported dataset.distribution: {self.distribution!r}")
        for name in self.nullable_fields:
            if name not in self.scalar_fields:
                raise ValueError(f"nullable field {name!r} must be a declared scalar field")
        for name in self.json_fields:
            if not name or name in names or name == self.primary_field:
                raise ValueError(f"invalid or reserved JSON field name: {name!r}")
        for path, kind in self.json_paths.items():
            root, _, leaf = path.partition(".")
            if not root or not leaf or root not in self.json_fields:
                raise ValueError(f"JSON path {path!r} must start with a declared json_fields root")
            if kind not in {"int", "string", "bool"}:
                raise ValueError(f"unsupported JSON path type for {path}: {kind!r}")
        for name in self.uuid_fields:
            if not name or name in names or name == self.primary_field:
                raise ValueError(f"invalid or reserved UUID field name: {name!r}")
            if name in self.scalar_fields or name in self.json_fields or name in self.array_fields:
                raise ValueError(f"UUID field {name!r} collides with another declared field")
        for name, properties in self.object_array_fields.items():
            if not name or name in names or name == self.primary_field:
                raise ValueError(f"invalid or reserved object-array field name: {name!r}")
            if name in self.scalar_fields or name in self.json_fields or name in self.array_fields:
                raise ValueError(f"object-array field {name!r} collides with another declared field")
            if not properties:
                raise ValueError(f"object-array field {name!r} needs at least one property")
            for prop, kind in properties.items():
                if not prop or "." in prop or "[]" in prop:
                    raise ValueError(f"invalid object-array property {name}.{prop}")
                if kind not in {"int", "string", "bool"}:
                    raise ValueError(f"unsupported object-array type for {name}.{prop}: {kind!r}")
        for name, kind in self.array_fields.items():
            if not name or name in names or name == self.primary_field:
                raise ValueError(f"invalid or reserved array field name: {name!r}")
            if kind not in {"int", "string"}:
                raise ValueError(f"unsupported array element type for {name}: {kind!r}")


def generate_entity(config: DatasetSetupConfig, row_id: int, rng: random.Random) -> dict[str, Any]:
    """Build one flat row for ``config``'s dataset.

    The row is backend-neutral: vector fields sit beside scalar/text/JSON/array fields under their
    own names. A preparer splits it into the wire shape its backend needs (Milvus keeps vectors at
    the top level; Qdrant moves them under ``vector`` and the rest under ``payload``).
    """
    entity: dict[str, Any] = {
        config.primary_field: row_id,
    }
    for vector in config.vector_fields:
        if config.distribution == "ties":
            entity[vector.name] = [0.125] * vector.dimension
        else:
            entity[vector.name] = [rng.uniform(-1.0, 1.0) for _ in range(vector.dimension)]
    for text in config.text_fields:
        # Shared word pools so BM25 queries can actually match several rows; the sparse
        # output field is computed by the function, never inserted.
        entity[text.name] = (
            f"{rng.choice(TEXT_ADJECTIVES)} {rng.choice(TEXT_NOUNS)} with product number {row_id}"
        )
    group_value = None
    if config.group_field is not None:
        # Zipf-ish skew: the first group is ~group_count times the last one, which is what
        # makes strict/non-strict group semantics observable.
        group_value = rng.choices(
            range(config.group_count),
            weights=[1.0 / (g + 1) for g in range(config.group_count)],
        )[0]
    for name, field_type in config.scalar_fields.items():
        if (
            name in config.nullable_fields
            and config.distribution in {"nulls", "all_null"}
            and (config.distribution == "all_null" or row_id % 2 == 0)
        ):
            entity[name] = None
        elif name == config.group_field and group_value is not None:
            entity[name] = group_value
        elif config.distribution == "ties":
            entity[name] = True if field_type == "bool" else (1 if field_type == "int" else "tie")
        elif config.distribution == "skewed":
            if field_type == "int":
                entity[name] = 0 if row_id % 10 else row_id
            elif field_type == "string":
                entity[name] = "hot" if row_id % 10 else f"rare-{row_id}"
            else:
                entity[name] = row_id % 10 != 0
        elif config.distribution == "all_null":
            if field_type == "int":
                entity[name] = row_id
            elif field_type == "string":
                entity[name] = f"allnull-{row_id}"
            else:
                entity[name] = bool(row_id % 2)
        elif config.distribution in {"high_card", "nulls"}:
            if field_type == "int":
                entity[name] = row_id
            elif field_type == "string":
                entity[name] = f"{config.distribution}-{row_id}"
            else:
                entity[name] = bool(row_id % 2)
        elif field_type == "int":
            entity[name] = rng.choice([0, 1, 10, 100, row_id])
        elif field_type == "string":
            entity[name] = rng.choice(["alpha", "beta", "gamma", f"group-{row_id % 10}"])
        else:
            entity[name] = bool(rng.getrandbits(1))
    for name in config.json_fields:
        if config.distribution == "all_null":
            entity[name] = None
        elif config.distribution == "nulls" and row_id % 2 == 0:
            entity[name] = None
        else:
            entity[name] = {
                "color": "red" if row_id % 2 == 0 else "blue",
                "n": row_id,
                "nested": {"x": row_id % 7},
            }
    for name, kind in config.array_fields.items():
        if config.distribution == "all_null":
            entity[name] = None
        elif config.distribution == "nulls" and row_id % 2 == 0:
            entity[name] = None
        elif kind == "string":
            entity[name] = ["a", "b"] if row_id % 2 == 0 else ["b"]
        else:
            entity[name] = [row_id, row_id + 1]
    for name in config.uuid_fields:
        entity[name] = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"vdbfuzz/{config.collection}/{config.seed}/{row_id}")
        )
    for name, properties in config.object_array_fields.items():
        objects: list[dict[str, Any]] = []
        for index in range(2):
            obj: dict[str, Any] = {}
            for prop, kind in properties.items():
                if kind == "int":
                    obj[prop] = row_id + index
                elif kind == "string":
                    obj[prop] = "a" if index == 0 else "b"
                else:
                    obj[prop] = bool((row_id + index) % 2)
            objects.append(obj)
        entity[name] = objects
    return entity


def generate_entities(
    config: DatasetSetupConfig, rng: random.Random, start: int, stop: int
) -> list[dict[str, Any]]:
    """Rows ``start`` up to but excluding ``stop``, in the order the dataset seed defines."""
    return [generate_entity(config, row_id, rng) for row_id in range(start, stop)]
