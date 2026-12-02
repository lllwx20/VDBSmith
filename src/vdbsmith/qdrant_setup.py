"""Create, seed and profile a Qdrant collection through its REST API.

This is the data-plane counterpart of :mod:`vdbsmith.adapters.qdrant`, and it mirrors
``milvus_setup.py`` only where the *operation* is the same (create, index, upsert, count, sample).
The wire format is not: Qdrant stores named vectors in a ``vectors`` config, point payloads are a
separate object, payload indexes replace vector indexes, and there is no load/flush step.

The module deliberately uses ``urllib`` rather than ``qdrant-client``: the rest of the framework
has no third-party runtime dependency, and the fuzzer is supposed to exercise the REST surface.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .dataset import DatasetSetupConfig, generate_entities
from .state import ColumnProfile, TextProfile, summarize_columns

#: Qdrant's distance spelling differs from the upper-case metric names the rest of the framework
#: uses. ``L2`` is accepted as an alias for Milvus-style configs; Qdrant itself calls it ``Euclid``.
QDRANT_DISTANCES: dict[str, str] = {
    "COSINE": "Cosine",
    "DOT": "Dot",
    "IP": "Dot",
    "EUCLID": "Euclid",
    "L2": "Euclid",
    "MANHATTAN": "Manhattan",
}


class QdrantSetupError(RuntimeError):
    """Raised when Qdrant rejects a setup, data-loading or profiling operation."""


def qdrant_distance(metric: str) -> str:
    """Translate a framework metric name to Qdrant's ``distance`` spelling."""
    try:
        return QDRANT_DISTANCES[metric.upper()]
    except KeyError as error:
        raise QdrantSetupError(
            f"unsupported Qdrant distance {metric!r}; known: {', '.join(sorted(QDRANT_DISTANCES))}"
        ) from error


@dataclass(frozen=True)
class QdrantSetupConfig(DatasetSetupConfig):
    """Qdrant connection plus the shared dataset description.

    ``named_vectors`` controls the collection's vector schema. Qdrant supports both an unnamed
    single vector and named vectors; named is the default here because it is what multi-vector
    hybrid workloads need. The connection's ``token`` is the Qdrant API key (empty for a local
    instance), which is why the inherited field is reused instead of adding a second credential.
    """

    #: Whether the collection uses named vectors (``{"embedding": {...}}``) instead of one unnamed
    #: vector (``{"size": ..., "distance": ...}``). Multi-vector collections must be named.
    named_vectors: bool = True

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "QdrantSetupConfig":
        result = super().from_dict(config)
        dataset = config.get("dataset", {})
        named = dataset.get("named_vectors", True)
        if not isinstance(named, bool):
            raise ValueError("dataset.named_vectors must be true or false")
        result = replace(result, named_vectors=named)
        result.validate()
        return result

    def validate(self) -> None:
        super().validate()
        if not self.named_vectors and len(self.vector_fields) != 1:
            raise ValueError("dataset.named_vectors=false requires exactly one vector field")
        for text in self.text_fields:
            if text.function_output:
                raise ValueError(
                    f"text field {text.name!r} declares function_output; Qdrant has no BM25 "
                    "function fields in this adapter"
                )
    @property
    def api_key(self) -> str:
        """The API key, stored in the shared ``token`` field for config compatibility."""
        return self.token


class QdrantRestClient:
    """Small JSON-over-HTTP client for Qdrant.

    Every method returns the parsed JSON object and raises :class:`QdrantSetupError` on a transport
    failure or a non-2xx answer. The error text includes Qdrant's ``status.error`` when present,
    which is the only place the server explains a rejected collection/index/point operation.
    """

    def __init__(self, config: QdrantSetupConfig):
        self.config = config

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["api-key"] = self.config.api_key
        return headers

    @staticmethod
    def _error_detail(body: bytes) -> str:
        text = body.decode("utf-8", errors="replace")
        try:
            payload = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return text
        if isinstance(payload, dict):
            status = payload.get("status")
            if isinstance(status, dict) and status.get("error"):
                return str(status["error"])
            if payload.get("message"):
                return str(payload["message"])
        return text

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        query: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.config.uri}{path}"
        if query:
            url = f"{url}?{urlencode(query)}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(url, data=data, headers=self._headers(), method=method)
        try:
            with urlopen(request, timeout=self.config.timeout) as response:
                body = response.read()
        except HTTPError as error:
            detail = self._error_detail(error.read())
            raise QdrantSetupError(f"Qdrant HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise QdrantSetupError(f"Cannot reach Qdrant at {self.config.uri}: {error}") from error
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise QdrantSetupError(f"Qdrant returned invalid JSON for {path}") from error
        if not isinstance(parsed, dict):
            raise QdrantSetupError(f"Qdrant returned a non-object response for {path}")
        return parsed

    def get(self, path: str, query: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request("GET", path, query=query)

    def post(self, path: str, payload: dict[str, Any] | None = None, query: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request("POST", path, payload, query)

    def put(self, path: str, payload: dict[str, Any] | None = None, query: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request("PUT", path, payload, query)

    def delete(self, path: str, query: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request("DELETE", path, query=query)


class QdrantDataPreparer:
    """Create the collection, build payload indexes and upsert the dataset.

    Qdrant has no load/flush equivalent in this path: ``?wait=true`` makes the write visible before
    the call returns, and a collection is queryable as soon as it exists. Payload indexes are
    created *before* the upsert, which is what Qdrant recommends for filter-aware HNSW edges and
    what grouping/facet workloads need.
    """

    def __init__(self, config: QdrantSetupConfig):
        self.config = config
        self.client = QdrantRestClient(config)

    @staticmethod
    def _collection_path(collection: str) -> str:
        return f"/collections/{quote(collection, safe='')}"

    def collection_payload(self) -> dict[str, Any]:
        """The ``PUT /collections/{name}`` body for this dataset's vector schema."""
        vectors: dict[str, Any] = {}
        for vector in self.config.vector_fields:
            vectors[vector.name] = {
                "size": vector.dimension,
                "distance": qdrant_distance(vector.metric),
            }
        if not self.config.named_vectors:
            only = self.config.vector_fields[0]
            return {
                "vectors": {
                    "size": only.dimension,
                    "distance": qdrant_distance(only.metric),
                }
            }
        return {"vectors": vectors}

    @staticmethod
    def _payload_schema(field_type: str) -> str:
        return {"int": "integer", "string": "keyword", "bool": "bool"}[field_type]

    def entities(self, rng: random.Random, start: int, stop: int) -> list[dict[str, Any]]:
        """The rows one insert batch carries, in the shared dataset's exact order."""
        return generate_entities(self.config, rng, start, stop)

    def points(self, rng: random.Random, start: int, stop: int) -> list[dict[str, Any]]:
        """The rows of one batch converted to Qdrant point objects."""
        vector_names = [vector.name for vector in self.config.vector_fields]
        points: list[dict[str, Any]] = []
        for row in self.entities(rng, start, stop):
            vectors = {name: row[name] for name in vector_names}
            payload = {
                name: value
                for name, value in row.items()
                if name not in vector_names and name != self.config.primary_field
            }
            if self.config.named_vectors:
                vector: Any = vectors
            else:
                vector = vectors[vector_names[0]]
            points.append(
                {
                    "id": row[self.config.primary_field],
                    "vector": vector,
                    "payload": payload,
                }
            )
        return points

    def prepare(self) -> dict[str, Any]:
        cfg = self.config
        base = self._collection_path(cfg.collection)
        answer = self.client.get(f"{base}/exists")
        result = answer.get("result")
        exists = bool(result.get("exists")) if isinstance(result, dict) else bool(result)
        created = not exists
        if created:
            # Collection creation is synchronous; unlike point/index operations it has no
            # documented ``wait`` parameter, so none is sent.
            self.client.put(base, self.collection_payload())

        # Index every scalar field: filtered search uses these indexes, and grouping/facet
        # endpoints require a MatchValue index. Creating them before the upsert mirrors Qdrant's
        # documented order and avoids rebuilding the filterable HNSW graph later.
        for name, field_type in cfg.scalar_fields.items():
            self.client.put(
                f"{base}/index",
                {"field_name": name, "field_schema": self._payload_schema(field_type)},
                query={"wait": "true"},
            )
        for name, field_type in cfg.array_fields.items():
            self.client.put(
                f"{base}/index",
                {"field_name": name, "field_schema": self._payload_schema(field_type)},
                query={"wait": "true"},
            )
        for name in cfg.uuid_fields:
            self.client.put(
                f"{base}/index",
                {"field_name": name, "field_schema": "uuid"},
                query={"wait": "true"},
            )
        for path, field_type in cfg.json_paths.items():
            self.client.put(
                f"{base}/index",
                {"field_name": path, "field_schema": self._payload_schema(field_type)},
                query={"wait": "true"},
            )
        for name, properties in cfg.object_array_fields.items():
            for prop, field_type in properties.items():
                self.client.put(
                    f"{base}/index",
                    {
                        "field_name": f"{name}[].{prop}",
                        "field_schema": self._payload_schema(field_type),
                    },
                    query={"wait": "true"},
                )
        for text in cfg.text_fields:
            # Qdrant 1.20 BM25: a text index with ``scoring: true`` turns the payload field into
            # a text query target; the query itself is ``{"text": ...}`` with ``using`` set to
            # this field name.
            self.client.put(
                f"{base}/index",
                {
                    "field_name": text.name,
                    "field_schema": {"type": "text", "scoring": True},
                },
                query={"wait": "true"},
            )

        rng = random.Random(cfg.seed)
        upserted = 0
        for start in range(0, cfg.row_count, cfg.batch_size):
            stop = min(start + cfg.batch_size, cfg.row_count)
            points = self.points(rng, start, stop)
            if points:
                self.client.put(f"{base}/points", {"points": points}, query={"wait": "true"})
                upserted += len(points)
            # Qdrant has no flush; ``wait=true`` already made the batch durable and searchable.
            # ``flush_batches`` is accepted for config compatibility and intentionally a no-op.
        return {
            "collection": cfg.collection,
            "created": created,
            "upserted": upserted,
            "dimension": cfg.dimension,
            "seed": cfg.seed,
            "ready": True,
        }


class QdrantProfiler:
    """Read the row count and scalar columns a Qdrant collection actually holds.

    Qdrant's collection-info point count is approximate; the exact ``points/count`` endpoint is the
    authority here, matching the Milvus profiler's rule that the boundary has to follow the rows a
    query can reach. Columns are sampled with ``points/scroll`` in ID order, page by page, which is
    deterministic and does not touch the vector index.
    """

    #: Largest useful sample. Qdrant has no documented scroll cap; this bounds the profile cost.
    SAMPLE_LIMIT = 16384
    #: Page size for the scroll. Smaller pages keep a single response bounded.
    PAGE_SIZE = 1000

    def __init__(self, config: QdrantSetupConfig):
        self.config = config
        self.client = QdrantRestClient(config)
        #: Qdrant reports an exact count, so there is no separate statistics value to compare.
        self.reported_row_count: int | None = None
        self.row_count_source: str | None = None

    @staticmethod
    def _collection_path(collection: str) -> str:
        return f"/collections/{quote(collection, safe='')}"

    def row_count(self) -> int:
        base = self._collection_path(self.config.collection)
        answer = self.client.post(f"{base}/points/count", {"exact": True})
        result = answer.get("result")
        if not isinstance(result, dict) or "count" not in result:
            raise QdrantSetupError(f"Qdrant count response for {self.config.collection} has no result.count")
        try:
            count = int(result["count"])
        except (TypeError, ValueError) as error:
            raise QdrantSetupError(f"Qdrant count is not an integer: {result['count']!r}") from error
        self.row_count_source = "points/count"
        return count

    @staticmethod
    def _nested_value(payload: dict[str, Any], path: str) -> Any:
        """Read a dotted payload path from a scroll result (Qdrant keeps the nested object)."""
        if path in payload:
            return payload[path]
        current: Any = payload
        for part in path.split("."):
            if not isinstance(current, dict) or part not in current:
                return None
            current = current[part]
        return current

    @staticmethod
    def _object_array_values(payload: dict[str, Any], path: str) -> list[Any]:
        """Read every property value under an object-array path (``items[].kind``)."""
        current: list[Any] = [payload]
        for part in path.split("."):
            array = part.endswith("[]")
            key = part[:-2] if array else part
            following: list[Any] = []
            for item in current:
                if not isinstance(item, dict) or key not in item:
                    continue
                value = item[key]
                if array:
                    if isinstance(value, list):
                        following.extend(value)
                else:
                    following.append(value)
            current = following
        return current

    def columns(self, sample_limit: int = SAMPLE_LIMIT) -> dict[str, ColumnProfile]:
        object_paths = {
            f"{name}[].{prop}": kind
            for name, properties in self.config.object_array_fields.items()
            for prop, kind in properties.items()
        }
        fields = [
            *self.config.scalar_fields,
            *self.config.array_fields,
            *self.config.uuid_fields,
            *self.config.json_paths,
            *object_paths,
        ]
        if not fields:
            return {}
        base = self._collection_path(self.config.collection)
        rows: list[dict[str, Any]] = []
        offset: Any = None
        while len(rows) < sample_limit:
            limit = min(self.PAGE_SIZE, sample_limit - len(rows))
            body: dict[str, Any] = {
                "limit": limit,
                "with_payload": fields,
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset
            answer = self.client.post(f"{base}/points/scroll", body)
            result = answer.get("result")
            if not isinstance(result, dict):
                break
            points = result.get("points") or []
            if not isinstance(points, list):
                break
            for point in points:
                if isinstance(point, dict):
                    payload = point.get("payload")
                    if not isinstance(payload, dict):
                        payload = {}
                    row: dict[str, Any] = {}
                    for name in fields:
                        row[name] = (
                            self._object_array_values(payload, name)
                            if "[]" in name
                            else self._nested_value(payload, name)
                        )
                    rows.append(row)
            offset = result.get("next_page_offset")
            if offset is None or not points:
                break
        return summarize_columns(
            fields,
            rows,
            array_fields={**self.config.array_fields, **object_paths},
        )

    def profile(self, sample_limit: int = SAMPLE_LIMIT) -> tuple[int, dict[str, ColumnProfile]]:
        """``(row_count, columns)``; the count is exact and no fallback is needed."""
        return self.row_count(), self.columns(sample_limit)

    def text_profiles(self, batch: int = 100) -> dict[str, TextProfile]:
        """Qdrant exposes no analyzer endpoint, so token profiles stay unknown for now."""
        return {}
