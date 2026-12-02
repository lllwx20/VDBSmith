"""Create and seed a Milvus collection through the REST v2 API."""

from __future__ import annotations

import random
import json
import time
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .dataset import (
    DatasetSetupConfig,
    TextFieldConfig,
    VectorFieldConfig,
    generate_entity,
)
from .state import ColumnProfile, TextProfile, summarize_columns


class MilvusSetupError(RuntimeError):
    """Raised when Milvus rejects a setup or data-loading operation."""


@dataclass(frozen=True)
class MilvusSetupConfig(DatasetSetupConfig):
    """Milvus's setup config.

    The connection and dataset fields, their parser and their validation are backend-neutral and
    live in :class:`vdbsmith.dataset.DatasetSetupConfig`; this subclass keeps the historical name
    (and is the place a Milvus-only connection knob would go). ``VectorFieldConfig`` and
    ``TextFieldConfig`` are re-exported for callers that imported them from this module.
    """


class MilvusRestClient:
    def __init__(self, config: MilvusSetupConfig):
        self.config = config

    def post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.config.token:
            headers["Authorization"] = f"Bearer {self.config.token}"
        request = Request(
            f"{self.config.uri}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.config.timeout) as response:
                body = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise MilvusSetupError(f"Milvus HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise MilvusSetupError(f"Cannot reach Milvus at {self.config.uri}: {error}") from error

        try:
            result = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise MilvusSetupError(f"Milvus returned an invalid JSON response for {endpoint}") from error
        if result.get("code", 0) != 0:
            raise MilvusSetupError(
                f"Milvus rejected {endpoint}: {result.get('message', result)}"
            )
        return result


class MilvusProfiler:
    """Read what a collection actually holds, so a run does not have to guess.

    Two read-only probes, plus the cross-check ``row_count`` needs:

    * ``row_count`` -- ``collections/get_stats`` answers ``{"rowCount": N}`` (~50 ms), but that
      number counts rows that were overwritten or deleted until compaction rewrites the segments:
      a 1200-row collection upserted once reported 2400 while every query could still reach only
      1200 (measured on Milvus 3.0.3). It is therefore cross-checked against a ``count(*)``
      aggregation, which counts the rows a query can return, and the live count wins. The
      statistics value stays available as :attr:`reported_row_count` for the run archive.
    * ``columns`` -- the scalar ``entities/query`` endpoint with an empty filter returns rows
      without touching the vector index (1000 rows in 3-5 ms against ~33 ms for the same rows
      through a search), which is what makes profiling cheap enough to do on every run.
    """

    #: Milvus refuses ``limit`` above 16384, which is also the largest useful sample.
    SAMPLE_LIMIT = 16384
    #: The aggregation whose value is the number of live rows.
    COUNT_OUTPUT_FIELD = "count(*)"

    def __init__(self, config: MilvusSetupConfig):
        self.config = config
        self.client = MilvusRestClient(config)
        #: What ``get_stats`` reported on the last :meth:`row_count` call.
        self.reported_row_count: int | None = None
        #: Which probe the number returned by :meth:`row_count` came from: ``"count(*)"`` or,
        #: when the backend cannot aggregate, ``"stats"``.
        self.row_count_source: str | None = None

    def stats_row_count(self) -> int:
        """The statistics row count, which includes rows no query can reach until compaction."""
        payload = self.client.post(
            "/v2/vectordb/collections/get_stats",
            {"dbName": self.config.database, "collectionName": self.config.collection},
        )
        data = payload.get("data") or {}
        return int(data.get("rowCount", 0))

    def counted_row_count(self) -> int | None:
        """The live row count from ``count(*)``, or ``None`` when the backend cannot answer.

        An older backend without the aggregation, or a reply whose shape this does not recognise,
        is not an error: the caller falls back to the statistics value.
        """
        try:
            payload = self.client.post(
                "/v2/vectordb/entities/query",
                {
                    "dbName": self.config.database,
                    "collectionName": self.config.collection,
                    "filter": "",
                    "limit": 1,
                    "outputFields": [self.COUNT_OUTPUT_FIELD],
                },
            )
        except MilvusSetupError:
            return None
        data = payload.get("data")
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            return None
        try:
            return int(data[0][self.COUNT_OUTPUT_FIELD])
        except (KeyError, TypeError, ValueError):
            return None

    def row_count(self) -> int:
        """Rows a query can reach, which is what a top-k boundary has to be drawn around.

        ``count(*)`` is preferred over ``get_stats`` because the statistics count dead rows;
        the fallback keeps older backends usable instead of guessing.
        """
        reported = self.stats_row_count()
        counted = self.counted_row_count()
        self.reported_row_count = reported
        if counted is None:
            self.row_count_source = "stats"
            return reported
        self.row_count_source = "count(*)"
        return counted

    def columns(self, sample_limit: int = SAMPLE_LIMIT) -> dict[str, ColumnProfile]:
        fields = list(self.config.scalar_fields)
        if not fields:
            return {}
        payload = self.client.post(
            "/v2/vectordb/entities/query",
            {
                "dbName": self.config.database,
                "collectionName": self.config.collection,
                "filter": "",
                "outputFields": fields,
                "limit": max(1, min(sample_limit, self.SAMPLE_LIMIT)),
            },
        )
        rows = payload.get("data")
        return summarize_columns(fields, rows if isinstance(rows, list) else [])

    def profile(self, sample_limit: int = SAMPLE_LIMIT) -> tuple[int, dict[str, ColumnProfile]]:
        """``(row_count, columns)``; raises MilvusSetupError when the statistics probe fails.

        The ``count(*)`` cross-check is the one call allowed to fail quietly: a backend that
        cannot answer it still has usable statistics.
        """
        return self.row_count(), self.columns(sample_limit)

    def text_profiles(self, batch: int = 100) -> dict[str, TextProfile]:
        """Tokenise every analysed text field and return its ``token -> ids`` index.

        Uses ``run_analyzer(fieldName=...)`` on the collection itself, so the tokenisation is the
        one the BM25 function/index uses (measured on 3.0.3, §3.11). The query endpoint returns the
        whole collection in one page while it fits the 16384-row window; larger collections are
        paged with ``offset``. Each batch of texts is one analyzer request.
        """
        fields = list(self.config.text_fields)
        if not fields:
            return {}
        row_count = self.row_count()
        rows: list[dict[str, Any]] = []
        page = min(max(1, row_count), self.SAMPLE_LIMIT)
        offset = 0
        while offset < row_count:
            payload = self.client.post(
                "/v2/vectordb/entities/query",
                {
                    "dbName": self.config.database,
                    "collectionName": self.config.collection,
                    "filter": "",
                    "outputFields": [self.config.primary_field, *(field.name for field in fields)],
                    "limit": page,
                    "offset": offset,
                },
            )
            page_rows = payload.get("data")
            if not isinstance(page_rows, list) or not page_rows:
                break
            rows.extend(row for row in page_rows if isinstance(row, dict))
            if len(page_rows) < page:
                break
            offset += page
        if not rows:
            return {}
        profiles: dict[str, TextProfile] = {}
        for field in fields:
            token_ids: dict[str, set[int]] = {}
            id_tokens: dict[int, tuple[str, ...]] = {}
            for start in range(0, len(rows), batch):
                chunk = rows[start:start + batch]
                texts = [str(row.get(field.name, "")) for row in chunk]
                reply = self.client.post(
                    "/v2/vectordb/common/run_analyzer",
                    {
                        "dbName": self.config.database,
                        "collectionName": self.config.collection,
                        "fieldName": field.name,
                        "text": texts,
                    },
                )
                results = (reply.get("data") or {}).get("results") or []
                if len(results) != len(chunk):
                    raise MilvusSetupError(
                        f"run_analyzer returned {len(results)} results for {len(chunk)} texts"
                    )
                for row, result in zip(chunk, results):
                    tokens = tuple(
                        str(token.get("token"))
                        for token in result.get("tokens") or []
                        if isinstance(token, dict) and token.get("token") is not None
                    )
                    row_id = row.get(self.config.primary_field)
                    if not isinstance(row_id, int):
                        continue
                    id_tokens[row_id] = tokens
                    for token in tokens:
                        token_ids.setdefault(token, set()).add(row_id)
            profiles[field.name] = TextProfile(
                field=field.name,
                sparse_field=field.function_output or "",
                documents=len(id_tokens),
                token_ids={token: frozenset(ids) for token, ids in token_ids.items()},
                id_tokens=id_tokens,
            )
        return profiles


class MilvusDataPreparer:
    def __init__(self, config: MilvusSetupConfig):
        self.config = config
        self.client = MilvusRestClient(config)

    def _flush(self) -> None:
        for attempt in range(4):
            try:
                self.client.post(
                    "/v2/vectordb/collections/flush",
                    {
                        "dbName": self.config.database,
                        "collectionName": self.config.collection,
                    },
                )
                return
            except Exception as error:
                if "rate limit" not in str(error).lower() or attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))

    def collection_payload(self) -> dict[str, Any]:
        """The create-collection body, index parameters included.

        A scene builds its setup as management requests, and it has to send exactly the body the
        prepared path sends -- including the index parameters, which is why a collection created
        this way can be loaded without a separate index call.
        """
        return self._create_collection_payload()

    def entities(self, rng: random.Random, start: int, stop: int) -> list[dict[str, Any]]:
        """The rows one insert batch carries, generated exactly as ``prepare`` generates them."""
        return [self._entity(row_id, rng) for row_id in range(start, stop)]

    def prepare(self) -> dict[str, Any]:
        cfg = self.config
        exists = self.client.post(
            "/v2/vectordb/collections/has",
            {"dbName": cfg.database, "collectionName": cfg.collection},
        ).get("data", {}).get("has", False)
        if not exists:
            self.client.post(
                "/v2/vectordb/collections/create",
                self._create_collection_payload(),
            )

        rng = random.Random(cfg.seed)
        total_upserted = 0
        for start in range(0, cfg.row_count, cfg.batch_size):
            stop = min(start + cfg.batch_size, cfg.row_count)
            entities = [self._entity(row_id, rng) for row_id in range(start, stop)]
            result = self.client.post(
                "/v2/vectordb/entities/upsert",
                {
                    "dbName": cfg.database,
                    "collectionName": cfg.collection,
                    "data": entities,
                },
            )
            total_upserted += int(result.get("data", {}).get("upsertCount", len(entities)))
            if cfg.flush_batches and stop < cfg.row_count:
                self._flush()
                time.sleep(1)

        self.client.post(
            "/v2/vectordb/collections/load",
            {"dbName": cfg.database, "collectionName": cfg.collection},
        )
        return {
            "collection": cfg.collection,
            "created": not exists,
            "upserted": total_upserted,
            "dimension": cfg.dimension,
            "seed": cfg.seed,
            "loaded": True,
        }

    def _create_collection_payload(self) -> dict[str, Any]:
        cfg = self.config
        fields: list[dict[str, Any]] = [
            {
                "fieldName": cfg.primary_field,
                "dataType": "Int64",
                "isPrimary": True,
            },
        ]
        for vector in cfg.vector_fields:
            fields.append(
                {
                    "fieldName": vector.name,
                    "dataType": "FloatVector",
                    "elementTypeParams": {"dim": vector.dimension},
                }
            )
        for text in cfg.text_fields:
            params: dict[str, Any] = {"max_length": text.max_length, "enable_analyzer": True}
            if text.analyzer_params is not None:
                params["analyzer_params"] = dict(text.analyzer_params)
            if text.enable_match:
                params["enable_match"] = True
            fields.append({"fieldName": text.name, "dataType": "VarChar", "elementTypeParams": params})
            if text.function_output:
                fields.append({"fieldName": text.function_output, "dataType": "SparseFloatVector"})
        type_map = {"int": "Int64", "string": "VarChar", "bool": "Bool"}
        for name, field_type in cfg.scalar_fields.items():
            field: dict[str, Any] = {"fieldName": name, "dataType": type_map[field_type]}
            if field_type == "string":
                field["elementTypeParams"] = {"max_length": 128}
            if name in cfg.nullable_fields:
                field["nullable"] = True
            fields.append(field)
        for name in cfg.json_fields:
            fields.append({"fieldName": name, "dataType": "JSON", "nullable": True})
        for name, kind in cfg.array_fields.items():
            fields.append(
                {
                    "fieldName": name,
                    "dataType": "Array",
                    "nullable": True,
                    "elementDataType": "VarChar" if kind == "string" else "Int64",
                    "elementTypeParams": (
                        {"max_capacity": 8, "max_length": 32}
                        if kind == "string"
                        else {"max_capacity": 8}
                    ),
                }
            )
        schema: dict[str, Any] = {
            "autoId": False,
            "enabledDynamicField": False,
            "fields": fields,
        }
        functions: list[dict[str, Any]] = []
        index_params: list[dict[str, Any]] = []
        for vector in cfg.vector_fields:
            index_params.append(
                {
                    "fieldName": vector.name,
                    "indexName": f"{vector.name}_idx",
                    "metricType": vector.metric,
                    "indexType": vector.index_type,
                }
            )
        for text in cfg.text_fields:
            if text.function_output:
                functions.append(
                    {
                        "name": f"{text.function_output}_fn",
                        "type": "BM25",
                        "inputFieldNames": [text.name],
                        "outputFieldNames": [text.function_output],
                        "params": {},
                    }
                )
                index_params.append(
                    {
                        "fieldName": text.function_output,
                        "indexName": f"{text.function_output}_idx",
                        "metricType": "BM25",
                        "indexType": "SPARSE_INVERTED_INDEX",
                    }
                )
        if functions:
            schema["functions"] = functions
        return {
            "dbName": cfg.database,
            "collectionName": cfg.collection,
            "schema": schema,
            "indexParams": index_params,
        }

    def _entity(self, row_id: int, rng: random.Random) -> dict[str, Any]:
        """One dataset row, generated by the shared deterministic generator."""
        return generate_entity(self.config, row_id, rng)
