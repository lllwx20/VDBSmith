"""A worked example of an out-of-tree backend (see the README's "Adding a backend").

It is deliberately not part of the ``vdbsmith`` package: the CLI reaches it by import path,
which is how an external backend plugs in without editing this repository.

    python -m vdbsmith --vdb acme_backend:AcmeAdapter --phase random --count 20 `
        --scalar-fields '{"year":"int","category":"string"}'

Everything the generic modules need to know about it -- its accepted top-k and offset bounds, its
search parameter names, which of its metrics sort by similarity, and the row keys its responses
would use -- is in the vocabulary below.
"""

from __future__ import annotations

from vdbsmith.adapters import Adapter, Vocabulary
from vdbsmith.expressions import canonical_operator
from vdbsmith.models import Filter, QuerySpec, Request

ACME_VOCABULARY = Vocabulary(
    name="acme",
    supports_filter=True,
    supports_batch=False,
    topk_max=500,
    offset_limit=500,
    search_param_pool={"ef": (8, 16), "nprobe": (1, 4)},
    similarity_metrics=frozenset({"COSINE"}),
    score_field="score",
    id_field="key",
)


class AcmeAdapter(Adapter):
    vocabulary = ACME_VOCABULARY

    def serialize(self, query: QuerySpec) -> Request:
        body: dict = {
            "collection": query.collection,
            "vector": query.vector,
            "top_k": query.limit,
            "params": query.search_params,
        }
        if query.offset is not None:
            body["skip"] = query.offset
        if isinstance(query.filter, Filter):
            body["where"] = f"{query.filter.field} {canonical_operator(query.filter.operator)} {query.filter.value!r}"
        elif query.filter is not None:
            body["where"] = "<tree>"
        return Request("POST", f"/v1/collections/{query.collection}/search", {"Content-Type": "application/json"}, body)

    def rows(self, result):
        return []
