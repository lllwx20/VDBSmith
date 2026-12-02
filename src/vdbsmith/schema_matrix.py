"""Schema/data-distribution matrix: backend-neutral rows and variants.

The read-only generator is usually exercised on one 1200-row collection. The matrix builds the
same schema with deliberately different distributions (empty, one row, all-tie, high-cardinality,
nullable, multi-segment) and runs a small exact probe set. This module owns the deterministic data;
each backend's runtime supplies the create/seed/query implementation (Milvus's class lives in
``milvus_schema_matrix.py``, Qdrant's in ``qdrant_schema_matrix.py``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class MatrixVariant:
    name: str
    row_count: int
    mode: str
    batches: int = 1


VARIANTS: dict[str, MatrixVariant] = {
    "empty": MatrixVariant("empty", 0, "empty"),
    "one": MatrixVariant("one", 1, "one"),
    "ties": MatrixVariant("ties", 1200, "ties"),
    "nulls": MatrixVariant("nulls", 1200, "nulls"),
    "high_card": MatrixVariant("high_card", 1200, "high_card"),
    "multi_segment": MatrixVariant("multi_segment", 1200, "high_card", batches=4),
}


def build_rows(variant: MatrixVariant, dimension: int = 32, seed: int = 11) -> list[dict]:
    """Build deterministic wire rows for one variant."""
    rng = random.Random(seed)
    rows: list[dict] = []
    for row_id in range(variant.row_count):
        if variant.mode == "ties":
            vector = [0.125] * dimension
            doc_id = 1
            price = 10
            category = "tie"
            nullable_price = 10
        elif variant.mode == "nulls":
            vector = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
            doc_id = row_id
            price = row_id
            category = "nulls"
            nullable_price = None if row_id % 2 == 0 else row_id
        else:
            vector = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
            if variant.mode == "high_card":
                doc_id = row_id
                price = row_id
                category = f"card-{row_id}"
            else:
                doc_id = 1
                price = 10
                category = "one"
            nullable_price = price
        rows.append(
            {
                "id": row_id,
                "embedding": vector,
                "doc_id": doc_id,
                "price": price,
                "category": category,
                "nullable_price": nullable_price,
            }
        )
    return rows
