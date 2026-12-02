"""Approximate facet and tie-order boundaries on Qdrant."""

from __future__ import annotations

import unittest

from vdbsmith.adapters.qdrant import QDRANT_VOCABULARY
from vdbsmith.models import FacetRequest, Phase, QueryKind, QuerySpec
from vdbsmith.oracles import Observation, check_facet_response
from vdbsmith.state import ColumnProfile


def facet_query(limit: int = 10, exact: bool = True) -> QuerySpec:
    return QuerySpec(
        query_id="q-facet-tie",
        kind=QueryKind.FACET,
        phase=Phase.RANDOM,
        collection="demo",
        vector_field="",
        vector=[],
        limit=limit,
        metric="",
        facet=FacetRequest("category", exact=exact),
    )


def profile() -> ColumnProfile:
    return ColumnProfile(
        field="category",
        values=("a", "b", "c"),
        distinct=3,
        sampled=15,
        counts={"a": 5, "b": 5, "c": 5},
    )


def observation(query: QuerySpec, hits: list[dict]) -> Observation:
    return Observation(
        query=query,
        vocabulary=QDRANT_VOCABULARY,
        collection_rows=15,
        columns={"category": profile()},
        payload={"result": {"hits": hits}},
    )


class ApproximateFacetTests(unittest.TestCase):
    def test_exact_false_does_not_use_profile_counts(self) -> None:
        query = facet_query(exact=False)
        obs = observation(query, [{"value": "a", "count": 99}])
        self.assertEqual(check_facet_response(obs), [])

    def test_tied_counts_are_acceptable_in_any_order(self) -> None:
        query = facet_query(limit=2)
        self.assertEqual(
            check_facet_response(observation(query, [
                {"value": "a", "count": 5},
                {"value": "b", "count": 5},
            ])),
            [],
        )
        self.assertEqual(
            check_facet_response(observation(query, [
                {"value": "b", "count": 5},
                {"value": "a", "count": 5},
            ])),
            [],
        )

    def test_a_tied_subset_at_the_limit_is_accepted(self) -> None:
        # Three values all have count 5; any two are a valid top-2.
        query = facet_query(limit=2)
        obs = observation(query, [
            {"value": "b", "count": 5},
            {"value": "c", "count": 5},
        ])
        self.assertEqual(check_facet_response(obs), [])


if __name__ == "__main__":
    unittest.main()
