"""Baseline invariants for the backend-independent representation."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError, replace

from support import make_state

from vdbsmith.models import (
    AggregationMetric,
    AggregationSort,
    AggregationTopHits,
    Filter,
    HybridSubRequest,
    Phase,
    QueryKind,
    QuerySpec,
    RerankSpec,
    Request,
    SearchAggregation,
)
from vdbsmith.state import StateProfile


class QuerySpecTests(unittest.TestCase):
    def _spec(self) -> QuerySpec:
        return QuerySpec(
            query_id="q-abc",
            kind=QueryKind.FILTERED_VECTOR,
            phase=Phase.BOUNDARY,
            collection="demo",
            vector_field="embedding",
            vector=[0.1, 0.2],
            limit=5,
            metric="COSINE",
            filter=Filter("year", "gt", 10),
            search_params={"ef": 64},
            output_fields=("category",),
            parent_id="q-parent",
        )

    def test_to_dict_flattens_enums_and_nested_filter(self):
        payload = self._spec().to_dict()
        self.assertEqual(payload["kind"], "filtered_vector")
        self.assertEqual(payload["phase"], "boundary")
        # asdict() recurses, so the nested Filter is already a plain dict.
        self.assertEqual(payload["filter"], {"field": "year", "operator": "gt", "value": 10})
        self.assertEqual(payload["output_fields"], ("category",))
        self.assertEqual(payload["parent_id"], "q-parent")

    def test_to_dict_keeps_none_filter(self):
        payload = replace(self._spec(), filter=None).to_dict()
        self.assertIsNone(payload["filter"])

    def test_to_dict_is_json_serializable(self):
        import json

        json.dumps(self._spec().to_dict())

    def test_spec_is_frozen(self):
        spec = self._spec()
        with self.assertRaises(FrozenInstanceError):
            spec.limit = 9  # type: ignore[misc]

    def test_defaults(self):
        spec = replace(self._spec(), filter=None, search_params={}, output_fields=(), parent_id=None)
        self.assertIsNone(spec.filter)
        self.assertIsNone(spec.text)
        self.assertIsNone(spec.parent_id)
        self.assertEqual(spec.search_params, {})
        self.assertEqual(spec.output_fields, ())


class RequestTests(unittest.TestCase):
    def test_to_dict_round_trip(self):
        request = Request("POST", "/v2/vectordb/entities/search", {"Content-Type": "application/json"}, {"limit": 3})
        self.assertEqual(
            request.to_dict(),
            {
                "method": "POST",
                "path": "/v2/vectordb/entities/search",
                "headers": {"Content-Type": "application/json"},
                "body": {"limit": 3},
            },
        )


class StateProfileTests(unittest.TestCase):
    def test_default_profile_is_valid(self):
        make_state().validate()

    def test_rejects_empty_collection(self):
        with self.assertRaisesRegex(ValueError, "collection"):
            make_state(collection="").validate()

    def test_rejects_empty_vector_fields(self):
        with self.assertRaisesRegex(ValueError, "vector field"):
            make_state(vector_fields={}).validate()

    def test_rejects_non_positive_dimension(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            make_state(vector_fields={"embedding": 0}).validate()

    def test_rejects_negative_row_count(self):
        with self.assertRaisesRegex(ValueError, "row_count"):
            make_state(row_count=-1).validate()

    def test_allows_zero_row_count(self):
        make_state(row_count=0).validate()

    def test_is_frozen(self):
        state = make_state()
        with self.assertRaises(FrozenInstanceError):
            state.metric = "L2"  # type: ignore[misc]


class RequestLevelAxisTests(unittest.TestCase):
    """Offset and batch vectors are optional axes, and optional means "not part of the id"."""

    def query(self, **overrides) -> QuerySpec:
        values = {
            "query_id": "q-1",
            "kind": QueryKind.VECTOR,
            "phase": Phase.VALID,
            "collection": "demo",
            "vector_field": "embedding",
            "vector": [0.1, 0.2],
            "limit": 5,
            "metric": "COSINE",
        }
        values.update(overrides)
        return QuerySpec(**values)

    def test_unset_axes_are_left_out_of_the_identity(self):
        # Otherwise growing the model would renumber every query that does not use the new axis,
        # invalidating stored coverage records.
        identity = self.query().identity()
        self.assertNotIn("offset", identity)
        self.assertNotIn("extra_vectors", identity)

    def test_a_set_axis_is_part_of_the_identity(self):
        paged = self.query(offset=2).identity()
        self.assertEqual(paged["offset"], 2)
        batched = self.query(extra_vectors=([0.3, 0.4],)).identity()
        self.assertEqual(batched["extra_vectors"], ([0.3, 0.4],))
        self.assertNotEqual(self.query().identity(), paged)

    def test_nq_and_vectors_describe_the_request(self):
        single = self.query()
        self.assertEqual(single.nq(), 1)
        self.assertEqual(single.vectors(), ([0.1, 0.2],))
        batched = self.query(extra_vectors=([0.3, 0.4], [0.5, 0.6]))
        self.assertEqual(batched.nq(), 3)
        self.assertEqual(len(batched.vectors()), 3)

    def test_the_archive_payload_keeps_the_optional_axes(self):
        import json

        payload = self.query(offset=1, extra_vectors=([0.3, 0.4],)).to_dict()
        self.assertEqual(payload["offset"], 1)
        # asdict() preserves the tuple; the JSON round trip is what turns it into a list.
        self.assertEqual(payload["extra_vectors"], ([0.3, 0.4],))
        self.assertEqual(json.loads(json.dumps(payload))["extra_vectors"], [[0.3, 0.4]])


class GroupingHybridAxisTests(unittest.TestCase):
    """Grouping and hybrid axes follow the same identity rule: unset = not part of the id."""

    def query(self, **overrides) -> QuerySpec:
        values = {
            "query_id": "q-1",
            "kind": QueryKind.VECTOR,
            "phase": Phase.RANDOM,
            "collection": "demo",
            "vector_field": "embedding",
            "vector": [0.1, 0.2],
            "limit": 5,
            "metric": "COSINE",
        }
        values.update(overrides)
        return QuerySpec(**values)

    def test_unset_family_axes_are_left_out_of_the_identity(self):
        identity = self.query().identity()
        for key in (
            "group_by",
            "group_size",
            "strict_group_size",
            "order_by",
            "sub_requests",
            "rerank",
        ):
            self.assertNotIn(key, identity)

    def test_a_set_family_axis_is_part_of_the_identity(self):
        grouped = self.query(group_by="doc_id", group_size=2, strict_group_size=True)
        self.assertEqual(grouped.identity()["group_by"], "doc_id")
        hybrid = self.query(
            kind=QueryKind.HYBRID,
            vector=[],
            metric="",
            limit=4,
            sub_requests=(HybridSubRequest("text_dense", [0.1, 0.2], 3),),
            rerank=RerankSpec("rrf", {"k": 60}),
        )
        identity = hybrid.identity()
        self.assertEqual(len(identity["sub_requests"]), 1)
        self.assertEqual(identity["rerank"]["strategy"], "rrf")
        self.assertNotEqual(self.query().identity(), grouped.identity())
        self.assertNotEqual(self.query().identity(), identity)


class SearchAggregationAxisTests(unittest.TestCase):
    """A bucket plan is part of the identity only when it is set (the same rule as the other axes)."""

    def query(self, **overrides) -> QuerySpec:
        values = {
            "query_id": "q-1",
            "kind": QueryKind.SEARCH_AGG,
            "phase": Phase.RANDOM,
            "collection": "demo",
            "vector_field": "embedding",
            "vector": [0.1, 0.2],
            "limit": 5,
            "metric": "COSINE",
        }
        values.update(overrides)
        return QuerySpec(**values)

    def test_unset_plan_is_left_out_of_the_identity(self):
        self.assertNotIn("search_aggregation", self.query().identity())

    def test_a_set_plan_is_part_of_the_identity(self):
        plan = SearchAggregation(
            fields=("category",),
            size=3,
            metrics=(AggregationMetric("m0", "avg", "year"),),
            top_hits=AggregationTopHits(size=10),
        )
        with_plan = self.query(search_aggregation=plan)
        identity = with_plan.identity()
        self.assertEqual(identity["search_aggregation"]["size"], 3)
        self.assertEqual(identity["search_aggregation"]["metrics"][0]["op"], "avg")
        self.assertNotEqual(self.query().identity(), identity)

    def test_unset_analyzer_axes_are_left_out_of_the_identity(self):
        identity = self.query(kind=QueryKind.ANALYZER).identity()
        for field in (
            "analyzer_texts", "analyzer_field", "analyzer_params", "with_detail", "with_hash",
            "text_field", "text_predicate", "negative", "expected_codes", "selectivity",
        ):
            self.assertNotIn(field, identity)

    def test_set_analyzer_axes_are_part_of_the_identity(self):
        query = self.query(
            kind=QueryKind.ANALYZER,
            analyzer_texts=("wireless headphones",),
            analyzer_field="text",
            with_detail=True,
        )
        identity = query.identity()
        self.assertEqual(identity["analyzer_texts"], ("wireless headphones",))
        self.assertEqual(identity["analyzer_field"], "text")
        self.assertTrue(identity["with_detail"])
        self.assertNotIn("analyzer_params", identity)

    def test_the_plan_helpers_describe_its_bounds(self):
        plan = SearchAggregation(
            fields=("category",),
            size=4,
            metrics=(AggregationMetric("a", "avg", "year"), AggregationMetric("b", "count", "year")),
            top_hits=AggregationTopHits(size=25, sort=(AggregationSort("category", "asc"),)),
            sub=SearchAggregation(fields=("year",), size=2, top_hits=AggregationTopHits(size=5)),
        )
        self.assertEqual(plan.aliases(), ("a", "b"))
        self.assertEqual(plan.hit_limit(), 25)
        self.assertEqual(plan.entry_count(), 100)
        # The endpoint's budget counts nq and the nested bucket count, not just size x window.
        self.assertEqual(plan.entries(), 4 * 25 * 2)
        self.assertEqual(plan.entries(nq=2), 2 * 4 * 25 * 2)
        self.assertEqual([level.size for level in plan.walk()], [4, 2])

    def test_an_unset_window_aggregates_one_entity_per_bucket(self):
        plan = SearchAggregation(fields=("category",), size=4)
        self.assertEqual(plan.hit_limit(), 1)
        self.assertEqual(plan.entry_count(), 4)


if __name__ == "__main__":
    unittest.main()
