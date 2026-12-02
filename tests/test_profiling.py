"""Baseline invariants for data profiling: what the generator learns about a collection."""

from __future__ import annotations

import unittest

from support import make_state  # noqa: F401

from vdbsmith.milvus_setup import MilvusProfiler, MilvusSetupConfig, MilvusSetupError
from vdbsmith.state import ColumnProfile, StateProfile, summarize_columns


class SummarizeColumnsTests(unittest.TestCase):
    def rows(self) -> list[dict]:
        return [
            {"year": 1, "category": "alpha", "active": True},
            {"year": 2, "category": "beta", "active": False},
            {"year": 2, "category": "alpha", "active": True},
            {"year": 10, "category": "group-1", "active": True},
        ]

    def test_values_are_deduplicated_in_first_seen_order(self):
        profiles = summarize_columns(["category"], self.rows())
        self.assertEqual(profiles["category"].values, ("alpha", "beta", "group-1"))
        self.assertEqual(profiles["category"].distinct, 3)
        self.assertEqual(profiles["category"].sampled, 4)

    def test_integers_expose_their_range_but_booleans_do_not(self):
        profiles = summarize_columns(["year", "active"], self.rows())
        self.assertEqual((profiles["year"].minimum, profiles["year"].maximum), (1, 10))
        self.assertIsNone(profiles["active"].minimum)
        self.assertIsNone(profiles["active"].maximum)
        self.assertEqual(set(profiles["active"].values), {True, False})

    def test_a_high_cardinality_column_is_sampled_evenly_instead_of_truncated(self):
        rows = [{"n": value} for value in range(100)]
        profile = summarize_columns(["n"], rows, value_limit=10).get("n")
        self.assertEqual(len(profile.values), 10)
        self.assertEqual(profile.distinct, 100)
        # Even sampling keeps the span, unlike taking the first ten values.
        self.assertLess(profile.values[0], profile.values[-1])
        self.assertGreater(profile.values[-1], 50)

    def test_missing_and_unusable_values_are_skipped(self):
        rows = [{"a": None}, {"b": 1}, {"a": 2}, {"a": [1, 2]}, "not a row"]
        profile = summarize_columns(["a"], rows)["a"]
        self.assertEqual(profile.values, (2,))
        self.assertEqual(profile.sampled, 3)

    def test_a_field_absent_from_every_row_profiles_as_empty(self):
        profile = summarize_columns(["missing"], self.rows())["missing"]
        self.assertEqual(profile.values, ())
        self.assertEqual(profile.sampled, 0)
        self.assertIsNone(profile.minimum)


class StateProfileColumnTests(unittest.TestCase):
    def test_a_profile_for_an_undeclared_field_is_refused(self):
        state = StateProfile(
            collection="demo",
            vector_fields={"embedding": 4},
            scalar_fields={"year": "int"},
            columns={"category": ColumnProfile(field="category", values=("a",))},
        )
        with self.assertRaises(ValueError):
            state.validate()

    def test_a_profile_has_to_describe_its_own_field(self):
        state = StateProfile(
            collection="demo",
            vector_fields={"embedding": 4},
            scalar_fields={"year": "int"},
            columns={"year": ColumnProfile(field="other", values=(1,))},
        )
        with self.assertRaises(ValueError):
            state.validate()

    def test_a_matching_profile_validates_and_keeps_the_default_row_count(self):
        state = StateProfile(
            collection="demo",
            vector_fields={"embedding": 4},
            scalar_fields={"year": "int"},
            columns={"year": ColumnProfile(field="year", values=(1, 2), minimum=1, maximum=2)},
        )
        state.validate()
        self.assertEqual(state.row_count, 100)


class ProfilerTests(unittest.TestCase):
    """The profiler is exercised through a stub client: the transport is Milvus' business."""

    class StubClient:
        def __init__(self, replies: dict) -> None:
            self.replies = replies
            self.calls: list[tuple[str, dict]] = []

        def post(self, endpoint: str, payload: dict) -> dict:
            self.calls.append((endpoint, payload))
            reply = self.replies[endpoint]
            # A list is a queue of replies for an endpoint used more than once in a test, an
            # exception is a rejected call; anything else is the one reply to return.
            if isinstance(reply, list):
                return reply.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

    def config(self) -> MilvusSetupConfig:
        return MilvusSetupConfig.from_dict(
            {
                "connection": {"uri": "http://localhost:19530"},
                "dataset": {
                    "collection": "demo",
                    "vector_field": "embedding",
                    "dimension": 4,
                    "scalar_fields": {"year": "int", "category": "string"},
                },
            }
        )

    def profiler(self, replies: dict) -> MilvusProfiler:
        profiler = MilvusProfiler(self.config())
        profiler.client = self.StubClient(replies)
        return profiler

    def replies(self, reported: int, counted: int) -> dict:
        return {
            "/v2/vectordb/collections/get_stats": {"code": 0, "data": {"rowCount": reported}},
            "/v2/vectordb/entities/query": {"code": 0, "data": [{"count(*)": counted}]},
        }

    def test_the_statistics_count_is_cross_checked_against_the_live_count(self):
        profiler = self.profiler(self.replies(reported=2400, counted=1200))
        self.assertEqual(profiler.row_count(), 1200)
        # The number the statistics claimed stays on the object for the archive to report.
        self.assertEqual(profiler.reported_row_count, 2400)
        self.assertEqual(profiler.row_count_source, "count(*)")

    def test_an_agreeing_statistics_count_is_reported_as_such(self):
        profiler = self.profiler(self.replies(reported=1000, counted=1000))
        self.assertEqual(profiler.row_count(), 1000)
        self.assertEqual(profiler.reported_row_count, 1000)

    def test_the_cross_check_asks_for_the_count_aggregation_only(self):
        profiler = self.profiler(self.replies(reported=10, counted=10))
        profiler.row_count()
        endpoint, payload = profiler.client.calls[1]
        self.assertEqual(endpoint, "/v2/vectordb/entities/query")
        self.assertEqual(payload["outputFields"], [MilvusProfiler.COUNT_OUTPUT_FIELD])
        self.assertEqual(payload["filter"], "")

    def test_a_backend_without_the_aggregation_keeps_its_statistics(self):
        profiler = self.profiler(
            {
                "/v2/vectordb/collections/get_stats": {"code": 0, "data": {"rowCount": 1234}},
                "/v2/vectordb/entities/query": MilvusSetupError("Milvus rejected the aggregation"),
            }
        )
        self.assertEqual(profiler.row_count(), 1234)
        self.assertEqual(profiler.reported_row_count, 1234)
        self.assertEqual(profiler.row_count_source, "stats")

    def test_an_unusable_count_reply_falls_back_instead_of_raising(self):
        for data in ([], [{}], [{"count(*)": "many"}], "not a list"):
            with self.subTest(data=data):
                profiler = self.profiler(
                    {
                        "/v2/vectordb/collections/get_stats": {"code": 0, "data": {"rowCount": 50}},
                        "/v2/vectordb/entities/query": {"code": 0, "data": data},
                    }
                )
                self.assertEqual(profiler.row_count(), 50)
                self.assertEqual(profiler.row_count_source, "stats")

    def test_columns_are_read_with_an_empty_filter_and_bounded_limit(self):
        replies = {
            "/v2/vectordb/entities/query": {
                "code": 0,
                "data": [{"year": 1, "category": "a"}, {"year": 2, "category": "b"}],
            }
        }
        profiler = self.profiler(replies)
        columns = profiler.columns(sample_limit=99)
        request = profiler.client.calls[0]
        self.assertEqual(request[0], "/v2/vectordb/entities/query")
        self.assertEqual(request[1]["filter"], "")
        self.assertEqual(request[1]["limit"], 99)
        self.assertEqual(request[1]["outputFields"], ["year", "category"])
        self.assertEqual(columns["category"].values, ("a", "b"))

    def test_the_sample_limit_never_exceeds_what_milvus_accepts(self):
        replies = {"/v2/vectordb/entities/query": {"code": 0, "data": []}}
        profiler = self.profiler(replies)
        profiler.columns(sample_limit=10**9)
        self.assertEqual(profiler.client.calls[0][1]["limit"], MilvusProfiler.SAMPLE_LIMIT)

    def test_a_collection_without_scalars_needs_no_query(self):
        config = MilvusSetupConfig.from_dict(
            {
                "connection": {"uri": "http://localhost:19530"},
                "dataset": {"collection": "demo", "vector_field": "embedding", "dimension": 4},
            }
        )
        profiler = MilvusProfiler(config)
        profiler.client = self.StubClient({})
        self.assertEqual(profiler.columns(), {})
        self.assertEqual(profiler.client.calls, [])

    def test_profile_returns_both_halves(self):
        replies = {
            "/v2/vectordb/collections/get_stats": {"code": 0, "data": {"rowCount": 1000}},
            "/v2/vectordb/entities/query": [
                {"code": 0, "data": [{"count(*)": 1000}]},  # the row-count cross-check
                {"code": 0, "data": [{"year": 7, "category": "a"}]},  # the column sample
            ],
        }
        profiler = self.profiler(replies)
        row_count, columns = profiler.profile()
        self.assertEqual(row_count, 1000)
        self.assertEqual(set(columns), {"year", "category"})
        self.assertEqual(columns["year"].values, (7,))


    def test_text_profiles_batch_the_analyzer_over_the_documents(self):
        config = MilvusSetupConfig.from_dict(
            {
                "connection": {"uri": "http://localhost:19530"},
                "dataset": {
                    "collection": "demo",
                    "vector_field": "embedding",
                    "dimension": 4,
                    "text_fields": [{
                        "name": "text",
                        "max_length": 512,
                        "function_output": "text_sparse",
                        "enable_match": True,
                        "analyzer_params": {"type": "standard"},
                    }],
                },
            }
        )
        profiler = MilvusProfiler(config)
        profiler.client = self.StubClient({
            "/v2/vectordb/collections/get_stats": {"code": 0, "data": {"rowCount": 2}},
            "/v2/vectordb/entities/query": [
                {"code": 0, "data": [{"count(*)": 2}]},
                {"code": 0, "data": [
                    {"id": 1, "text": "wireless camera"},
                    {"id": 2, "text": "camera desk"},
                ]},
            ],
            "/v2/vectordb/common/run_analyzer": {"code": 0, "data": {"results": [
                {"tokens": [{"token": "wireless"}, {"token": "camera"}]},
                {"tokens": [{"token": "camera"}, {"token": "desk"}]},
            ]}},
        })
        profiles = profiler.text_profiles()
        profile = profiles["text"]
        self.assertEqual(profile.sparse_field, "text_sparse")
        self.assertEqual(profile.documents, 2)
        self.assertEqual(profile.token_ids["camera"], frozenset({1, 2}))
        self.assertEqual(profile.token_ids["wireless"], frozenset({1}))
        self.assertEqual(profile.id_tokens[1], ("wireless", "camera"))
        analyzer_call = profiler.client.calls[-1]
        self.assertEqual(analyzer_call[0], "/v2/vectordb/common/run_analyzer")
        self.assertEqual(analyzer_call[1]["fieldName"], "text")
        self.assertEqual(analyzer_call[1]["text"], ["wireless camera", "camera desk"])


if __name__ == "__main__":
    unittest.main()
