"""Unit tests for JSON/Array raw filters."""

from __future__ import annotations

import unittest
from dataclasses import replace

from support import make_state

from vdbsmith.adapters.milvus import render_milvus
from vdbsmith.generator import QueryGenerator
from vdbsmith.models import Phase, RawFilter
from vdbsmith.oracles import Observation, check_filter


class JsonArrayFilterTests(unittest.TestCase):
    def test_raw_filter_renders_verbatim(self):
        expression = 'meta["color"] == "red" && array_contains(tags, "a")'
        self.assertEqual(render_milvus(RawFilter(expression)), expression)

    def test_generator_marks_json_array_queries(self):
        state = replace(
            make_state(),
            json_fields=("meta",),
            array_fields={"tags": "string", "nums": "int"},
        )
        generator = QueryGenerator(state, seed=7, scalar_query_rate=1.0, json_array_rate=1.0)
        queries = list(generator.generate(40, Phase.RANDOM))
        self.assertTrue(any(query.json_array_filter for query in queries))
        for query in queries:
            if query.json_array_filter:
                self.assertIsInstance(query.filter, RawFilter)

    def test_filter_oracle_skips_raw_expression(self):
        state = make_state()
        query = list(QueryGenerator(state, seed=7).generate(1, Phase.RANDOM))[0]
        query = replace(
            query,
            filter=RawFilter('meta["color"] == "red"'),
            json_array_filter=True,
            limit=1,
        )
        observation = Observation(
            query=query,
            rows=[{"id": 1}],
            collection_rows=1,
        )
        self.assertEqual(check_filter(observation), [])


if __name__ == "__main__":
    unittest.main()
