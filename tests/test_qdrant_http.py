"""Loopback HTTP test for the Qdrant client, preparer and profiler.

The other Qdrant tests use a fake client object; this one exercises the real ``urllib`` path --
method, URL, query string and ``api-key`` header -- against a minimal Qdrant-shaped server. It is
still hermetic: no vector database is involved.
"""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from vdbsmith.adapters.qdrant import QdrantAdapter
from vdbsmith.executor import HttpExecutor
from vdbsmith.models import Phase, QueryKind, QuerySpec
from vdbsmith.qdrant_setup import QdrantDataPreparer, QdrantProfiler, QdrantSetupConfig

POINTS = [
    {"id": 0, "payload": {"doc_id": 0, "price": 10, "category": "a"}},
    {"id": 1, "payload": {"doc_id": 1, "price": 20, "category": "b"}},
]


class _Handler(BaseHTTPRequestHandler):
    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _record(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        body = json.loads(raw) if raw else None
        self.server.calls.append(
            {
                "method": self.command,
                "path": urlparse(self.path).path,
                "query": parse_qs(urlparse(self.path).query),
                "body": body,
                "api_key": self.headers.get("api-key"),
            }
        )
        return body

    def do_GET(self):  # noqa: N802
        self._record()
        path = urlparse(self.path).path
        if path.endswith("/exists"):
            self._send({"result": {"exists": False}, "status": "ok"})
        else:
            self._send({"result": {}, "status": "ok"})

    def do_PUT(self):  # noqa: N802
        self._record()
        self._send({"result": {"operation_id": 1, "status": "completed"}, "status": "ok"})

    def do_POST(self):  # noqa: N802
        body = self._record()
        path = urlparse(self.path).path
        if path.endswith("/points/count"):
            self._send({"result": {"count": len(POINTS)}, "status": "ok"})
        elif path.endswith("/points/scroll"):
            offset = (body or {}).get("offset")
            points = POINTS[offset:] if isinstance(offset, int) else POINTS
            self._send({"result": {"points": points, "next_page_offset": None}, "status": "ok"})
        elif path.endswith("/points/query"):
            self._send(
                {
                    "result": {
                        "points": [
                            {
                                "id": 7,
                                "version": 3,
                                "score": 0.93,
                                "payload": {"doc_id": 0, "price": 10, "category": "a"},
                            }
                        ]
                    },
                    "status": "ok",
                }
            )
        else:
            self._send({"result": {"points": []}, "status": "ok"})

    def log_message(self, *args):  # silence
        pass


class QdrantLoopbackTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.calls = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        host, port = self.server.server_address[:2]
        self.document = {
            "vdb": "qdrant",
            "connection": {
                "uri": f"http://{host}:{port}",
                "token": "secret",
                "timeout": 5,
            },
            "dataset": {
                "collection": "demo",
                "primary_field": "id",
                "named_vectors": True,
                "vector_fields": [
                    {"name": "embedding", "dimension": 3, "metric": "COSINE"},
                ],
                "scalar_fields": {"doc_id": "int", "price": "int", "category": "string"},
                "row_count": 2,
                "batch_size": 1,
                "seed": 3,
            },
        }
        self.config = QdrantSetupConfig.from_dict(self.document)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_prepare_uses_the_documented_methods_paths_and_api_key(self):
        summary = QdrantDataPreparer(self.config).prepare()
        self.assertEqual(summary["upserted"], 2)
        self.assertTrue(summary["created"])
        calls = self.server.calls
        self.assertEqual(calls[0]["method"], "GET")
        self.assertEqual(calls[0]["path"], "/collections/demo/exists")
        self.assertEqual(calls[0]["api_key"], "secret")
        create = [call for call in calls if call["method"] == "PUT" and call["path"] == "/collections/demo"]
        self.assertEqual(len(create), 1)
        indexes = [call for call in calls if call["path"] == "/collections/demo/index"]
        self.assertEqual(len(indexes), 3)
        self.assertTrue(all(call["query"] == {"wait": ["true"]} for call in indexes))
        batches = [call for call in calls if call["path"] == "/collections/demo/points"]
        self.assertEqual(len(batches), 2)
        self.assertTrue(all(call["query"] == {"wait": ["true"]} for call in batches))
        point = batches[0]["body"]["points"][0]
        self.assertEqual(point["id"], 0)
        self.assertEqual(set(point["vector"]), {"embedding"})
        self.assertIn("category", point["payload"])

    def test_profiler_reads_an_exact_count_and_scrolls_the_payloads(self):
        row_count, columns = QdrantProfiler(self.config).profile()
        self.assertEqual(row_count, 2)
        self.assertEqual(columns["doc_id"].counts, {0: 1, 1: 1})
        self.assertEqual(columns["category"].counts, {"a": 1, "b": 1})
        count_calls = [call for call in self.server.calls if call["path"].endswith("/points/count")]
        self.assertEqual(len(count_calls), 1)
        self.assertEqual(count_calls[0]["body"], {"exact": True})
        scroll = [call for call in self.server.calls if call["path"].endswith("/points/scroll")]
        self.assertEqual(len(scroll), 1)
        self.assertEqual(scroll[0]["body"]["with_payload"], ["doc_id", "price", "category"])
        self.assertFalse(scroll[0]["body"]["with_vector"])

    def test_adapter_and_executor_agree_on_a_qdrant_success_response(self):
        query = QuerySpec(
            query_id="q-http",
            kind=QueryKind.VECTOR,
            phase=Phase.VALID,
            collection="demo",
            vector_field="embedding",
            vector=[0.1, 0.2, 0.3],
            limit=5,
            metric="COSINE",
            output_fields=("doc_id", "category"),
        )
        request = QdrantAdapter().serialize(query)
        host, port = self.server.server_address[:2]
        result = HttpExecutor(
            f"http://{host}:{port}",
            timeout=5,
            default_headers={"api-key": "secret"},
        ).execute(request)
        self.assertTrue(result.succeeded)
        self.assertEqual(result.vdb_code, 0)
        rows = QdrantAdapter().rows(result)
        self.assertEqual(rows, [{"doc_id": 0, "price": 10, "category": "a", "id": 7, "score": 0.93}])
        query_call = [call for call in self.server.calls if call["path"].endswith("/points/query")]
        self.assertEqual(query_call[0]["api_key"], "secret")
        self.assertEqual(query_call[0]["body"]["limit"], 5)


if __name__ == "__main__":
    unittest.main()
