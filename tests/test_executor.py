"""Invariants for the HTTP executor and backend status extraction.

The executor is tested against a real loopback HTTP server rather than a patched
``urlopen``: the behaviour under test is exactly the HTTP plumbing, and a stub would
reproduce the assumption being checked instead of the wire format. Nothing here talks to a
real vector database, so the suite stays hermetic.
"""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from support import PROJECT_ROOT

from vdbsmith.executor import ExecutionResult, HttpExecutor, vdb_status
from vdbsmith.models import Request


class _Handler(BaseHTTPRequestHandler):
    """Answers every POST with the response the test installed on the server."""

    def do_POST(self):  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        self.server.received_headers = dict(self.headers)
        body = self.server.response_body.encode("utf-8")
        self.send_response(self.server.response_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence the default stderr logging
        pass


def _request(body: dict | None = None) -> Request:
    return Request("POST", "/v2/vectordb/entities/search", {"Content-Type": "application/json"}, body or {"limit": 5})


def _server(status: int = 200, body: str = '{"code": 0}') -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.response_status = status
    server.response_body = body
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class VdbStatusTests(unittest.TestCase):
    def test_milvus_error_body_yields_code_and_message(self):
        code, message = vdb_status('{"code":1100,"message":"cannot parse expression"}')
        self.assertEqual(code, 1100)
        self.assertEqual(message, "cannot parse expression")

    def test_success_body_yields_code_zero(self):
        self.assertEqual(vdb_status('{"code":0,"data":[]}'), (0, None))

    def test_alternative_status_keys_are_recognised(self):
        self.assertEqual(vdb_status('{"error_code":7,"msg":"nope"}'), (7, "nope"))
        self.assertEqual(vdb_status('{"status":"error","message":"bad"}'), ("error", "bad"))

    def test_body_without_a_status_key_is_not_interpreted_as_success(self):
        self.assertEqual(vdb_status('{"data":[]}'), (None, None))

    def test_qdrant_success_status_is_normalised_to_code_zero(self):
        # Qdrant answers every successful request with ``"status": "ok"``. Normalising that to
        # the framework's zero code keeps it distinguishable from "no status key", so the engine
        # does not classify a successful body as an unparseable response.
        self.assertEqual(vdb_status('{"result":{},"status":"ok","time":0.001}'), (0, None))

    def test_qdrant_error_status_object_carries_the_message(self):
        code, message = vdb_status('{"status":{"error":"Format error in JSON body"},"time":0.001}')
        self.assertEqual(code, "error")
        self.assertEqual(message, "Format error in JSON body")

    def test_unparseable_body_is_not_interpreted_as_success(self):
        for body in ("", "not json", "<html>502</html>", "[1,2,3]", "null"):
            with self.subTest(body=body):
                self.assertEqual(vdb_status(body), (None, None))


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.server = _server()
        host, port = self.server.server_address[:2]
        self.executor = HttpExecutor(f"http://{host}:{port}", timeout=5)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def respond(self, status: int, body: str) -> None:
        self.server.response_status = status
        self.server.response_body = body

    def test_milvus_rejection_is_visible_despite_http_200(self):
        self.respond(200, json.dumps({"code": 1801, "message": "cannot find a vector field"}))
        result = self.executor.execute(_request())
        self.assertEqual(result.status, 200)
        self.assertIsNone(result.error)
        self.assertEqual(result.vdb_code, 1801)
        self.assertIn("cannot find a vector field", result.vdb_message)
        self.assertFalse(result.succeeded)

    def test_successful_search_reports_success(self):
        self.respond(200, json.dumps({"code": 0, "data": [{"id": 1}]}))
        result = self.executor.execute(_request())
        self.assertEqual(result.vdb_code, 0)
        self.assertIsNone(result.vdb_message)
        self.assertTrue(result.succeeded)

    def test_body_is_retained_and_counted(self):
        body = json.dumps({"code": 0, "data": [{"id": 1}]})
        self.respond(200, body)
        result = self.executor.execute(_request())
        self.assertEqual(result.body, body)
        self.assertEqual(result.response_bytes, len(body.encode("utf-8")))

    def test_http_error_status_and_body_are_both_captured(self):
        self.respond(503, json.dumps({"code": 1, "message": "not ready"}))
        result = self.executor.execute(_request())
        self.assertEqual(result.status, 503)
        self.assertEqual(result.vdb_code, 1)
        self.assertEqual(result.vdb_message, "not ready")

    def test_plain_http_error_without_a_json_status(self):
        self.respond(404, "<html>not found</html>")
        result = self.executor.execute(_request())
        self.assertEqual(result.status, 404)
        self.assertIsNone(result.vdb_code)
        self.assertEqual(result.body, "<html>not found</html>")

    def test_unreachable_target_reports_an_error_and_no_status(self):
        executor = HttpExecutor("http://127.0.0.1:1", timeout=5)
        result = executor.execute(_request())
        self.assertIsNone(result.status)
        self.assertIsNotNone(result.error)
        self.assertIsNone(result.vdb_code)
        self.assertEqual(result.response_bytes, 0)
        self.assertFalse(result.succeeded)

    def test_default_headers_reach_the_server(self):
        self.respond(200, '{"code":0}')
        HttpExecutor(self.executor.target, timeout=5, default_headers={"Authorization": "Bearer root:Milvus"}).execute(_request())
        self.assertEqual(self.server.received_headers.get("Authorization"), "Bearer root:Milvus")

    def test_request_headers_override_default_headers(self):
        self.respond(200, '{"code":0}')
        executor = HttpExecutor(self.executor.target, timeout=5, default_headers={"Content-Type": "text/plain"})
        executor.execute(_request())
        self.assertEqual(self.server.received_headers.get("Content-Type"), "application/json")


class ExecutionResultShapeTests(unittest.TestCase):
    def test_succeeded_requires_a_2xx_and_no_error(self):
        self.assertTrue(ExecutionResult(200, 1.0, 10).succeeded)
        self.assertTrue(ExecutionResult(201, 1.0, 10).succeeded)
        self.assertFalse(ExecutionResult(500, 1.0, 10).succeeded)
        self.assertFalse(ExecutionResult(None, 1.0, 0, error="refused").succeeded)
        self.assertFalse(ExecutionResult(200, 1.0, 10, vdb_code=1100).succeeded)

    def test_a_qdrant_style_success_body_succeeds(self):
        body = '{"result": {}, "status": "ok"}'
        result = ExecutionResult(200, 1.0, len(body), body=body, vdb_code=None)
        self.assertTrue(result.succeeded)

    def test_new_fields_have_backwards_compatible_defaults(self):
        legacy = ExecutionResult(status=200, elapsed_ms=2.0, response_bytes=4, error=None)
        self.assertEqual(legacy.body, "")
        self.assertIsNone(legacy.vdb_code)
        self.assertIsNone(legacy.vdb_message)

    def test_engine_serializes_every_field_into_the_outcome(self):
        # The engine publishes ``result.__dict__``; the CLI therefore exposes the body and
        # the backend code without further changes.
        self.assertEqual(
            set(ExecutionResult(200, 1.0, 10).__dict__),
            {"status", "elapsed_ms", "response_bytes", "error", "body", "vdb_code", "vdb_message"},
        )


if __name__ == "__main__":
    unittest.main()
