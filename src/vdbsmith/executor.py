"""Minimal HTTP executor. Authentication/TLS customization belongs in subclasses.

Most vector databases answer *every* request with HTTP 200 and report the real outcome in
the JSON body. Milvus does exactly that: an unparseable filter, a top-k of 0 or a vector of
the wrong dimension all arrive as ``200`` with ``{"code": 1100, ...}`` or
``{"code": 1801, ...}``. The HTTP status alone therefore says nothing about whether a query
was accepted, so the body is kept and the backend's own status code is lifted into
``vdb_code`` / ``vdb_message``. Backends that do use HTTP failures degrade to the status code.
"""

from dataclasses import dataclass
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request as UrlRequest, urlopen

from .models import Request

# Body keys carrying the backend's own result code. The first one present wins.
VDB_STATUS_KEYS: tuple[str, ...] = ("code", "status", "error_code", "statusCode")


@dataclass
class ExecutionResult:
    status: int | None
    elapsed_ms: float
    response_bytes: int
    error: str | None = None
    body: str = ""
    vdb_code: int | str | None = None
    vdb_message: str | None = None

    @property
    def succeeded(self) -> bool:
        """Whether the backend reports a successful operation, not merely a 2xx status.

        The HTTP status is the transport-level answer; ``vdb_code`` is the body-level one. A
        backend may use either (Milvus answers 200 with code 0, Qdrant answers 200 with
        ``status: "ok"``), so both have to agree before an outcome counts as a success.
        """
        return (
            isinstance(self.status, int)
            and 200 <= self.status < 300
            and self.error is None
            and self.vdb_code in (None, 0, "0", "OK")
        )


def vdb_status(body: str) -> tuple[int | str | None, str | None]:
    """Extract ``(code, message)`` from a backend response body.

    Returns ``(None, None)`` for a body that is not a JSON object with a recognised code,
    so a failed parse can never be mistaken for a successful operation.

    The two common REST conventions are both understood:

    * Milvus: ``{"code": 0|1100, "message": "..."}`` -- the numeric code is the outcome;
    * Qdrant: ``{"status": "ok", ...}`` for success and ``{"status": {"error": "..."}}`` for a
      refusal -- the string ``ok`` is not an error code, and a nested status object carries the
      message rather than a code. Treating ``ok`` as a code was what made every Qdrant success
      look like a failure.
    """
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None, None
    if not isinstance(payload, dict):
        return None, None
    code: int | str | None = None
    message: str | None = None
    for key in VDB_STATUS_KEYS:
        if key not in payload:
            continue
        value = payload[key]
        if key == "status" and isinstance(value, str) and value.lower() == "ok":
            # Normalise the string success marker to the framework's zero code. Leaving it as
            # ``None`` would be indistinguishable from "no status key" and the engine would
            # classify a successful Qdrant body as an unparseable response.
            code = 0
            break
        if key == "status" and isinstance(value, dict):
            error = value.get("error")
            if error:
                code = "error"
                message = str(error)
            break
        code = value
        break
    fallback = payload.get("message") or payload.get("msg")
    if message is None and fallback is not None:
        message = str(fallback)
    return code, message


class HttpExecutor:
    def __init__(self, target: str, timeout: float = 10.0, default_headers: dict[str, str] | None = None):
        self.target = target.rstrip("/")
        self.timeout = timeout
        self.default_headers = default_headers or {}
        #: Every request this executor sent, including probes and verification queries. A run
        #: of N generated queries sends more than N requests, and the summary says how many.
        self.requests = 0

    def execute(self, request: Request) -> ExecutionResult:
        self.requests += 1
        payload = None if request.body is None else json.dumps(request.body).encode("utf-8")
        http_request = UrlRequest(
            self.target + request.path,
            data=payload,
            headers={**self.default_headers, **request.headers},
            method=request.method,
        )
        start = time.perf_counter()
        try:
            with urlopen(http_request, timeout=self.timeout) as response:
                body = response.read()
                status: int | None = response.status
                error = None
        except HTTPError as error_response:
            body = error_response.read()
            status = error_response.code
            error = None
        except (URLError, TimeoutError, OSError) as failure:
            return ExecutionResult(
                status=None,
                elapsed_ms=(time.perf_counter() - start) * 1000,
                response_bytes=0,
                error=str(failure),
            )

        text = body.decode("utf-8", errors="replace")
        code, message = vdb_status(text)
        return ExecutionResult(
            status=status,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            response_bytes=len(body),
            error=error,
            body=text,
            vdb_code=code,
            vdb_message=message,
        )
