"""Standard-library ThreadingHTTPServer API and direct request router."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from organ_hall_voicing.nave_acoustic_in.contracts import StopDivisionRecord
from organ_hall_voicing.organ_wal_repo.contracts import (
    CommitNotFoundError,
    IdempotencyConflictError,
    PolicyFenceError,
    RevisionConflictError,
    RevisionNotFoundError,
)
from organ_hall_voicing.pipeline import OrganVoicingPipeline
from organ_hall_voicing.voicing_weight_acc.contracts import StalePolicyFenceError


ROUTES_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL mode check"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API endpoints"},
    {"method": "POST", "path": "/api/v1/voicing/commit", "summary": "Commit causal voicing micro-batch"},
    {"method": "GET", "path": "/api/v1/voicing/revisions", "summary": "Query hall revision ledger and echo holds"},
    {"method": "POST", "path": "/api/v1/voicing/rollback", "summary": "Roll back revision and advance policy fence"},
    {"method": "POST", "path": "/api/v1/voicing/retract", "summary": "Retract late-zone batch with exact cancellation"},
)


class VoicingRouter:
    """Pure in-process HTTP router decoupled from socket transport for fast testing."""

    def __init__(self, pipeline: OrganVoicingPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "organ_hall_voicing",
                    "journal_mode": self._pipeline.repository.journal_mode(),
                }

            if upper_method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTES_MANIFEST)}

            if upper_method == "GET" and path == "/api/v1/voicing/revisions":
                hall_id = (query.get("hall_id") or ["default_hall"])[0]
                return HTTPStatus.OK, self._pipeline.get_revisions(hall_id)

            if upper_method == "POST" and path == "/api/v1/voicing/commit":
                payload = self._decode_json(body)
                return self._handle_commit(payload)

            if upper_method == "POST" and path == "/api/v1/voicing/rollback":
                payload = self._decode_json(body)
                hall_id = str(payload.get("hall_id", "default_hall"))
                target_rev = int(payload["target_revision_id"])
                return HTTPStatus.OK, self._pipeline.rollback_hall(hall_id, target_rev)

            if upper_method == "POST" and path == "/api/v1/voicing/retract":
                payload = self._decode_json(body)
                hall_id = str(payload.get("hall_id", "default_hall"))
                batch_key = str(payload["batch_key"])
                reason = str(payload.get("reason", "late_zone_retraction"))
                return HTTPStatus.OK, self._pipeline.retract_hall_batch(
                    hall_id,
                    batch_key,
                    reason=reason,
                )

            return HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path}

        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}
        except (RevisionNotFoundError, CommitNotFoundError) as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)}
        except (
            RevisionConflictError,
            PolicyFenceError,
            StalePolicyFenceError,
            IdempotencyConflictError,
        ) as exc:
            return HTTPStatus.CONFLICT, {"error": "concurrency_or_policy_conflict", "detail": str(exc)}

    def _decode_json(self, body: bytes) -> dict[str, Any]:
        if not body:
            raise ValueError("Request body must not be empty")
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Request JSON payload must be an object")
        return data

    def _handle_commit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        hall_id = str(payload.get("hall_id", "default_hall"))
        batch_key = str(payload["batch_key"])
        cutoff_ts = int(payload["cutoff_ts"])
        raw_records = payload.get("records")
        if not isinstance(raw_records, list):
            raise ValueError("'records' must be a JSON list")
        records = [StopDivisionRecord.from_dict(item) for item in raw_records]
        exp_rev = payload.get("expected_revision")
        pol_ver = payload.get("policy_version")
        micro_size = int(payload.get("micro_batch_size", 4))
        result = self._pipeline.commit_voicing_batch(
            hall_id=hall_id,
            batch_key=batch_key,
            records=records,
            cutoff_ts=cutoff_ts,
            expected_revision=None if exp_rev is None else int(exp_rev),
            policy_version=None if pol_ver is None else int(pol_ver),
            micro_batch_size=micro_size,
        )
        return HTTPStatus.OK, result


class VoicingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared VoicingRouter instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        router: VoicingRouter,
    ) -> None:
        self.router = router
        super().__init__(server_address, _VoicingRequestHandler)


class _VoicingRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 handler delegating all routes to VoicingRouter."""

    server: VoicingHTTPServer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status_code))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        status, payload = self.server.router.dispatch("GET", self.path)
        self._send_json(status, payload)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b""
        status, payload = self.server.router.dispatch("POST", self.path, raw_body)
        self._send_json(status, payload)


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
) -> tuple[VoicingHTTPServer, OrganVoicingPipeline]:
    """Instantiate pipeline, router, and ThreadingHTTPServer bound to host:port."""
    pipeline = OrganVoicingPipeline(db_path=db_path)
    router = VoicingRouter(pipeline)
    server = VoicingHTTPServer((host, port), router)
    return server, pipeline
