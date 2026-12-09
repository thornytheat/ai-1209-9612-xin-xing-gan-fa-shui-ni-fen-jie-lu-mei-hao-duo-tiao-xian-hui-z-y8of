"""Standard-library ThreadingHTTPServer API for calciner coal scale service."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from calciner_coal_scale.ash_scale_fence import StaleRuleFenceError
from calciner_coal_scale.cement_wal_ckpt import LedgerNotFoundError, OptimisticLockError
from calciner_coal_scale.clinker_pad_mask import CoalScaleSpec
from calciner_coal_scale.extreme_coal_guard import ExtremeCoalGuardError
from calciner_coal_scale.kiln_feed_stream import StreamValidationError

from .coordinator import CalcinerCoordinator

REGISTERED_ROUTES = (
    "GET /healthz",
    "GET /routes",
    "GET /api/v1/calciner/state",
    "GET /api/v1/calciner/parity",
    "POST /api/v1/calciner/ingest",
    "POST /api/v1/calciner/retract",
    "POST /api/v1/calciner/rules/rollback",
    "POST /api/v1/calciner/guard/arbitrate",
    "GET /api/v1/calciner/guard/evidence",
    "GET /api/v1/calciner/ledger/reconcile",
)


class CalcinerRouter:
    """Testable pure-Python HTTP route dispatcher backed by CalcinerCoordinator."""

    def __init__(self, coordinator: CalcinerCoordinator) -> None:
        self.coordinator = coordinator

    def dispatch(self, method: str, path: str, body: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path/body tuple into (status_code, json_payload)."""
        parsed = urlparse(path)
        clean_path = parsed.path
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and clean_path == "/healthz":
                state = self.coordinator.get_state_summary()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "rule_version": state["rule_version"],
                    "lock_rev": state["lock_rev"],
                    "journal_mode": state["journal_mode"],
                }
            if upper_method == "GET" and clean_path == "/routes":
                return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}
            if upper_method == "GET" and clean_path == "/api/v1/calciner/state":
                return HTTPStatus.OK, self.coordinator.get_state_summary()
            if upper_method == "GET" and clean_path == "/api/v1/calciner/parity":
                return HTTPStatus.OK, self.coordinator.verify_parity().to_dict()
            if upper_method == "GET" and clean_path == "/api/v1/calciner/guard/evidence":
                rule_version = query.get("rule_version", [None])[0]
                return HTTPStatus.OK, {
                    "rule_version": rule_version or self.coordinator.get_state_summary()["rule_version"],
                    "evidence": self.coordinator.guard_evidence(rule_version),
                }
            if upper_method == "GET" and clean_path == "/api/v1/calciner/ledger/reconcile":
                rule_version = query.get("rule_version", [None])[0]
                return HTTPStatus.OK, self.coordinator.reconcile_ledger(rule_version)

            if upper_method == "POST":
                payload = json.loads(body.decode("utf-8")) if body else {}
                if clean_path == "/api/v1/calciner/ingest":
                    idempotency_key = str(payload.get("idempotency_key", "")).strip()
                    shard_id = str(payload.get("shard_id", "api-shard")).strip()
                    records = payload.get("records", [])
                    cutoff_ts = int(payload.get("window_cutoff_ts", 2_000_000_000))
                    expected_rev = payload.get("expected_lock_rev")
                    result = self.coordinator.ingest_shard(
                        idempotency_key=idempotency_key,
                        shard_id=shard_id,
                        raw_records=records,
                        window_cutoff_ts=cutoff_ts,
                        expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
                    )
                    return HTTPStatus.OK, result

                if clean_path == "/api/v1/calciner/guard/arbitrate":
                    records = payload.get("records", [])
                    cutoff_ts = int(payload.get("window_cutoff_ts", 2_000_000_000))
                    rule_version = payload.get("rule_version")
                    result = self.coordinator.arbitrate_window(
                        raw_records=records,
                        window_cutoff_ts=cutoff_ts,
                        rule_version=str(rule_version) if rule_version else None,
                    )
                    return HTTPStatus.OK, result

                if clean_path == "/api/v1/calciner/retract":
                    idempotency_key = str(payload.get("idempotency_key", "")).strip()
                    reason = str(payload.get("reason", "api_retraction"))
                    expected_rev = payload.get("expected_lock_rev")
                    result = self.coordinator.retract_shard(
                        idempotency_key=idempotency_key,
                        reason=reason,
                        expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
                    )
                    return HTTPStatus.OK, result

                if clean_path == "/api/v1/calciner/rules/rollback":
                    if "register_rule" in payload and isinstance(payload["register_rule"], dict):
                        r = payload["register_rule"]
                        spec = CoalScaleSpec(
                            rule_version=str(r["rule_version"]),
                            base_qnet_kj_per_kg=float(r.get("base_qnet_kj_per_kg", 22600.0)),
                            ash_penalty_coeff=float(r.get("ash_penalty_coeff", 0.012)),
                            moisture_penalty_coeff=float(r.get("moisture_penalty_coeff", 0.018)),
                            scale_multiplier=float(r.get("scale_multiplier", 1.0)),
                            clinker_target_kcal_per_kg=float(r.get("clinker_target_kcal_per_kg", 735.0)),
                        )
                        new_rev = self.coordinator.register_and_activate_rule(spec)
                        return HTTPStatus.OK, {"activated_rule": spec.rule_version, "lock_rev": new_rev}

                    target_rule = str(payload.get("target_rule_version", "")).strip()
                    expected_rev = payload.get("expected_lock_rev")
                    result = self.coordinator.rollback_rule(
                        target_rule_version=target_rule,
                        expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
                    )
                    return HTTPStatus.OK, result

            return HTTPStatus.NOT_FOUND, {
                "error": "not_found",
                "method": upper_method,
                "path": clean_path,
            }
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except StaleRuleFenceError as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "stale_rule_fenced", "detail": str(exc)}
        except ExtremeCoalGuardError as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "coal_guard_evaluation_failed", "detail": str(exc)}
        except LedgerNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "ledger_not_found", "detail": str(exc)}
        except (StreamValidationError, ValueError, KeyError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)}


def make_handler_class(router: CalcinerRouter) -> type[BaseHTTPRequestHandler]:
    """Create a BaseHTTPRequestHandler bound to a CalcinerRouter instance."""

    class CalcinerRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status_code, payload = router.dispatch("GET", self.path)
            self._send_json(status_code, payload)

        def do_POST(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            status_code, payload = router.dispatch("POST", self.path, raw_body)
            self._send_json(status_code, payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    return CalcinerRequestHandler


def create_http_server(
    host: str,
    port: int,
    coordinator: CalcinerCoordinator,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer exposing calciner REST routes."""
    router = CalcinerRouter(coordinator)
    handler_cls = make_handler_class(router)
    return ThreadingHTTPServer((host, port), handler_cls)
