"""Unit tests for coordinator rollback propagation, HTTP router, and CLI commands."""

from contextlib import redirect_stdout
import io
import json
import threading
import unittest
import urllib.request

from calciner_coal_scale.cli import main as cli_main
from calciner_coal_scale.clinker_pad_mask import CoalScaleSpec
from calciner_coal_scale.coordinator import CalcinerCoordinator
from calciner_coal_scale.http_api import CalcinerRouter, create_http_server


class TestCliHttpAndCoordinator(unittest.TestCase):
    """Tests HTTP routes, unknown 404 JSON, CLI subcommands, and cross-module rollback."""

    def setUp(self) -> None:
        self.coord = CalcinerCoordinator(db_path=":memory:")
        self.router = CalcinerRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_healthz_routes_and_unknown_404_json(self) -> None:
        code, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")

        code_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        self.assertIn("POST /api/v1/calciner/ingest", routes["routes"])

        code_404, err = self.router.dispatch("GET", "/no/such/route")
        self.assertEqual(code_404, 404)
        self.assertEqual(err["error"], "not_found")

    def test_http_ingest_retract_and_state_roundtrip(self) -> None:
        samples, cutoff = self.coord.stream.generate_plant_samples(num_lines=2, samples_per_line=4)
        payload = json.dumps({
            "idempotency_key": "http-shard-1",
            "shard_id": "k-http",
            "window_cutoff_ts": cutoff,
            "expected_lock_rev": 0,
            "records": [s.to_dict() for s in samples],
        }).encode("utf-8")
        code, res = self.router.dispatch("POST", "/api/v1/calciner/ingest", payload)
        self.assertEqual(code, 200)
        self.assertEqual(res["lock_rev"], 1)

        code_s, state = self.router.dispatch("GET", "/api/v1/calciner/state")
        self.assertEqual(code_s, 200)
        self.assertGreater(state["heat_summary"]["active_count"], 0)

        retract_body = json.dumps({
            "idempotency_key": "http-shard-1",
            "reason": "test_retract",
            "expected_lock_rev": 1,
        }).encode("utf-8")
        code_ret, ret_res = self.router.dispatch("POST", "/api/v1/calciner/retract", retract_body)
        self.assertEqual(code_ret, 200)
        self.assertEqual(ret_res["remaining_shard_count"], 0)

    def test_http_parity_and_conflict_status_codes(self) -> None:
        code, parity = self.router.dispatch("GET", "/api/v1/calciner/parity")
        self.assertEqual(code, 200)
        self.assertTrue(parity["passed"])

        bad_ingest = json.dumps({
            "idempotency_key": "conflict-1",
            "shard_id": "s1",
            "window_cutoff_ts": 2_000_000_000,
            "expected_lock_rev": 99,
            "records": [],
        }).encode("utf-8")
        code_c, err_c = self.router.dispatch("POST", "/api/v1/calciner/ingest", bad_ingest)
        self.assertEqual(code_c, 409)
        self.assertEqual(err_c["error"], "optimistic_lock_conflict")

    def test_cross_module_rule_rollback_propagates_across_masker_fence_and_wal(self) -> None:
        v2 = CoalScaleSpec(rule_version="cal-2026.02", scale_multiplier=1.12)
        rev_v2 = self.coord.register_and_activate_rule(v2)
        self.assertEqual(self.coord.masker.current_spec.rule_version, "cal-2026.02")
        self.assertEqual(self.coord.fence.active_rule_version, "cal-2026.02")

        samples_v2, cutoff_v2 = self.coord.stream.generate_plant_samples(
            num_lines=2, samples_per_line=3, rule_version="cal-2026.02", include_padding=False
        )
        self.coord.ingest_shard("rb-v2", "shard-v2", samples_v2, cutoff_v2, expected_lock_rev=rev_v2)
        rb = self.coord.rollback_rule("cal-2026.01")

        self.assertEqual(rb["active_rule_version"], "cal-2026.01")
        self.assertEqual(self.coord.masker.current_spec.rule_version, "cal-2026.01")
        self.assertEqual(self.coord.fence.active_rule_version, "cal-2026.01")
        self.assertIn("cal-2026.02", self.coord.fence.fenced_versions)
        self.assertEqual(self.coord.heat_state.active_count, 0)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay_commands(self) -> None:
        for argv in (["demo"], ["bench", "--items", "60"], ["fault-replay"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)
