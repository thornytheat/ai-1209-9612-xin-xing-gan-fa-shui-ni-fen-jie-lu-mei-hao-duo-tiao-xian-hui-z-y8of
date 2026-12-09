"""Unit tests for extreme_coal_guard arbitration, split invariance, WAL evidence/reconciliation."""

import io
import json
from contextlib import redirect_stdout
import unittest

from calciner_coal_scale.cli import main as cli_main
from calciner_coal_scale.clinker_pad_mask import (
    ClinkerPadMaskService,
    CoalScaleSpec,
    ScaledClinkerRecord,
)
from calciner_coal_scale.coordinator import CalcinerCoordinator
from calciner_coal_scale.extreme_coal_guard import (
    DECISION_ACCEPT_TRANSITION,
    DECISION_DOWNWEIGHT,
    DECISION_EMPTY_BUCKET_ISOLATED,
    DECISION_ISOLATE,
    ExtremeCoalGuardPolicy,
    ExtremeCoalGuardService,
    GuardRuleMismatchError,
)
from calciner_coal_scale.http_api import CalcinerRouter
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample
from calciner_coal_scale.kiln_scale_probe import KilnScaleProbeService


RULE = "cal-2026.01"
BASE_TS = 1_760_000_000


def raw_sample(
    sample_id: str,
    line: str = "K1",
    tick: int = 0,
    *,
    flow: float = 14.5,
    meal: float = 225.0,
    qnet: float = 22600.0,
    ash: float = 18.0,
    moisture: float = 5.0,
    temp: float = 880.0,
    weight: float = 1.0,
    padding: bool = False,
    ts: int | None = None,
) -> KilnFeedSample:
    return KilnFeedSample(
        sample_id=sample_id,
        kiln_line_id=line,
        batch_seq=tick,
        sample_ts=BASE_TS + tick * 60 if ts is None else ts,
        coal_flow_tph=flow,
        raw_meal_tph=meal,
        qnet_ar_kj_kg=qnet,
        ash_pct=ash,
        moisture_pct=moisture,
        calciner_temp_c=temp,
        sample_weight=weight,
        is_padding=padding,
        rule_version=RULE,
    )


def scaled_record(
    sample_id: str,
    line: str = "K1",
    tick: int = 0,
    *,
    heat: float = 500.0,
    weight: float = 1.0,
    features: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    exp2: int = 9,
    masked: bool = False,
    reason: str = "active",
    ts: int | None = None,
    rule_version: str = RULE,
) -> ScaledClinkerRecord:
    return ScaledClinkerRecord(
        sample_id=sample_id,
        kiln_line_id=line,
        batch_seq=tick,
        sample_ts=BASE_TS + tick * 60 if ts is None else ts,
        rule_version=rule_version,
        effective_weight=weight,
        masked=masked,
        mask_reason=reason,
        heat_rate_kcal_per_kg=heat,
        mantissa=0.7,
        exp2=exp2,
        features=features,
        target_residual=heat - 735.0,
    )


class TestExtremeCoalGuardPureArbitration(unittest.TestCase):
    """Tests the adjudication matrix on controlled scaled records."""

    def setUp(self) -> None:
        self.guard = ExtremeCoalGuardService(ExtremeCoalGuardPolicy())

    def test_normal_window_passes_without_evidence(self) -> None:
        records = [
            scaled_record(f"N{i}", "K1", i, heat=500.0 + (i % 3) * 4.0)
            for i in range(10)
        ]
        records += [
            scaled_record(f"M{i}", "K2", i, heat=498.0 + (i % 4) * 3.0)
            for i in range(10)
        ]
        report = self.guard.arbitrate(records)
        self.assertEqual(report.evidence, ())
        self.assertEqual(report.isolated_count, 0)
        self.assertEqual(report.downweighted_count, 0)
        self.assertEqual(report.decision_counts.get("normal"), 20)
        self.assertTrue(report.fingerprint)
        # Gated records are the same immutable objects for untouched samples.
        self.assertEqual(len(report.gated_records), 20)

    def test_local_severe_spike_is_isolated_with_audit_evidence(self) -> None:
        records = [scaled_record(f"N{i}", "K1", i, heat=500.0) for i in range(9)]
        records.append(scaled_record("SPIKE", "K1", 9, heat=2000.0, weight=2.0))
        records += [scaled_record(f"O{i}", "K2", i, heat=502.0) for i in range(6)]
        report = self.guard.arbitrate(records)
        self.assertEqual(report.hard_isolated_count, 1)
        self.assertEqual(report.decision_counts[DECISION_ISOLATE], 1)
        evidence = report.evidence[0]
        self.assertEqual(evidence.sample_id, "SPIKE")
        self.assertEqual(evidence.decision, DECISION_ISOLATE)
        self.assertEqual(evidence.final_weight, 0.0)
        self.assertFalse(evidence.neighbor_corroborated)
        self.assertEqual(evidence.neighbor_lines, ())
        gated = next(r for r in report.gated_records if r.sample_id == "SPIKE")
        self.assertTrue(gated.masked)
        self.assertEqual(gated.effective_weight, 0.0)

    def test_hard_quality_limit_triggers_isolation(self) -> None:
        records = [scaled_record(f"N{i}", "K1", i, heat=500.0) for i in range(6)]
        # qnet ~ 0.4x base and ash+moist combined index past the 42/22 hard gate.
        records.append(
            scaled_record(
                "BADQ",
                "K1",
                6,
                heat=480.0,
                features=(-0.92, 0.0, 0.0, 0.47),
            )
        )
        report = self.guard.arbitrate(records)
        self.assertEqual(report.hard_isolated_count, 1)
        self.assertEqual(report.evidence[0].reason, "extreme_coal_spike_local_isolated")

    def test_moderate_spike_is_downweighted_by_robust_z_factor(self) -> None:
        records = [scaled_record(f"N{i}", "K1", i, heat=500.0) for i in range(9)]
        records.append(scaled_record("MID", "K1", 9, heat=575.0, weight=1.0))
        report = self.guard.arbitrate(records)
        self.assertEqual(report.hard_isolated_count, 0)
        self.assertEqual(report.downweighted_count, 1)
        item = report.evidence[0]
        self.assertEqual(item.decision, DECISION_DOWNWEIGHT)
        self.assertAlmostEqual(item.factor, 0.9, places=6)
        gated = next(r for r in report.gated_records if r.sample_id == "MID")
        self.assertAlmostEqual(gated.effective_weight, 0.9, places=12)
        self.assertFalse(gated.masked)

    def test_severe_spike_with_neighbor_anomaly_is_downweighted_at_floor(self) -> None:
        records = [scaled_record(f"K1N{i}", "K1", i, heat=500.0) for i in range(9)]
        records.append(scaled_record("K1BIG", "K1", 9, heat=2000.0, ts=BASE_TS + 540))
        records += [scaled_record(f"K2N{i}", "K2", i, heat=500.0) for i in range(9)]
        # Adjacent line shows a same-window robust anomaly.
        records.append(scaled_record("K2HOT", "K2", 9, heat=600.0, ts=BASE_TS + 540))
        report = self.guard.arbitrate(records)
        big = next(e for e in report.evidence if e.sample_id == "K1BIG")
        self.assertEqual(big.decision, DECISION_DOWNWEIGHT)
        self.assertGreaterEqual(big.factor, ExtremeCoalGuardPolicy().downweight_floor - 1e-12)
        self.assertTrue(big.neighbor_corroborated)
        self.assertIn("K2", big.neighbor_lines)

    def test_extreme_exponent_spike_is_isolated(self) -> None:
        records = [scaled_record(f"N{i}", "K1", i, heat=500.0) for i in range(8)]
        records.append(scaled_record("EXP", "K1", 8, heat=500.0, exp2=520))
        report = self.guard.arbitrate(records)
        self.assertEqual(report.hard_isolated_count, 1)
        self.assertEqual(report.evidence[0].reason, "extreme_scale_exponent_isolated")

    def test_rule_mismatch_raises(self) -> None:
        records = [
            scaled_record("A", "K1", 0, rule_version=RULE),
            scaled_record("B", "K1", 1, rule_version="cal-2026.02"),
        ]
        with self.assertRaises(GuardRuleMismatchError):
            self.guard.arbitrate(records)

    def test_policy_mapping_filters_unknown_keys_and_validates(self) -> None:
        policy = ExtremeCoalGuardPolicy.from_mapping(
            {"spike_z_threshold": 3.3, "unknown": "x", "enable_cross_line": False}
        )
        self.assertEqual(policy.spike_z_threshold, 3.3)
        self.assertFalse(policy.enable_cross_line)
        with self.assertRaises(ValueError):
            ExtremeCoalGuardPolicy(spike_z_threshold=0.0).validate()


class TestExtremeCoalGuardScenarios(unittest.TestCase):
    """End-to-end domain scenarios built from raw kiln samples."""

    def setUp(self) -> None:
        self.spec = CoalScaleSpec(rule_version=RULE)
        self.masker = ClinkerPadMaskService(self.spec)
        self.guard = ExtremeCoalGuardService()

    def arbitrate_samples(self, samples: list[KilnFeedSample]):
        records = self.masker.process_batch(samples).records
        return self.guard.arbitrate(records)

    def test_corroborated_inferior_coal_transition_is_accepted_full_weight(self) -> None:
        samples: list[KilnFeedSample] = []
        for line_idx in (1, 2, 3):
            line = f"K{line_idx}"
            for tick in range(6):
                samples.append(raw_sample(f"OK-{line}-{tick}", line, tick))
            for tick in range(6, 11):
                samples.append(
                    raw_sample(
                        f"BAD-{line}-{tick}",
                        line,
                        tick,
                        flow=16.5,
                        qnet=17800.0,
                        ash=34.0,
                        moisture=15.0,
                        temp=860.0,
                    )
                )
        report = self.arbitrate_samples(samples)
        self.assertEqual(report.transition_count, 3)
        self.assertEqual(report.transition_accepted_count, 15)
        self.assertEqual(report.hard_isolated_count, 0)
        self.assertEqual(report.downweighted_count, 0)
        for transition in report.transitions:
            self.assertTrue(transition.corroborated)
            self.assertGreaterEqual(len(transition.corroborating_lines), 1)
            self.assertEqual(transition.decision, DECISION_ACCEPT_TRANSITION)
            self.assertEqual(transition.applied_factor, 1.0)
        for item in report.evidence:
            if item.decision == DECISION_ACCEPT_TRANSITION:
                self.assertEqual(item.final_weight, item.original_weight)
                self.assertEqual(item.factor, 1.0)
                gated = next(r for r in report.gated_records if r.sample_id == item.sample_id)
                self.assertEqual(gated.effective_weight, item.original_weight)
                self.assertFalse(gated.masked)

    def test_local_uncorroborated_transition_is_downweighted_not_deleted(self) -> None:
        samples = []
        for line_idx in (1, 2, 3):
            line = f"K{line_idx}"
            for tick in range(10):
                if line_idx == 1 and tick >= 6:
                    samples.append(
                        raw_sample(
                            f"LOC-BAD-{tick}",
                            line,
                            tick,
                            flow=16.0,
                            qnet=18200.0,
                            ash=33.0,
                            moisture=14.0,
                        )
                    )
                else:
                    samples.append(raw_sample(f"OK-{line}-{tick}", line, tick))
        report = self.arbitrate_samples(samples)
        self.assertEqual(report.transition_count, 1)
        transition = report.transitions[0]
        self.assertFalse(transition.corroborated)
        self.assertEqual(transition.decision, DECISION_DOWNWEIGHT)
        self.assertEqual(report.downweighted_count, 4)
        self.assertEqual(report.hard_isolated_count, 0)
        for item in report.evidence:
            self.assertEqual(item.decision, DECISION_DOWNWEIGHT)
            self.assertAlmostEqual(item.final_weight, 0.5 * item.original_weight, places=12)

    def test_flagged_batch_empty_bucket_burst_is_isolated(self) -> None:
        samples = [raw_sample(f"OK-{t}", "K1", t) for t in range(3)]
        for tick in range(3, 8):
            samples.append(
                raw_sample(
                    f"BURST-{tick}",
                    "K1",
                    tick,
                    flow=0.0,
                    meal=225.0,
                    qnet=0.0,
                    ash=0.0,
                    moisture=0.0,
                    temp=0.0,
                    weight=0.0,
                    padding=True,
                )
            )
        samples += [raw_sample(f"AFTER-{t}", "K1", t) for t in range(8, 11)]
        report = self.arbitrate_samples(samples)
        self.assertEqual(report.empty_bucket_count, 5)
        self.assertEqual(report.decision_counts[DECISION_EMPTY_BUCKET_ISOLATED], 5)
        self.assertTrue(all(item.final_weight == 0.0 for item in report.evidence))

    def test_unflagged_trickle_empty_bucket_burst_is_detected(self) -> None:
        samples = [raw_sample(f"OK-{t}", "K2", t) for t in range(4)]
        for tick in range(4, 9):
            samples.append(
                raw_sample(
                    f"TRICKLE-{tick}",
                    "K2",
                    tick,
                    flow=0.002,
                    qnet=22600.0,
                    ash=18.0,
                    moisture=5.0,
                )
            )
        samples += [raw_sample(f"AFTER-{t}", "K2", t) for t in range(9, 12)]
        report = self.arbitrate_samples(samples)
        self.assertEqual(report.empty_bucket_count, 5)
        trickle = [r for r in report.gated_records if r.sample_id.startswith("TRICKLE")]
        self.assertTrue(all(r.masked and r.effective_weight == 0.0 for r in trickle))

    def test_shuffle_and_partition_produce_identical_fingerprint(self) -> None:
        probe = KilnScaleProbeService()
        samples, cutoff = probe.build_coal_guard_scenario()
        parity = probe.verify_guard_split_parity(samples, cutoff, self.spec)
        self.assertTrue(parity.passed, msg=str(parity.to_dict()))
        fingerprints = set(parity.mode_fingerprints.values())
        self.assertEqual(len(fingerprints), 1)
        self.assertEqual(parity.fingerprint_full, next(iter(fingerprints)))
        self.assertLessEqual(parity.max_weight_diff, 1e-10)

        # Direct service-level order invariance on the masked union.
        records = self.masker.process_batch(samples).records
        baseline = self.guard.arbitrate(records)
        shuffled = list(records)
        import random

        random.Random(20261209).shuffle(shuffled)
        reordered = self.guard.arbitrate(shuffled)
        self.assertEqual(reordered.fingerprint, baseline.fingerprint)
        self.assertEqual(
            [r.effective_weight for r in reordered.gated_records],
            [r.effective_weight for r in baseline.gated_records],
        )


class TestGuardLedgerAndCoordinatorIntegration(unittest.TestCase):
    """Tests evidence persistence, reconciliation, split convergence, and HTTP/CLI surfaces."""

    def setUp(self) -> None:
        self.coord = CalcinerCoordinator(db_path=":memory:")
        self.router = CalcinerRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def _spike_payload(self) -> tuple[list[KilnFeedSample], int]:
        ts = BASE_TS
        samples = [
            raw_sample("N1", "K1", 0, ts=ts),
            raw_sample("N2", "K2", 0, ts=ts),
            raw_sample(
                "SPIKE",
                "K1",
                1,
                ts=ts + 60,
                flow=32.0,
                qnet=9000.0,
                ash=45.0,
                moisture=24.0,
                weight=2.0,
            ),
        ]
        return samples, ts + 300

    def test_coordinator_ingest_persists_evidence_and_reconciles(self) -> None:
        samples, cutoff = self._spike_payload()
        result = self.coord.ingest_shard(
            "guard-ledger-1", "guard-shard", samples, cutoff, expected_lock_rev=0
        )
        self.assertEqual(result["lock_rev"], 1)
        self.assertEqual(result["isolated_count"], 1)
        self.assertEqual(result["guard_evidence_count"], 1)
        self.assertTrue(result["guard_fingerprint"])

        evidence = self.coord.guard_evidence()
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["sample_id"], "SPIKE")
        self.assertEqual(evidence[0]["decision"], DECISION_ISOLATE)

        reconciliation = self.coord.reconcile_ledger()
        self.assertTrue(reconciliation["consistent"], msg=str(reconciliation["mismatches"]))
        self.assertEqual(reconciliation["fingerprint"], result["guard_fingerprint"])

        state = self.coord.get_state_summary()
        self.assertIsNotNone(state["guard_ledger"])
        self.assertEqual(state["guard_ledger"]["fingerprint"], result["guard_fingerprint"])

    def test_http_guard_routes_return_audit_and_reconciliation(self) -> None:
        samples, cutoff = self._spike_payload()
        body = json.dumps(
            {
                "idempotency_key": "http-guard-1",
                "shard_id": "http-guard-shard",
                "window_cutoff_ts": cutoff,
                "expected_lock_rev": 0,
                "records": [s.to_dict() for s in samples],
            }
        ).encode("utf-8")
        code, ingest = self.router.dispatch("POST", "/api/v1/calciner/ingest", body)
        self.assertEqual(code, 200)
        self.assertEqual(ingest["isolated_count"], 1)

        code_ev, evidence = self.router.dispatch("GET", "/api/v1/calciner/guard/evidence")
        self.assertEqual(code_ev, 200)
        self.assertEqual([e["sample_id"] for e in evidence["evidence"]], ["SPIKE"])

        code_rec, reconciliation = self.router.dispatch(
            "GET", "/api/v1/calciner/ledger/reconcile"
        )
        self.assertEqual(code_rec, 200)
        self.assertTrue(reconciliation["consistent"])

        arb_body = json.dumps(
            {"window_cutoff_ts": cutoff, "records": [s.to_dict() for s in samples]}
        ).encode("utf-8")
        code_arb, arb = self.router.dispatch(
            "POST", "/api/v1/calciner/guard/arbitrate", arb_body
        )
        self.assertEqual(code_arb, 200)
        self.assertEqual(arb["decision_counts"][DECISION_ISOLATE], 1)
        # Dry-run arbitration over the same window yields the same fingerprint as the ledger.
        self.assertEqual(arb["fingerprint"], ingest["guard_fingerprint"])

        code_routes, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_routes, 200)
        self.assertIn("POST /api/v1/calciner/guard/arbitrate", routes["routes"])
        self.assertIn("GET /api/v1/calciner/ledger/reconcile", routes["routes"])

    def test_retracting_guard_shard_refreshes_evidence(self) -> None:
        spike_samples, cutoff = self._spike_payload()
        # First commit a clean shard, then the spike shard, then retract the spike shard.
        clean = [raw_sample("C1", "K1", 0), raw_sample("C2", "K2", 0)]
        r_clean = self.coord.ingest_shard("clean-key", "clean-shard", clean, cutoff, expected_lock_rev=0)
        r_spike = self.coord.ingest_shard(
            "spike-key", "spike-shard", spike_samples, cutoff, expected_lock_rev=r_clean["lock_rev"]
        )
        self.assertEqual(r_spike["isolated_count"], 1)
        retracted = self.coord.retract_shard(
            "spike-key", reason="guard_test_retract", expected_lock_rev=r_spike["lock_rev"]
        )
        self.assertEqual(retracted["remaining_shard_count"], 1)
        evidence = self.coord.guard_evidence()
        self.assertEqual(evidence, [])
        reconciliation = self.coord.reconcile_ledger()
        self.assertTrue(reconciliation["consistent"], msg=str(reconciliation["mismatches"]))
        self.assertEqual(
            retracted["state_hash"],
            r_clean["state_hash"],
        )

    def test_cli_guard_replay_command_succeeds(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--db", ":memory:", "guard-replay"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertEqual(
            payload["arbitration"]["decision_counts"][DECISION_ISOLATE], 1
        )
        self.assertTrue(payload["split_parity"]["passed"])
        self.assertTrue(payload["ledger"]["split_converged"])
        self.assertTrue(payload["ledger"]["retract_converged"])


if __name__ == "__main__":
    unittest.main()
