"""Top-level coordinator wiring all eight calciner aggregation and protection modules."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from calciner_coal_scale.ash_scale_fence import AshFencePolicy, AshScaleFenceService
from calciner_coal_scale.calciner_step_update import (
    CalcinerStepUpdateService,
    RegressionStepConfig,
    ThermalModelState,
)
from calciner_coal_scale.cement_wal_ckpt import (
    CementWalCheckpointService,
    CommitReceipt,
    RetractionReceipt,
    RollbackOutcome,
)
from calciner_coal_scale.clinker_pad_mask import ClinkerPadMaskService, CoalScaleSpec
from calciner_coal_scale.coal_heat_reducer import CoalHeatReducerService, HeatAccumulatorState
from calciner_coal_scale.extreme_coal_guard import (
    CoalGuardReport,
    ExtremeCoalGuardPolicy,
    ExtremeCoalGuardService,
)
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample, KilnFeedStreamService
from calciner_coal_scale.kiln_scale_probe import (
    FaultReplaySuiteReport,
    KilnScaleProbeService,
    ParityReport,
    ScaleBenchmarkReport,
)


def _load_defaults(config_path: Path | None = None) -> dict[str, Any]:
    candidate = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


def guard_summary(report: CoalGuardReport | None) -> dict[str, Any]:
    """Build the JSON-safe guard adjudication summary embedded in coordinator responses."""
    if report is None:
        return {
            "fingerprint": "",
            "input_count": 0,
            "decision_counts": {},
            "isolated_count": 0,
            "hard_isolated_count": 0,
            "empty_bucket_count": 0,
            "downweighted_count": 0,
            "transition_accepted_count": 0,
            "transition_count": 0,
            "evidence_count": 0,
            "transitions": [],
            "evidence": [],
            "line_profiles": [],
        }
    payload = report.to_dict()
    return {
        "fingerprint": report.fingerprint,
        "input_count": report.input_count,
        "decision_counts": payload["decision_counts"],
        "isolated_count": report.isolated_count,
        "hard_isolated_count": report.hard_isolated_count,
        "empty_bucket_count": report.empty_bucket_count,
        "downweighted_count": report.downweighted_count,
        "transition_accepted_count": report.transition_accepted_count,
        "transition_count": report.transition_count,
        "evidence_count": len(report.evidence),
        "transitions": payload["transitions"],
        "evidence": payload["evidence"],
        "line_profiles": payload["line_profiles"],
    }


class CalcinerCoordinator:
    """Orchestrates stream intake, masking, reduction, stepping, fencing, WAL ledger, and probes."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_path: Path | None = None,
    ) -> None:
        cfg = _load_defaults(config_path)
        rule_cfg = cfg.get("default_rule", {})
        reg_cfg = cfg.get("regression", {})
        guard_cfg = cfg.get("numerical_guards", {})

        default_spec = CoalScaleSpec(
            rule_version=str(rule_cfg.get("rule_version", "cal-2026.01")),
            base_qnet_kj_per_kg=float(rule_cfg.get("base_qnet_kj_per_kg", 22600.0)),
            ash_penalty_coeff=float(rule_cfg.get("ash_penalty_coeff", 0.012)),
            moisture_penalty_coeff=float(rule_cfg.get("moisture_penalty_coeff", 0.018)),
            scale_multiplier=float(rule_cfg.get("scale_multiplier", 1.0)),
            clinker_target_kcal_per_kg=float(rule_cfg.get("clinker_target_kcal_per_kg", 735.0)),
        )
        step_config = RegressionStepConfig(
            base_lr=float(reg_cfg.get("base_lr", 0.04)),
            lr_decay=float(reg_cfg.get("lr_decay", 0.015)),
            l2_reg=float(reg_cfg.get("l2_reg", 0.001)),
            clip_norm=float(guard_cfg.get("gradient_clip_norm", 25.0)),
        )
        fence_policy = AshFencePolicy(
            spike_z_threshold=float(guard_cfg.get("spike_z_threshold", 4.5)),
        )
        guard_policy = ExtremeCoalGuardPolicy.from_mapping(cfg.get("extreme_guard", {}))
        # The declared ash/moisture hard limits in numerical_guards feed the guard's
        # post-mask combined quality gate, keeping configuration the single source of truth.
        guard_policy = replace(
            guard_policy,
            max_ash_pct=float(guard_cfg.get("max_ash_pct", guard_policy.max_ash_pct)),
            max_moisture_pct=float(guard_cfg.get("max_moisture_pct", guard_policy.max_moisture_pct)),
        )

        self.stream = KilnFeedStreamService(default_rule_version=default_spec.rule_version)
        self.masker = ClinkerPadMaskService(default_spec)
        self.reducer = CoalHeatReducerService()
        self.stepper = CalcinerStepUpdateService(step_config)
        self.fence = AshScaleFenceService(default_spec.rule_version, policy=fence_policy)
        self.guard = ExtremeCoalGuardService(guard_policy)
        self.wal = CementWalCheckpointService(
            db_path=db_path,
            initial_rule=default_spec,
            step_config=step_config,
            guard_service=self.guard,
        )
        self.probe = KilnScaleProbeService(guard_service=self.guard)

        lock_rev, active_spec, active_ckpt = self.wal.current_status()
        self._sync_modules_from_wal(active_spec, active_ckpt.model_state, active_ckpt.heat_state)
        self.lock_rev = lock_rev

    def _sync_modules_from_wal(
        self,
        spec: CoalScaleSpec,
        model_state: ThermalModelState,
        heat_state: HeatAccumulatorState,
    ) -> None:
        self.stream.default_rule_version = spec.rule_version
        self.masker.apply_rule_spec(spec)
        self.fence.switch_rule_version(spec.rule_version, fence_previous=False)
        self.model_state = model_state
        self.heat_state = heat_state

    def close(self) -> None:
        """Close persistent WAL resources."""
        self.wal.close()

    def ingest_shard(
        self,
        idempotency_key: str,
        shard_id: str,
        raw_records: Iterable[KilnFeedSample | Mapping[str, Any]],
        window_cutoff_ts: int,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Run M1->M2 intake/masking, then WAL deterministic guard adjudication and commit.

        The extreme coal guard runs inside the WAL full-active-union recomputation, so the
        adjudication is identical for any shard split and is refreshed on retract/rollback.
        """
        cur_rev, active_spec, _ = self.wal.current_status()
        target_rev = cur_rev if expected_lock_rev is None else expected_lock_rev

        batch = self.stream.ingest_records(
            raw_records,
            window_cutoff_ts=window_cutoff_ts,
            shard_id=shard_id,
            rule_version=active_spec.rule_version,
        )
        masked = self.masker.process_batch(batch.samples)
        receipt: CommitReceipt = self.wal.commit_shard_batch(
            idempotency_key=idempotency_key,
            shard_id=shard_id,
            records=masked.records,
            expected_lock_rev=target_rev,
        )
        self.lock_rev = receipt.lock_rev
        self.model_state = receipt.checkpoint.model_state
        self.heat_state = receipt.checkpoint.heat_state
        guard = guard_summary(receipt.guard_report)
        return {
            "idempotency_key": receipt.idempotency_key,
            "shard_id": receipt.shard_id,
            "rule_version": receipt.rule_version,
            "lock_rev": receipt.lock_rev,
            "idempotent_replay": receipt.idempotent_replay,
            "dropped_future_count": batch.dropped_future_count,
            "masked_padding_count": masked.masked_count,
            "attenuated_count": guard["downweighted_count"],
            "isolated_count": guard["isolated_count"],
            "empty_bucket_count": guard["empty_bucket_count"],
            "regime_transition_count": guard["transition_count"],
            "guard_evidence_count": guard["evidence_count"],
            "guard_fingerprint": guard["fingerprint"],
            "guard": guard,
            "state_hash": receipt.checkpoint.state_hash,
            "heat_summary": receipt.checkpoint.heat_state.to_summary_dict(),
            "model_state": receipt.checkpoint.model_state.to_dict(),
        }

    def retract_shard(
        self,
        idempotency_key: str,
        reason: str = "late_kiln_correction",
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Retract a late shard and recompute active checkpoint deterministically."""
        cur_rev, _, _ = self.wal.current_status()
        target_rev = cur_rev if expected_lock_rev is None else expected_lock_rev
        receipt: RetractionReceipt = self.wal.retract_shard(
            idempotency_key=idempotency_key,
            reason=reason,
            expected_lock_rev=target_rev,
        )
        self.lock_rev = receipt.new_lock_rev
        self.model_state = receipt.checkpoint.model_state
        self.heat_state = receipt.checkpoint.heat_state
        guard = guard_summary(receipt.guard_report)
        return {
            "retracted_key": receipt.retracted_key,
            "reason": receipt.reason,
            "prev_lock_rev": receipt.prev_lock_rev,
            "new_lock_rev": receipt.new_lock_rev,
            "remaining_shard_count": receipt.remaining_shard_count,
            "state_hash": receipt.checkpoint.state_hash,
            "guard_fingerprint": guard["fingerprint"],
            "guard": guard,
            "heat_summary": receipt.checkpoint.heat_state.to_summary_dict(),
        }

    def register_and_activate_rule(
        self,
        spec: CoalScaleSpec,
        expected_lock_rev: int | None = None,
    ) -> int:
        """Register a new calibration rule version and propagate across pipeline modules."""
        new_rev = self.wal.register_rule_version(
            spec,
            activate=True,
            expected_lock_rev=expected_lock_rev,
        )
        self.fence.switch_rule_version(spec.rule_version, fence_previous=True)
        self.masker.apply_rule_spec(spec)
        self.stream.default_rule_version = spec.rule_version
        _, _, ckpt = self.wal.current_status()
        self.lock_rev = new_rev
        self.model_state = ckpt.model_state
        self.heat_state = ckpt.heat_state
        return new_rev

    def rollback_rule(
        self,
        target_rule_version: str,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Roll back calibration rule version and isolate stale state across all modules."""
        cur_rev, _, _ = self.wal.current_status()
        target_rev = cur_rev if expected_lock_rev is None else expected_lock_rev
        outcome: RollbackOutcome = self.wal.rollback_to_rule(
            target_rule_version=target_rule_version,
            expected_lock_rev=target_rev,
        )
        self.fence.switch_rule_version(outcome.target_rule.rule_version, fence_previous=True)
        self.masker.apply_rule_spec(outcome.target_rule)
        self.stream.default_rule_version = outcome.target_rule.rule_version
        self.lock_rev = outcome.new_lock_rev
        self.model_state = outcome.checkpoint.model_state
        self.heat_state = outcome.checkpoint.heat_state
        guard = guard_summary(outcome.guard_report)
        return {
            "prev_rule_version": outcome.prev_rule_version,
            "active_rule_version": outcome.target_rule.rule_version,
            "prev_lock_rev": outcome.prev_lock_rev,
            "new_lock_rev": outcome.new_lock_rev,
            "isolated_shard_count": outcome.isolated_shard_count,
            "isolated_ckpt_count": outcome.isolated_ckpt_count,
            "state_hash": outcome.checkpoint.state_hash,
            "fenced_versions": sorted(self.fence.fenced_versions),
            "guard_fingerprint": guard["fingerprint"],
            "guard": guard,
        }

    def get_state_summary(self) -> dict[str, Any]:
        """Return current active rule, checkpoint hash, model parameters, and heat statistics."""
        lock_rev, spec, ckpt = self.wal.current_status()
        self.fence.assert_pipeline_alignment(ckpt.model_state, ckpt.heat_state)
        guard_ledger = self.wal.get_guard_ledger(spec.rule_version)
        return {
            "rule_version": spec.rule_version,
            "lock_rev": lock_rev,
            "journal_mode": ckpt.journal_mode,
            "state_hash": ckpt.state_hash,
            "step_index": ckpt.step_index,
            "fenced_versions": sorted(self.fence.fenced_versions),
            "guard_ledger": guard_ledger,
            "model_state": ckpt.model_state.to_dict(),
            "heat_summary": ckpt.heat_state.to_summary_dict(),
        }

    def arbitrate_window(
        self,
        raw_records: Iterable[KilnFeedSample | Mapping[str, Any]],
        window_cutoff_ts: int,
        rule_version: str | None = None,
    ) -> dict[str, Any]:
        """Run intake/masking/cross-line guard arbitration over one window without committing.

        The result is a pure deterministic adjudication report; callers can use it for
        pre-commit inspection, dry-run audits, or split-consistency checks.
        """
        _, active_spec, _ = self.wal.current_status()
        target_rule = rule_version or active_spec.rule_version
        batch = self.stream.ingest_records(
            raw_records,
            window_cutoff_ts=window_cutoff_ts,
            shard_id="guard-window",
            rule_version=target_rule,
        )
        masked = self.masker.process_batch(batch.samples)
        report = self.guard.arbitrate(masked.records, rule_version=target_rule)
        payload = report.to_dict()
        payload["dropped_future_count"] = batch.dropped_future_count
        payload["masked_batch_count"] = masked.masked_count
        return payload

    def guard_evidence(self, rule_version: str | None = None) -> list[dict[str, Any]]:
        """Return persisted guard adjudication evidence from the WAL ledger."""
        return self.wal.get_guard_evidence(rule_version)

    def reconcile_ledger(self, rule_version: str | None = None) -> dict[str, Any]:
        """Verify the downstream ledger against a fresh deterministic guard recomputation."""
        return self.wal.reconcile_guard_ledger(rule_version)

    def verify_guard_split_consistency(
        self,
        num_lines: int = 3,
        samples_per_line: int = 12,
    ) -> dict[str, Any]:
        """Verify guard outputs are identical across full/micro/line/hash/shuffled splits."""
        _, spec, _ = self.wal.current_status()
        samples, cutoff_ts = self.stream.generate_plant_samples(
            num_lines=num_lines,
            samples_per_line=samples_per_line,
            rule_version=spec.rule_version,
            include_padding=True,
            include_future=True,
        )
        report = self.probe.verify_guard_split_parity(samples, cutoff_ts, spec)
        return report.to_dict()

    def run_guard_replay(self) -> dict[str, Any]:
        """Run the dedicated extreme-coal guard scenario and ledger reconciliation replay."""
        return self.probe.run_coal_guard_replay()

    # Descriptive aliases for callers that use the "extreme guard / arbitration" vocabulary.
    run_extreme_guard_replay = run_guard_replay

    def arbitrate_coal_quality(
        self,
        raw_records: Iterable[KilnFeedSample | Mapping[str, Any]],
        window_cutoff_ts: int,
        rule_version: str | None = None,
    ) -> dict[str, Any]:
        """Alias for :meth:`arbitrate_window`."""
        return self.arbitrate_window(raw_records, window_cutoff_ts, rule_version)

    def verify_guard_consistency(
        self,
        num_lines: int = 3,
        samples_per_line: int = 12,
    ) -> dict[str, Any]:
        """Alias for :meth:`verify_guard_split_consistency`."""
        return self.verify_guard_split_consistency(num_lines, samples_per_line)

    def ledger_reconcile(self, rule_version: str | None = None) -> dict[str, Any]:
        """Alias for :meth:`reconcile_ledger`."""
        return self.reconcile_ledger(rule_version)

    def verify_parity(self, num_lines: int = 3, samples_per_line: int = 10) -> ParityReport:
        """Run five-way parity probe using active calibration rule."""
        _, spec, _ = self.wal.current_status()
        samples, cutoff_ts = self.stream.generate_plant_samples(
            num_lines=num_lines,
            samples_per_line=samples_per_line,
            rule_version=spec.rule_version,
            include_padding=True,
            include_future=True,
        )
        return self.probe.verify_five_way_parity(samples, cutoff_ts, spec)

    def run_benchmark(self, items: int = 400) -> ScaleBenchmarkReport:
        """Delegate N-item linear memory/latency probe."""
        return self.probe.run_scale_benchmark(items=items)

    def run_fault_replay(self) -> FaultReplaySuiteReport:
        """Delegate fault-injection replay suite."""
        return self.probe.run_fault_replay_suite()

    def run_demo(self) -> dict[str, Any]:
        """Execute an end-to-end multi-kiln demonstration covering ingestion, retraction, and rollback."""
        _, spec_v1, _ = self.wal.current_status()
        samples, cutoff_ts = self.stream.generate_plant_samples(
            num_lines=3,
            samples_per_line=8,
            rule_version=spec_v1.rule_version,
            include_padding=True,
            include_future=True,
        )
        mid = len(samples) // 2
        res_a = self.ingest_shard("demo-shard-a", "kiln-group-a", samples[:mid], cutoff_ts)
        res_b = self.ingest_shard("demo-shard-b", "kiln-group-b", samples[mid:], cutoff_ts)
        retract_res = self.retract_shard("demo-shard-b", reason="demo_late_hopper_recalibration")

        spec_v2 = CoalScaleSpec(
            rule_version="cal-2026.02",
            base_qnet_kj_per_kg=23100.0,
            ash_penalty_coeff=0.015,
            moisture_penalty_coeff=0.020,
            scale_multiplier=1.04,
            clinker_target_kcal_per_kg=740.0,
        )
        rev_v2 = self.register_and_activate_rule(spec_v2)
        v2_samples, v2_cutoff = self.stream.generate_plant_samples(
            num_lines=2,
            samples_per_line=5,
            rule_version=spec_v2.rule_version,
            include_padding=False,
        )
        self.ingest_shard("demo-shard-v2", "kiln-group-v2", v2_samples, v2_cutoff, expected_lock_rev=rev_v2)
        rollback_res = self.rollback_rule(spec_v1.rule_version)
        parity = self.verify_parity()

        return {
            "shard_a_hash": res_a["state_hash"],
            "shard_b_hash": res_b["state_hash"],
            "retract_remaining": retract_res["remaining_shard_count"],
            "rollback": rollback_res,
            "parity": parity.to_dict(),
            "final_state": self.get_state_summary(),
        }
