"""Verification probes for five-way parity, linear scale bounds, and fault replay."""

import math
import random
import time
import tracemalloc
from typing import Any, Sequence

from calciner_coal_scale.ash_scale_fence.contracts import StaleRuleFenceError
from calciner_coal_scale.ash_scale_fence.service import AshScaleFenceService
from calciner_coal_scale.calciner_step_update.service import CalcinerStepUpdateService
from calciner_coal_scale.cement_wal_ckpt.contracts import OptimisticLockError
from calciner_coal_scale.cement_wal_ckpt.service import CementWalCheckpointService
from calciner_coal_scale.clinker_pad_mask.contracts import CoalScaleSpec, ScaledClinkerRecord
from calciner_coal_scale.clinker_pad_mask.service import ClinkerPadMaskService
from calciner_coal_scale.coal_heat_reducer.service import CoalHeatReducerService
from calciner_coal_scale.extreme_coal_guard.service import ExtremeCoalGuardService
from calciner_coal_scale.kiln_feed_stream.contracts import KilnFeedSample
from calciner_coal_scale.kiln_feed_stream.service import KilnFeedStreamService

from .contracts import (
    FaultReplayItem,
    FaultReplaySuiteReport,
    GuardSplitParityReport,
    ParityReport,
    ScaleBenchmarkReport,
)


class KilnScaleProbeService:
    """Executes parity checks, memory/latency benchmarks, and deterministic fault replays."""

    def __init__(
        self,
        tolerance: float = 1e-10,
        guard_service: ExtremeCoalGuardService | None = None,
    ) -> None:
        self.tolerance = tolerance
        self._stream = KilnFeedStreamService()
        self._reducer = CoalHeatReducerService()
        self._stepper = CalcinerStepUpdateService()
        self._guard = guard_service or ExtremeCoalGuardService()

    def _run_chunked(
        self,
        chunks: Sequence[Sequence[KilnFeedSample]],
        spec: CoalScaleSpec,
    ) -> tuple[float, float, tuple[float, float, float, float], int]:
        masker = ClinkerPadMaskService(spec)
        base_model = self._stepper.initial_model(spec.rule_version)
        states = []
        grads = []
        for chunk in chunks:
            masked = masker.process_batch(chunk)
            states.append(self._reducer.reduce_records(masked.records, rule_version=spec.rule_version))
            grads.append(self._stepper.accumulate_gradients(masked.records, base_model))
        folded_heat = self._reducer.fold_shard_states(states, spec.rule_version)
        folded_grad = self._stepper.merge_accumulators(grads, spec.rule_version)
        outcome = self._stepper.apply_step(base_model, folded_grad)
        return (
            folded_heat.mean_heat,
            folded_heat.variance,
            outcome.model_state.weights,
            folded_heat.active_count,
        )

    def verify_five_way_parity(
        self,
        samples: Sequence[KilnFeedSample],
        window_cutoff_ts: int,
        spec: CoalScaleSpec,
        micro_batch_size: int = 5,
        shard_count: int = 3,
    ) -> ParityReport:
        """Verify strict equivalence across single, micro-batch, full, shuffled, and sharded modes."""
        ingested = self._stream.ingest_records(
            samples,
            window_cutoff_ts=window_cutoff_ts,
            shard_id="parity-full",
            rule_version=spec.rule_version,
        )
        ordered = ingested.samples

        full_mean, full_var, full_w, active_cnt = self._run_chunked([ordered], spec)
        single_chunks = [(item,) for item in ordered]
        micro_chunks = self._stream.slice_micro_batches(ordered, micro_batch_size)

        shuffled_list = list(ordered)
        random.Random(9612).shuffle(shuffled_list)
        shard_chunks = self._stream.split_into_shards(shuffled_list, shard_count)

        modes = {
            "full_batch": (full_mean, full_var, full_w, active_cnt),
            "single_item": self._run_chunked(single_chunks, spec),
            "micro_batch": self._run_chunked(micro_chunks, spec),
            "shuffled": self._run_chunked([shuffled_list], spec),
            "multi_shard": self._run_chunked(shard_chunks, spec),
        }

        max_mean_diff = 0.0
        max_var_diff = 0.0
        max_weight_diff = 0.0
        mode_means: dict[str, float] = {}
        for name, (m_val, v_val, w_vec, _) in modes.items():
            mode_means[name] = m_val
            max_mean_diff = max(max_mean_diff, abs(m_val - full_mean))
            max_var_diff = max(max_var_diff, abs(v_val - full_var))
            for idx in range(len(full_w)):
                max_weight_diff = max(max_weight_diff, abs(w_vec[idx] - full_w[idx]))

        passed = (
            max_mean_diff <= self.tolerance
            and max_var_diff <= self.tolerance
            and max_weight_diff <= self.tolerance
        )
        return ParityReport(
            passed=passed,
            sample_count=len(ordered),
            active_count=active_cnt,
            max_mean_diff=max_mean_diff,
            max_var_diff=max_var_diff,
            max_weight_diff=max_weight_diff,
            baseline_mean_heat=full_mean,
            baseline_variance=full_var,
            mode_means=mode_means,
        )

    def verify_guard_split_parity(
        self,
        samples: Sequence[KilnFeedSample],
        window_cutoff_ts: int,
        spec: CoalScaleSpec,
        micro_batch_size: int = 5,
        shard_count: int = 3,
    ) -> GuardSplitParityReport:
        """Verify guard fingerprints/weights are invariant across all canonical split modes."""
        ingested = self._stream.ingest_records(
            samples,
            window_cutoff_ts=window_cutoff_ts,
            shard_id="guard-parity-full",
            rule_version=spec.rule_version,
        )
        ordered = ingested.samples
        masker = ClinkerPadMaskService(spec)
        full_masked = masker.process_batch(ordered)
        baseline = self._guard.arbitrate(full_masked.records, rule_version=spec.rule_version)
        baseline_weights = {rec.sample_id: rec.effective_weight for rec in baseline.gated_records}

        mode_records: dict[str, tuple[ScaledClinkerRecord, ...]] = {}
        mode_records["full_batch"] = full_masked.records

        micro_chunks = self._stream.slice_micro_batches(ordered, micro_batch_size)
        micro_records: list[ScaledClinkerRecord] = []
        for chunk in micro_chunks:
            micro_records.extend(masker.process_batch(chunk).records)
        mode_records["micro_batch"] = tuple(micro_records)

        line_buckets = self._stream.split_by_kiln_line(ordered)
        line_records: list[ScaledClinkerRecord] = []
        for line_id in sorted(line_buckets):
            line_records.extend(masker.process_batch(line_buckets[line_id]).records)
        mode_records["by_kiln_line"] = tuple(line_records)

        hash_shards = self._stream.split_into_shards(ordered, shard_count)
        hash_records: list[ScaledClinkerRecord] = []
        for shard in hash_shards:
            hash_records.extend(masker.process_batch(shard).records)
        mode_records["hash_shards"] = tuple(hash_records)

        shuffled_list = list(ordered)
        random.Random(9612).shuffle(shuffled_list)
        shuffled_shards = self._stream.split_into_shards(shuffled_list, shard_count)
        shuffled_records: list[ScaledClinkerRecord] = []
        for shard in shuffled_shards:
            shuffled_records.extend(masker.process_batch(shard).records)
        mode_records["shuffled_hash_shards"] = tuple(shuffled_records)

        mode_fingerprints: dict[str, str] = {}
        max_weight_diff = 0.0
        for mode_name, mode_set in mode_records.items():
            report = self._guard.arbitrate(mode_set, rule_version=spec.rule_version)
            mode_fingerprints[mode_name] = report.fingerprint
            mode_weights = {rec.sample_id: rec.effective_weight for rec in report.gated_records}
            for sample_id, base_weight in baseline_weights.items():
                max_weight_diff = max(
                    max_weight_diff,
                    abs(base_weight - mode_weights.get(sample_id, 0.0)),
                )

        passed = (
            all(fp == baseline.fingerprint for fp in mode_fingerprints.values())
            and max_weight_diff <= self.tolerance
        )
        return GuardSplitParityReport(
            passed=passed,
            sample_count=len(ordered),
            fingerprint_full=baseline.fingerprint,
            mode_fingerprints=mode_fingerprints,
            max_weight_diff=max_weight_diff,
            decision_counts_full=dict(baseline.decision_counts),
            modes=tuple(mode_records.keys()),
        )

    @staticmethod
    def build_coal_guard_scenario() -> tuple[list[KilnFeedSample], int]:
        """Build a deterministic plant window mixing a local spike, a plant-wide inferior transition, and an empty-bucket burst."""
        base_ts = 1_760_000_000
        cutoff_ts = base_ts + 30 * 60
        samples: list[KilnFeedSample] = []

        def normal(line_idx: int, tick: int) -> KilnFeedSample:
            line_id = f"K{line_idx}"
            return KilnFeedSample(
                sample_id=f"CG-N-{line_id}-T{tick:02d}",
                kiln_line_id=line_id,
                batch_seq=tick,
                sample_ts=base_ts + tick * 60,
                coal_flow_tph=14.5,
                raw_meal_tph=225.0,
                qnet_ar_kj_kg=22600.0,
                ash_pct=18.0,
                moisture_pct=5.0,
                calciner_temp_c=880.0,
                sample_weight=1.0,
                is_padding=False,
                rule_version="cal-2026.01",
            )

        for line_idx in (1, 2, 3):
            line_id = f"K{line_idx}"
            for tick in range(25):
                if tick == 6 and line_idx == 1:
                    samples.append(
                        KilnFeedSample(
                            sample_id="CG-LOCAL-SPIKE-K1-T06",
                            kiln_line_id="K1",
                            batch_seq=6,
                            sample_ts=base_ts + 6 * 60,
                            coal_flow_tph=32.0,
                            raw_meal_tph=225.0,
                            qnet_ar_kj_kg=9000.0,
                            ash_pct=45.0,
                            moisture_pct=24.0,
                            calciner_temp_c=960.0,
                            sample_weight=2.0,
                            is_padding=False,
                            rule_version="cal-2026.01",
                        )
                    )
                elif 12 <= tick <= 16:
                    samples.append(
                        KilnFeedSample(
                            sample_id=f"CG-BAD-{line_id}-T{tick:02d}",
                            kiln_line_id=line_id,
                            batch_seq=tick,
                            sample_ts=base_ts + tick * 60,
                            coal_flow_tph=16.5,
                            raw_meal_tph=225.0,
                            qnet_ar_kj_kg=17800.0,
                            ash_pct=34.0,
                            moisture_pct=15.0,
                            calciner_temp_c=860.0,
                            sample_weight=1.0,
                            is_padding=False,
                            rule_version="cal-2026.01",
                        )
                    )
                elif 20 <= tick <= 24 and line_idx == 3:
                    samples.append(
                        KilnFeedSample(
                            sample_id=f"CG-EB-K3-T{tick:02d}",
                            kiln_line_id="K3",
                            batch_seq=tick,
                            sample_ts=base_ts + tick * 60,
                            coal_flow_tph=0.0,
                            raw_meal_tph=225.0,
                            qnet_ar_kj_kg=0.0,
                            ash_pct=0.0,
                            moisture_pct=0.0,
                            calciner_temp_c=0.0,
                            sample_weight=0.0,
                            is_padding=True,
                            rule_version="cal-2026.01",
                        )
                    )
                else:
                    samples.append(normal(line_idx, tick))
        return samples, cutoff_ts

    def run_coal_guard_replay(self) -> dict[str, Any]:
        """Exercise arbitration matrix, split parity, WAL evidence persistence, reconciliation, and retract convergence."""
        spec = CoalScaleSpec(rule_version="cal-2026.01")
        masker = ClinkerPadMaskService(spec)
        guard = self._guard
        samples, cutoff_ts = self.build_coal_guard_scenario()
        ingested = self._stream.ingest_records(
            samples, window_cutoff_ts=cutoff_ts, shard_id="guard-replay", rule_version=spec.rule_version
        )
        masked = masker.process_batch(ingested.samples)
        report = guard.arbitrate(masked.records, rule_version=spec.rule_version)

        arbitration_ok = (
            report.hard_isolated_count == 1
            and report.transition_accepted_count == 15
            and report.empty_bucket_count == 5
            and report.downweighted_count == 0
            and report.transition_count == 3
            and all(item.corroborated for item in report.transitions)
            and report.fingerprint
        )
        spike = next(
            (item for item in report.evidence if item.decision == "isolate"), None
        )
        arbitration_ok = arbitration_ok and spike is not None and spike.final_weight == 0.0

        parity = self.verify_guard_split_parity(samples, cutoff_ts, spec)

        # End-to-end ledger convergence: one full shard vs three canonical chunks.
        records = list(masked.records)
        thirds = [records[i : i + 25] for i in range(0, len(records), 25)]
        wal_full = CementWalCheckpointService(":memory:", initial_rule=spec, guard_service=guard)
        wal_split = CementWalCheckpointService(":memory:", initial_rule=spec, guard_service=guard)
        wal_partial = CementWalCheckpointService(":memory:", initial_rule=spec, guard_service=guard)
        ledger_checks: dict[str, Any] = {}
        try:
            r_full = wal_full.commit_shard_batch(
                "cg-full", "cg-full-shard", records, expected_lock_rev=0
            )
            rev = 0
            split_receipts = []
            for idx, chunk in enumerate(thirds):
                receipt = wal_split.commit_shard_batch(
                    f"cg-split-{idx}", f"cg-split-shard-{idx}", chunk, expected_lock_rev=rev
                )
                split_receipts.append(receipt)
                rev = receipt.lock_rev
            r_partial_1 = wal_partial.commit_shard_batch(
                "cg-partial-0", "cg-partial-shard-0", thirds[0], expected_lock_rev=0
            )
            r_partial_2 = wal_partial.commit_shard_batch(
                "cg-partial-1", "cg-partial-shard-1", thirds[1], expected_lock_rev=r_partial_1.lock_rev
            )
            retract = wal_split.retract_shard(
                "cg-split-2", reason="guard_replay_late_chunk", expected_lock_rev=split_receipts[-1].lock_rev
            )

            rec_full = wal_full.reconcile_guard_ledger()
            rec_split = wal_split.reconcile_guard_ledger()
            rec_after_retract = wal_split.reconcile_guard_ledger()

            ledger_checks = {
                "full_state_hash": r_full.checkpoint.state_hash,
                "split_state_hash": split_receipts[-1].checkpoint.state_hash,
                "split_converged": r_full.checkpoint.state_hash == split_receipts[-1].checkpoint.state_hash,
                "full_fingerprint": rec_full["fingerprint"],
                "split_fingerprint": rec_split["fingerprint"],
                "fingerprint_matches_arbitration": rec_full["fingerprint"] == report.fingerprint,
                "full_reconcile_consistent": bool(rec_full["consistent"]),
                "split_reconcile_consistent": bool(rec_split["consistent"]),
                "retract_state_hash": retract.checkpoint.state_hash,
                "partial_state_hash": r_partial_2.checkpoint.state_hash,
                "retract_converged": retract.checkpoint.state_hash == r_partial_2.checkpoint.state_hash,
                "after_retract_reconcile_consistent": bool(rec_after_retract["consistent"]),
                "persisted_evidence_rows": len(wal_split.get_guard_evidence()),
            }
        finally:
            wal_full.close()
            wal_split.close()
            wal_partial.close()

        ledger_ok = all(
            bool(value)
            for key, value in ledger_checks.items()
            if key.endswith("converged") or key.endswith("consistent") or key.endswith("matches_arbitration")
        )
        passed = bool(arbitration_ok and parity.passed and ledger_ok)
        return {
            "passed": passed,
            "scenario": {
                "sample_count": len(samples),
                "window_cutoff_ts": cutoff_ts,
                "expected": {
                    "local_isolated": 1,
                    "corroborated_transition_samples": 15,
                    "empty_bucket_burst_samples": 5,
                    "transitions": 3,
                },
            },
            "arbitration": report.to_dict(),
            "split_parity": parity.to_dict(),
            "ledger": ledger_checks,
        }

    def run_scale_benchmark(self, items: int = 400) -> ScaleBenchmarkReport:
        """Measure linear runtime and peak traced memory over N multi-kiln samples."""
        num_lines = 4
        per_line = max(1, items // num_lines)
        spec = CoalScaleSpec(rule_version="cal-2026.01")
        samples, cutoff_ts = self._stream.generate_plant_samples(
            num_lines=num_lines,
            samples_per_line=per_line,
            rule_version=spec.rule_version,
            include_padding=True,
        )
        spec = CoalScaleSpec(rule_version="cal-2026.01")
        masker = ClinkerPadMaskService(spec)
        guard = self._guard
        model = self._stepper.initial_model(spec.rule_version)

        started_trace = not tracemalloc.is_tracing()
        if started_trace:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()

        batch = self._stream.ingest_records(samples, window_cutoff_ts=cutoff_ts, rule_version=spec.rule_version)
        masked = masker.process_batch(batch.samples)
        guarded = guard.arbitrate(masked.records, rule_version=spec.rule_version)
        heat_state = self._reducer.reduce_records(guarded.gated_records, rule_version=spec.rule_version)
        grad_acc = self._stepper.accumulate_gradients(guarded.gated_records, model)
        self._stepper.apply_step(model, grad_acc)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if started_trace:
            tracemalloc.stop()

        extreme_sample = KilnFeedSample(
            sample_id="EXT-1",
            kiln_line_id="K1",
            batch_seq=1,
            sample_ts=cutoff_ts,
            coal_flow_tph=1.5e180,
            raw_meal_tph=2.2e180,
            qnet_ar_kj_kg=22600.0,
            ash_pct=18.0,
            moisture_pct=5.0,
            calciner_temp_c=885.0,
            sample_weight=1.0,
            is_padding=False,
            rule_version=spec.rule_version,
        )
        ext_rec = masker.scale_and_mask_sample(extreme_sample)
        ext_finite = math.isfinite(ext_rec.heat_rate_kcal_per_kg) and all(
            math.isfinite(v) for v in ext_rec.features
        )
        throughput = (len(batch.samples) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

        return ScaleBenchmarkReport(
            items_requested=items,
            active_items=heat_state.active_count,
            elapsed_ms=elapsed_ms,
            peak_kib=peak_bytes / 1024.0,
            throughput_items_per_sec=throughput,
            extreme_scale_finite=ext_finite,
            mean_heat=heat_state.mean_heat,
        )

    def run_fault_replay_suite(self) -> FaultReplaySuiteReport:
        """Replay key numerical, masking, concurrency, retraction, and rollback fault scenarios."""
        results: list[FaultReplayItem] = []
        spec = CoalScaleSpec(rule_version="cal-2026.01")
        masker = ClinkerPadMaskService(spec)

        # 1. Large-offset variance preservation
        base_ts = 1_760_000_000
        offset_samples = [
            KilnFeedSample("OFF-1", "K1", 1, base_ts + 1, 14.0, 220.0, 1e11 + 10.0, 15.0, 4.0, 880.0, 1.0),
            KilnFeedSample("OFF-2", "K1", 2, base_ts + 2, 14.0, 220.0, 1e11 + 20.0, 15.0, 4.0, 880.0, 1.0),
            KilnFeedSample("OFF-3", "K1", 3, base_ts + 3, 14.0, 220.0, 1e11 + 30.0, 15.0, 4.0, 880.0, 1.0),
        ]
        off_masked = masker.process_batch(offset_samples)
        off_state = self._reducer.reduce_records(off_masked.records, rule_version=spec.rule_version)
        results.append(
            FaultReplayItem(
                case_name="large_offset_precision",
                passed=off_state.variance > 0.0 and math.isfinite(off_state.mean_heat),
                detail=f"variance={off_state.variance:.6e}",
            )
        )

        # 2. Padding & future cutoff isolation
        raw_samples, cutoff_ts = self._stream.generate_plant_samples(
            num_lines=2, samples_per_line=10, include_padding=True, include_future=True
        )
        parity = self.verify_five_way_parity(raw_samples, cutoff_ts, spec)
        results.append(
            FaultReplayItem(
                case_name="five_way_parity_with_padding_and_cutoff",
                passed=parity.passed,
                detail=f"max_mean_diff={parity.max_mean_diff:.3e}, max_weight_diff={parity.max_weight_diff:.3e}",
            )
        )

        # 3. WAL optimistic lock, idempotency, late retraction, and rule rollback
        wal = CementWalCheckpointService(":memory:", initial_rule=spec)
        try:
            clean_batch = self._stream.ingest_records(raw_samples, cutoff_ts, rule_version=spec.rule_version)
            masked_batch = masker.process_batch(clean_batch.samples)
            s1 = masked_batch.records[:8]
            s2 = masked_batch.records[8:]
            r1 = wal.commit_shard_batch("idem-1", "shard-1", s1, expected_lock_rev=0)
            r1_dup = wal.commit_shard_batch("idem-1", "shard-1", s1, expected_lock_rev=0)
            lock_err = False
            try:
                wal.commit_shard_batch("idem-2", "shard-2", s2, expected_lock_rev=0)
            except OptimisticLockError:
                lock_err = True
            r2 = wal.commit_shard_batch("idem-2", "shard-2", s2, expected_lock_rev=r1.lock_rev)
            ret = wal.retract_shard("idem-2", "late_hopper_fault", expected_lock_rev=r2.lock_rev)
            v2_spec = CoalScaleSpec(rule_version="cal-2026.02", scale_multiplier=1.08)
            rev_v2 = wal.register_rule_version(v2_spec, activate=True, expected_lock_rev=ret.new_lock_rev)
            rb = wal.rollback_to_rule("cal-2026.01", expected_lock_rev=rev_v2)

            fence = AshScaleFenceService("cal-2026.02")
            fence.switch_rule_version(rb.target_rule.rule_version)
            stale_blocked = False
            try:
                fence.assert_rule_active("cal-2026.02")
            except StaleRuleFenceError:
                stale_blocked = True

            wal_ok = (
                r1_dup.idempotent_replay
                and lock_err
                and abs(ret.checkpoint.heat_state.mean_heat - r1.checkpoint.heat_state.mean_heat) < 1e-11
                and rb.target_rule.rule_version == "cal-2026.01"
                and stale_blocked
            )
            results.append(
                FaultReplayItem(
                    case_name="wal_lock_retract_rollback_fence",
                    passed=wal_ok,
                    detail=f"retract_remaining={ret.remaining_shard_count}, rollback_rev={rb.new_lock_rev}",
                )
            )
        finally:
            wal.close()

        # 4. Extreme coal guard: cross-line arbitration matrix, split parity, evidence, and ledger reconciliation
        guard_replay = self.run_coal_guard_replay()
        ledger = guard_replay.get("ledger", {})
        results.append(
            FaultReplayItem(
                case_name="extreme_coal_guard_cross_line_arbitration",
                passed=bool(guard_replay.get("passed")),
                detail=(
                    f"isolate=1 transition_accept=15 empty_bucket=5 "
                    f"split_parity={guard_replay.get('split_parity', {}).get('passed')} "
                    f"split_converged={ledger.get('split_converged')} "
                    f"reconcile={ledger.get('full_reconcile_consistent')} "
                    f"retract_converged={ledger.get('retract_converged')}"
                ),
            )
        )

        passed_cnt = sum(1 for item in results if item.passed)
        return FaultReplaySuiteReport(
            passed_count=passed_cnt,
            total_count=len(results),
            all_passed=(passed_cnt == len(results)),
            items=tuple(results),
        )
