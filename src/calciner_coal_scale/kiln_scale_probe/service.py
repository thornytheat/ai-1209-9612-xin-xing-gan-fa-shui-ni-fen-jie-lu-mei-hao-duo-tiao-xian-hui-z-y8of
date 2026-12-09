"""Verification probes for five-way parity, linear scale bounds, and fault replay."""

import math
import random
import time
import tracemalloc
from typing import Sequence

from calciner_coal_scale.ash_scale_fence.contracts import StaleRuleFenceError
from calciner_coal_scale.ash_scale_fence.service import AshScaleFenceService
from calciner_coal_scale.calciner_step_update.service import CalcinerStepUpdateService
from calciner_coal_scale.cement_wal_ckpt.contracts import OptimisticLockError
from calciner_coal_scale.cement_wal_ckpt.service import CementWalCheckpointService
from calciner_coal_scale.clinker_pad_mask.contracts import CoalScaleSpec
from calciner_coal_scale.clinker_pad_mask.service import ClinkerPadMaskService
from calciner_coal_scale.coal_heat_reducer.service import CoalHeatReducerService
from calciner_coal_scale.kiln_feed_stream.contracts import KilnFeedSample
from calciner_coal_scale.kiln_feed_stream.service import KilnFeedStreamService

from .contracts import (
    FaultReplayItem,
    FaultReplaySuiteReport,
    ParityReport,
    ScaleBenchmarkReport,
)


class KilnScaleProbeService:
    """Executes parity checks, memory/latency benchmarks, and deterministic fault replays."""

    def __init__(self, tolerance: float = 1e-10) -> None:
        self.tolerance = tolerance
        self._stream = KilnFeedStreamService()
        self._reducer = CoalHeatReducerService()
        self._stepper = CalcinerStepUpdateService()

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
        masker = ClinkerPadMaskService(spec)
        fence = AshScaleFenceService(spec.rule_version)
        model = self._stepper.initial_model(spec.rule_version)

        started_trace = not tracemalloc.is_tracing()
        if started_trace:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()

        batch = self._stream.ingest_records(samples, window_cutoff_ts=cutoff_ts, rule_version=spec.rule_version)
        masked = masker.process_batch(batch.samples)
        fenced = fence.evaluate_records(
            masked.records,
            baseline_mean=735.0,
            baseline_std=max(masked.guarded_std_dev, 1.0),
        )
        heat_state = self._reducer.reduce_records(fenced.gated_records, rule_version=spec.rule_version)
        grad_acc = self._stepper.accumulate_gradients(fenced.gated_records, model)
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

        passed_cnt = sum(1 for item in results if item.passed)
        return FaultReplaySuiteReport(
            passed_count=passed_cnt,
            total_count=len(results),
            all_passed=(passed_cnt == len(results)),
            items=tuple(results),
        )
