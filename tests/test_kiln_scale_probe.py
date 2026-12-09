"""Unit tests for kiln_scale_probe five-way parity, linear scale probe, and fault replay."""

import math
import unittest

from calciner_coal_scale.clinker_pad_mask import CoalScaleSpec
from calciner_coal_scale.kiln_feed_stream import KilnFeedStreamService
from calciner_coal_scale.kiln_scale_probe import KilnScaleProbeService


class TestKilnScaleProbe(unittest.TestCase):
    """Tests five-way execution parity, O(N) latency/memory bounds, and fault replay suite."""

    def setUp(self) -> None:
        self.stream = KilnFeedStreamService()
        self.probe = KilnScaleProbeService(tolerance=1e-10)
        self.spec = CoalScaleSpec(rule_version="cal-2026.01")

    def test_five_way_parity_across_all_execution_modes(self) -> None:
        samples, cutoff_ts = self.stream.generate_plant_samples(
            num_lines=3,
            samples_per_line=10,
            rule_version=self.spec.rule_version,
            include_padding=True,
            include_future=True,
        )
        report = self.probe.verify_five_way_parity(samples, cutoff_ts, self.spec, micro_batch_size=4, shard_count=3)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_mean_diff, 1e-10)
        self.assertLessEqual(report.max_var_diff, 1e-10)
        self.assertLessEqual(report.max_weight_diff, 1e-10)
        self.assertEqual(set(report.mode_means.keys()), {"full_batch", "single_item", "micro_batch", "shuffled", "multi_shard"})

    def test_five_way_parity_under_large_qnet_offset(self) -> None:
        samples, cutoff_ts = self.stream.generate_plant_samples(
            num_lines=2,
            samples_per_line=8,
            rule_version=self.spec.rule_version,
            include_padding=True,
            heat_offset_qnet=1.0e10,
        )
        report = self.probe.verify_five_way_parity(samples, cutoff_ts, self.spec)
        self.assertTrue(report.passed)
        self.assertGreater(report.baseline_variance, 0.0)

    def test_scale_benchmark_completes_fast_with_finite_extreme_scale(self) -> None:
        bench = self.probe.run_scale_benchmark(items=120)
        self.assertTrue(bench.extreme_scale_finite)
        self.assertGreater(bench.active_items, 0)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertTrue(math.isfinite(bench.peak_kib))

    def test_scale_benchmark_linear_memory_scaling(self) -> None:
        small = self.probe.run_scale_benchmark(items=80)
        larger = self.probe.run_scale_benchmark(items=320)
        self.assertLess(larger.elapsed_ms, 500.0)
        # Peak traced memory for 4x items remains bounded (well below 12x blowup)
        self.assertLess(larger.peak_kib, max(256.0, small.peak_kib * 12.0))

    def test_fault_replay_suite_passes_all_cases(self) -> None:
        suite = self.probe.run_fault_replay_suite()
        self.assertTrue(suite.all_passed)
        self.assertEqual(suite.passed_count, suite.total_count)
        self.assertGreaterEqual(suite.total_count, 3)

    def test_parity_handles_all_padding_batch_gracefully(self) -> None:
        samples, cutoff_ts = self.stream.generate_plant_samples(num_lines=1, samples_per_line=4, include_padding=False)
        padded = [
            type(s)(
                sample_id=s.sample_id,
                kiln_line_id=s.kiln_line_id,
                batch_seq=s.batch_seq,
                sample_ts=s.sample_ts,
                coal_flow_tph=0.0,
                raw_meal_tph=s.raw_meal_tph,
                qnet_ar_kj_kg=s.qnet_ar_kj_kg,
                ash_pct=s.ash_pct,
                moisture_pct=s.moisture_pct,
                calciner_temp_c=s.calciner_temp_c,
                sample_weight=0.0,
                is_padding=True,
                rule_version=s.rule_version,
            )
            for s in samples
        ]
        report = self.probe.verify_five_way_parity(padded, cutoff_ts, self.spec)
        self.assertTrue(report.passed)
        self.assertEqual(report.active_count, 0)
