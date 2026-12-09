"""Unit tests for ash_scale_fence spike attenuation and cross-version isolation."""

import unittest

from calciner_coal_scale.ash_scale_fence import (
    AshFencePolicy,
    AshScaleFenceService,
    StaleRuleFenceError,
)
from calciner_coal_scale.calciner_step_update import CalcinerStepUpdateService
from calciner_coal_scale.clinker_pad_mask import ClinkerPadMaskService, CoalScaleSpec
from calciner_coal_scale.coal_heat_reducer import CoalHeatReducerService
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample


class TestAshScaleFence(unittest.TestCase):
    """Tests ash/moisture spike attenuation and stale calibration rule quarantine."""

    def setUp(self) -> None:
        self.spec_v1 = CoalScaleSpec(rule_version="cal-2026.01")
        self.masker = ClinkerPadMaskService(self.spec_v1)
        self.fence = AshScaleFenceService(
            active_rule_version="cal-2026.01",
            policy=AshFencePolicy(spike_z_threshold=3.0, attenuation_floor=0.1, max_abs_exp2=200),
        )

    def test_thermal_spike_is_attenuated_without_nan(self) -> None:
        normal = KilnFeedSample("N1", "K1", 1, 1000, 14.5, 225.0, 22600.0, 18.0, 5.0, 880.0, 2.0)
        spike = KilnFeedSample("S1", "K2", 1, 1000, 32.0, 225.0, 28000.0, 38.0, 18.0, 940.0, 2.0)
        masked = self.masker.process_batch([normal, spike]).records
        report = self.fence.evaluate_records(
            masked,
            baseline_mean=masked[0].heat_rate_kcal_per_kg,
            baseline_std=15.0,
        )
        self.assertEqual(report.attenuated_count, 1)
        self.assertEqual(report.gated_records[0].effective_weight, 2.0)
        self.assertLess(report.gated_records[1].effective_weight, 2.0)
        self.assertGreaterEqual(report.gated_records[1].effective_weight, 0.2 - 1e-12)

    def test_extreme_exponent_spike_triggers_attenuation_floor(self) -> None:
        extreme = KilnFeedSample("E1", "K1", 1, 1000, 1.4e100, 225.0, 22600.0, 18.0, 5.0, 880.0, 1.0)
        masked = self.masker.process_batch([extreme]).records
        report = self.fence.evaluate_records(masked, baseline_mean=735.0, baseline_std=15.0)
        self.assertEqual(report.extreme_scale_count, 1)
        self.assertAlmostEqual(report.gated_records[0].effective_weight, 0.1, places=12)

    def test_stale_rule_record_blocked_in_strict_mode(self) -> None:
        s1 = KilnFeedSample("V1", "K1", 1, 1000, 14.5, 225.0, 22600.0, 18.0, 5.0, 880.0, 1.0)
        masked = self.masker.process_batch([s1]).records
        self.fence.switch_rule_version("cal-2026.02", fence_previous=True)
        with self.assertRaises(StaleRuleFenceError):
            self.fence.evaluate_records(masked, baseline_mean=735.0, baseline_std=10.0, strict_version=True)

    def test_stale_rule_record_masked_zero_in_non_strict_mode(self) -> None:
        s1 = KilnFeedSample("V1", "K1", 1, 1000, 14.5, 225.0, 22600.0, 18.0, 5.0, 880.0, 1.0)
        masked = self.masker.process_batch([s1]).records
        self.fence.switch_rule_version("cal-2026.02", fence_previous=True)
        report = self.fence.evaluate_records(masked, baseline_mean=735.0, baseline_std=10.0, strict_version=False)
        self.assertEqual(report.blocked_stale_count, 1)
        self.assertTrue(report.gated_records[0].masked)
        self.assertEqual(report.gated_records[0].effective_weight, 0.0)

    def test_quarantine_stale_accumulators_filters_old_versions(self) -> None:
        stepper = CalcinerStepUpdateService()
        acc_v1 = stepper.empty_accumulator("cal-2026.01")
        acc_v2 = stepper.empty_accumulator("cal-2026.02")
        self.fence.switch_rule_version("cal-2026.02", fence_previous=True)
        fresh, blocked = self.fence.quarantine_stale_accumulators([acc_v1, acc_v2])
        self.assertEqual(blocked, 1)
        self.assertEqual([a.rule_version for a in fresh], ["cal-2026.02"])

    def test_pipeline_alignment_raises_when_model_and_heat_rule_diverge(self) -> None:
        stepper = CalcinerStepUpdateService()
        reducer = CoalHeatReducerService()
        m_v1 = stepper.initial_model("cal-2026.01")
        h_v2 = reducer.empty_state("cal-2026.02")
        with self.assertRaises(StaleRuleFenceError):
            self.fence.assert_pipeline_alignment(m_v1, h_v2)
