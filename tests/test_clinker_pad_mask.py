"""Unit tests for clinker_pad_mask scaling, zero-contribution masking, and variance guard."""

import math
import unittest

from calciner_coal_scale.clinker_pad_mask import (
    MIN_VARIANCE_FLOOR,
    ClinkerPadMaskService,
    CoalScaleSpec,
)
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample


class TestClinkerPadMask(unittest.TestCase):
    """Tests extreme calorific scales, padding zeroing, and flat-feed variance guard."""

    def setUp(self) -> None:
        self.spec = CoalScaleSpec(rule_version="cal-2026.01")
        self.masker = ClinkerPadMaskService(self.spec)

    def test_padding_and_empty_hopper_produce_strict_zero_contribution(self) -> None:
        active = KilnFeedSample("ACT-1", "K1", 1, 1000, 14.5, 225.0, 22600.0, 18.0, 5.0, 880.0, 1.5, False)
        pad = KilnFeedSample("PAD-1", "K1", 2, 1001, 25.0, 225.0, 29000.0, 12.0, 3.0, 910.0, 3.0, True)
        zero_w = KilnFeedSample("ZW-1", "K1", 3, 1002, 14.5, 225.0, 22600.0, 18.0, 5.0, 880.0, 0.0, False)
        sentinel = KilnFeedSample("SN-1", "K1", 4, 1003, -9999.0, 225.0, 22600.0, 18.0, 5.0, 880.0, 2.0, False)

        res_all = self.masker.process_batch([active, pad, zero_w, sentinel])
        res_clean = self.masker.process_batch([active])

        self.assertEqual(res_all.active_count, 1)
        self.assertEqual(res_all.masked_count, 3)
        self.assertAlmostEqual(res_all.total_effective_weight, res_clean.total_effective_weight, places=12)
        for rec in res_all.records[1:]:
            self.assertTrue(rec.masked)
            self.assertEqual(rec.effective_weight, 0.0)
            self.assertEqual(rec.heat_rate_kcal_per_kg, 0.0)
            self.assertEqual(rec.features, (0.0, 0.0, 0.0, 0.0))

    def test_extreme_large_scale_avoids_intermediate_overflow(self) -> None:
        huge = KilnFeedSample("HUGE", "K1", 1, 1000, 1.4e200, 2.2e200, 2.26e200, 18.0, 5.0, 880.0, 1.0)
        rec = self.masker.scale_and_mask_sample(huge)
        self.assertFalse(rec.masked)
        self.assertTrue(math.isfinite(rec.heat_rate_kcal_per_kg))
        self.assertTrue(all(math.isfinite(f) for f in rec.features))

    def test_extreme_tiny_scale_avoids_underflow_to_zero(self) -> None:
        tiny = KilnFeedSample("TINY", "K1", 1, 1000, 1.4e-200, 2.2e-200, 22600.0, 18.0, 5.0, 880.0, 1.0)
        rec = self.masker.scale_and_mask_sample(tiny)
        self.assertFalse(rec.masked)
        self.assertGreater(rec.heat_rate_kcal_per_kg, 0.0)
        self.assertTrue(math.isfinite(rec.heat_rate_kcal_per_kg))

    def test_flat_feed_zero_variance_triggers_denominator_guard(self) -> None:
        s1 = KilnFeedSample("F1", "K1", 1, 1000, 14.5, 225.0, 22600.0, 18.0, 5.0, 880.0, 1.0)
        s2 = KilnFeedSample("F2", "K1", 2, 1001, 14.5, 225.0, 22600.0, 18.0, 5.0, 880.0, 2.0)
        batch = self.masker.process_batch([s1, s2])
        self.assertTrue(batch.flat_feed_variance_guarded)
        self.assertAlmostEqual(batch.guarded_std_dev, math.sqrt(MIN_VARIANCE_FLOOR), places=15)

    def test_all_masked_batch_returns_safe_guarded_defaults(self) -> None:
        pad1 = KilnFeedSample("P1", "K1", 1, 1000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
        batch = self.masker.process_batch([pad1])
        self.assertEqual(batch.active_count, 0)
        self.assertEqual(batch.total_effective_weight, 0.0)
        self.assertTrue(batch.flat_feed_variance_guarded)

    def test_rule_spec_switch_updates_scaling_output(self) -> None:
        sample = KilnFeedSample("R1", "K1", 1, 1000, 14.5, 225.0, 22600.0, 18.0, 5.0, 880.0, 1.0)
        r1 = self.masker.scale_and_mask_sample(sample)
        self.masker.apply_rule_spec(CoalScaleSpec(rule_version="cal-2026.02", scale_multiplier=1.15))
        r2 = self.masker.scale_and_mask_sample(sample)
        self.assertEqual(r2.rule_version, "cal-2026.02")
        self.assertAlmostEqual(r2.heat_rate_kcal_per_kg / r1.heat_rate_kcal_per_kg, 1.15, places=12)
