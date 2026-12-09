"""Unit tests for coal_heat_reducer precision, order invariance, and shard folding."""

import random
import unittest

from calciner_coal_scale.clinker_pad_mask import ClinkerPadMaskService, CoalScaleSpec
from calciner_coal_scale.coal_heat_reducer import (
    CoalHeatReducerService,
    RuleMismatchReductionError,
)
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample


class TestCoalHeatReducer(unittest.TestCase):
    """Tests catastrophic cancellation protection, shuffle invariance, and associative merge."""

    def setUp(self) -> None:
        self.spec = CoalScaleSpec(rule_version="cal-2026.01")
        self.masker = ClinkerPadMaskService(self.spec)
        self.reducer = CoalHeatReducerService()

    def test_large_offset_preserves_small_variance_without_cancellation(self) -> None:
        base = 1.0e12
        samples = [
            KilnFeedSample(f"O{i}", "K1", i, 1000 + i, 14.0, 220.0, base + (i * 1.5), 15.0, 4.0, 880.0, 1.0)
            for i in range(1, 6)
        ]
        masked = self.masker.process_batch(samples)
        state = self.reducer.reduce_records(masked.records, rule_version="cal-2026.01")
        self.assertEqual(state.active_count, 5)
        self.assertGreater(state.variance, 0.0)
        # Analytical check: spacing between consecutive heat rates is constant
        heats = [r.heat_rate_kcal_per_kg for r in masked.records]
        expected_mean = sum(heats) / 5.0
        self.assertAlmostEqual(state.mean_heat, expected_mean, delta=1e-6)

    def test_shuffled_input_yields_identical_state(self) -> None:
        samples = [
            KilnFeedSample(f"S{i}", f"K{(i % 3) + 1}", i, 1000 + i, 13.5 + 0.2 * i, 220.0 + i,
                           22100.0 + 95.0 * i, 16.0, 5.0, 875.0 + i, 1.0 + 0.1 * (i % 4))
            for i in range(18)
        ]
        masked = self.masker.process_batch(samples).records
        ordered_state = self.reducer.reduce_records(masked)

        shuffled = list(masked)
        random.Random(42).shuffle(shuffled)
        shuffled_state = self.reducer.reduce_records(shuffled)

        self.assertEqual(ordered_state.mean_heat_dec, shuffled_state.mean_heat_dec)
        self.assertEqual(ordered_state.sum_sq_dev_dec, shuffled_state.sum_sq_dev_dec)
        self.assertEqual(ordered_state.weighted_feature_sums_dec, shuffled_state.weighted_feature_sums_dec)

    def test_multi_shard_associative_fold_matches_full_batch(self) -> None:
        samples = [
            KilnFeedSample(f"M{i}", f"K{(i % 4) + 1}", i, 2000 + i, 14.0 + 0.15 * i, 230.0,
                           22500.0 + 70.0 * (i % 5), 17.0, 4.5, 885.0, 1.0 + 0.3 * (i % 2))
            for i in range(20)
        ]
        masked = self.masker.process_batch(samples).records
        full_state = self.reducer.reduce_records(masked)

        s1 = self.reducer.reduce_records(masked[:7])
        s2 = self.reducer.reduce_records(masked[7:14])
        s3 = self.reducer.reduce_records(masked[14:])
        folded = self.reducer.fold_shard_states([s1, s2, s3], rule_version="cal-2026.01")

        self.assertAlmostEqual(folded.mean_heat, full_state.mean_heat, places=12)
        self.assertAlmostEqual(folded.variance, full_state.variance, places=12)
        self.assertAlmostEqual(folded.total_weight, full_state.total_weight, places=12)
        self.assertEqual(folded.per_kiln_counts, full_state.per_kiln_counts)

    def test_padding_records_excluded_from_kiln_counts_and_sums(self) -> None:
        s1 = KilnFeedSample("A1", "K1", 1, 1000, 14.0, 220.0, 22600.0, 18.0, 5.0, 880.0, 2.0, False)
        p1 = KilnFeedSample("P1", "K1", 2, 1001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
        masked = self.masker.process_batch([s1, p1]).records
        state = self.reducer.reduce_records(masked)
        self.assertEqual(state.active_count, 1)
        self.assertEqual(state.masked_count, 1)
        self.assertEqual(dict(state.per_kiln_counts), {"K1": 1})

    def test_merging_empty_states_is_safe(self) -> None:
        e1 = self.reducer.empty_state("cal-2026.01")
        e2 = self.reducer.empty_state("cal-2026.01")
        merged = self.reducer.merge_states(e1, e2)
        self.assertEqual(merged.active_count, 0)
        self.assertEqual(merged.variance, 0.0)
        summary = self.reducer.summarize(merged)
        self.assertEqual(summary.feature_means, (0.0, 0.0, 0.0, 0.0))

    def test_cross_rule_merge_raises_error(self) -> None:
        s_v1 = self.reducer.empty_state("cal-2026.01")
        s_v2 = self.reducer.empty_state("cal-2026.02")
        with self.assertRaises(RuleMismatchReductionError):
            self.reducer.merge_states(s_v1, s_v2)
