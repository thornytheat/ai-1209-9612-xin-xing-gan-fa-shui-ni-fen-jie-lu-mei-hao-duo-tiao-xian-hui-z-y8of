"""Unit tests for calciner_step_update gradient accumulation, clipping, and decay."""

from decimal import Decimal
import math
import unittest

from calciner_coal_scale.calciner_step_update import (
    CalcinerStepUpdateService,
    GradientVersionMismatchError,
    RegressionStepConfig,
)
from calciner_coal_scale.clinker_pad_mask import ClinkerPadMaskService, CoalScaleSpec
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample


class TestCalcinerStepUpdate(unittest.TestCase):
    """Tests gradient shard merge equivalence, norm clipping, lr decay, and rule reset."""

    def setUp(self) -> None:
        self.spec = CoalScaleSpec(rule_version="cal-2026.01")
        self.masker = ClinkerPadMaskService(self.spec)
        self.stepper = CalcinerStepUpdateService(
            RegressionStepConfig(base_lr=0.05, lr_decay=0.1, l2_reg=0.002, clip_norm=10.0)
        )

    def test_gradient_merge_matches_full_batch_accumulation(self) -> None:
        samples = [
            KilnFeedSample(f"G{i}", "K1", i, 1000 + i, 14.0 + 0.3 * i, 225.0, 22600.0 + 50.0 * i,
                           18.0, 5.0, 880.0 + i, 1.0 + 0.2 * (i % 3))
            for i in range(12)
        ]
        masked = self.masker.process_batch(samples).records
        model = self.stepper.initial_model("cal-2026.01")

        full_acc = self.stepper.accumulate_gradients(masked, model)
        part_a = self.stepper.accumulate_gradients(masked[:5], model)
        part_b = self.stepper.accumulate_gradients(masked[5:], model)
        merged = self.stepper.merge_accumulators([part_a, part_b], rule_version="cal-2026.01")

        for g_full, g_merged in zip(full_acc.grad_sums_dec, merged.grad_sums_dec):
            self.assertLessEqual(abs(Decimal(g_full) - Decimal(g_merged)), Decimal("1e-45"))
        self.assertLessEqual(
            abs(Decimal(full_acc.bias_grad_sum_dec) - Decimal(merged.bias_grad_sum_dec)),
            Decimal("1e-45"),
        )
        self.assertEqual(full_acc.total_weight_dec, merged.total_weight_dec)

    def test_gradient_norm_clipping_bounds_large_residual_step(self) -> None:
        spike = KilnFeedSample("SPK", "K1", 1, 1000, 95.0, 120.0, 32000.0, 10.0, 2.0, 950.0, 1.0)
        masked = self.masker.process_batch([spike]).records
        model = self.stepper.initial_model("cal-2026.01")
        acc = self.stepper.accumulate_gradients(masked, model)
        outcome = self.stepper.apply_step(model, acc)
        self.assertTrue(outcome.clipped)
        self.assertLessEqual(outcome.model_state.last_grad_norm, 10.0 + 1e-12)
        self.assertTrue(all(math.isfinite(w) for w in outcome.model_state.weights))

    def test_learning_rate_decays_with_step_index(self) -> None:
        sample = KilnFeedSample("D1", "K1", 1, 1000, 14.5, 225.0, 22800.0, 18.0, 5.0, 880.0, 1.0)
        masked = self.masker.process_batch([sample]).records
        m0 = self.stepper.initial_model("cal-2026.01")
        out1 = self.stepper.apply_step(m0, self.stepper.accumulate_gradients(masked, m0))
        out2 = self.stepper.apply_step(out1.model_state, self.stepper.accumulate_gradients(masked, out1.model_state))
        self.assertGreater(out1.effective_lr, out2.effective_lr)
        self.assertEqual(out2.model_state.step_index, 2)

    def test_zero_weight_accumulator_skips_update_safely(self) -> None:
        pad = KilnFeedSample("PAD", "K1", 1, 1000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
        masked = self.masker.process_batch([pad]).records
        m0 = self.stepper.initial_model("cal-2026.01")
        acc = self.stepper.accumulate_gradients(masked, m0)
        outcome = self.stepper.apply_step(m0, acc)
        self.assertTrue(outcome.skipped_zero_weight)
        self.assertEqual(outcome.model_state, m0)

    def test_rule_version_mismatch_raises(self) -> None:
        sample = KilnFeedSample("M1", "K1", 1, 1000, 14.5, 225.0, 22800.0, 18.0, 5.0, 880.0, 1.0)
        masked = self.masker.process_batch([sample]).records
        other_model = self.stepper.initial_model("cal-2026.02")
        with self.assertRaises(GradientVersionMismatchError):
            self.stepper.accumulate_gradients(masked, other_model)

    def test_reset_for_rule_clears_accumulated_weights_and_step(self) -> None:
        reset_state = self.stepper.reset_for_rule("cal-2026.03")
        self.assertEqual(reset_state.rule_version, "cal-2026.03")
        self.assertEqual(reset_state.step_index, 0)
        self.assertEqual(reset_state.weights, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(reset_state.bias, 0.0)
