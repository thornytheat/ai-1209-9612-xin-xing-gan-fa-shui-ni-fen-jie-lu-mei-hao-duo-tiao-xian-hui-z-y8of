"""Deterministic gradient accumulation, norm clipping, and step decay updates."""

from decimal import Decimal
import math
from typing import Iterable, Sequence

from calciner_coal_scale.clinker_pad_mask.contracts import ScaledClinkerRecord
from calciner_coal_scale.coal_heat_reducer.contracts import (
    FEATURE_DIM,
    REDUCER_DECIMAL_CTX,
    to_exact_decimal,
)

from .contracts import (
    GradientAccumulator,
    RegressionStepConfig,
    StepUpdateOutcome,
    ThermalModelState,
)


class GradientVersionMismatchError(ValueError):
    """Raised when gradients carry a different calibration rule version than the model."""


class CalcinerStepUpdateService:
    """Accumulates order-invariant regression gradients and applies clipped decayed steps."""

    def __init__(self, config: RegressionStepConfig | None = None) -> None:
        self.config = config or RegressionStepConfig()

    def initial_model(self, rule_version: str) -> ThermalModelState:
        """Create a fresh zero-initialized model bound to rule_version."""
        return ThermalModelState(
            rule_version=rule_version,
            step_index=0,
            weights=(0.0, 0.0, 0.0, 0.0),
            bias=0.0,
            last_loss=0.0,
            last_grad_norm=0.0,
        )

    def reset_for_rule(self, rule_version: str) -> ThermalModelState:
        """Reset parameter state cleanly when rolling back or switching calibration rules."""
        return self.initial_model(rule_version)

    def empty_accumulator(self, rule_version: str) -> GradientAccumulator:
        """Create an empty gradient accumulator for the specified calibration rule."""
        return GradientAccumulator(
            rule_version=rule_version,
            active_count=0,
            total_weight_dec="0",
            grad_sums_dec=("0", "0", "0", "0"),
            bias_grad_sum_dec="0",
            loss_sum_dec="0",
        )

    def accumulate_gradients(
        self,
        records: Iterable[ScaledClinkerRecord],
        model_state: ThermalModelState,
    ) -> GradientAccumulator:
        """Compute canonical-ordered weighted gradients without floating-point drift."""
        ordered = sorted(records, key=lambda rec: rec.canonical_key())
        ctx = REDUCER_DECIMAL_CTX

        w_dec = tuple(to_exact_decimal(w) for w in model_state.weights)
        bias_dec = to_exact_decimal(model_state.bias)

        total_w = Decimal(0)
        grad_sums = [Decimal(0) for _ in range(FEATURE_DIM)]
        bias_grad_sum = Decimal(0)
        loss_sum = Decimal(0)
        active_count = 0

        for rec in ordered:
            if rec.rule_version != model_state.rule_version:
                raise GradientVersionMismatchError(
                    f"Record {rec.sample_id} rule {rec.rule_version} != model {model_state.rule_version}"
                )
            if rec.masked or rec.effective_weight <= 0.0 or not math.isfinite(rec.target_residual):
                continue

            weight = to_exact_decimal(rec.effective_weight)
            feats = tuple(to_exact_decimal(v) for v in rec.features)
            target = to_exact_decimal(rec.target_residual)

            pred = bias_dec
            for idx in range(FEATURE_DIM):
                pred = ctx.add(pred, ctx.multiply(w_dec[idx], feats[idx]))

            err = ctx.subtract(pred, target)
            weighted_err = ctx.multiply(weight, err)

            for idx in range(FEATURE_DIM):
                grad_sums[idx] = ctx.add(grad_sums[idx], ctx.multiply(weighted_err, feats[idx]))
            bias_grad_sum = ctx.add(bias_grad_sum, weighted_err)

            sq_err = ctx.multiply(Decimal("0.5"), ctx.multiply(weight, ctx.multiply(err, err)))
            loss_sum = ctx.add(loss_sum, sq_err)
            total_w = ctx.add(total_w, weight)
            active_count += 1

        return GradientAccumulator(
            rule_version=model_state.rule_version,
            active_count=active_count,
            total_weight_dec=str(total_w),
            grad_sums_dec=tuple(str(val) for val in grad_sums),  # type: ignore[arg-type]
            bias_grad_sum_dec=str(bias_grad_sum),
            loss_sum_dec=str(loss_sum),
        )

    def merge_accumulators(
        self,
        accumulators: Sequence[GradientAccumulator],
        rule_version: str,
    ) -> GradientAccumulator:
        """Fold multiple shard gradient accumulators into one deterministic sum."""
        ctx = REDUCER_DECIMAL_CTX
        total_w = Decimal(0)
        grad_sums = [Decimal(0) for _ in range(FEATURE_DIM)]
        bias_sum = Decimal(0)
        loss_sum = Decimal(0)
        active_count = 0

        for acc in accumulators:
            if acc.rule_version != rule_version:
                raise GradientVersionMismatchError(
                    f"Accumulator rule {acc.rule_version} != target {rule_version}"
                )
            total_w = ctx.add(total_w, Decimal(acc.total_weight_dec))
            for idx in range(FEATURE_DIM):
                grad_sums[idx] = ctx.add(grad_sums[idx], Decimal(acc.grad_sums_dec[idx]))
            bias_sum = ctx.add(bias_sum, Decimal(acc.bias_grad_sum_dec))
            loss_sum = ctx.add(loss_sum, Decimal(acc.loss_sum_dec))
            active_count += acc.active_count

        return GradientAccumulator(
            rule_version=rule_version,
            active_count=active_count,
            total_weight_dec=str(total_w),
            grad_sums_dec=tuple(str(val) for val in grad_sums),  # type: ignore[arg-type]
            bias_grad_sum_dec=str(bias_sum),
            loss_sum_dec=str(loss_sum),
        )

    def apply_step(
        self,
        model_state: ThermalModelState,
        accumulator: GradientAccumulator,
    ) -> StepUpdateOutcome:
        """Apply ridge gradient update with norm clipping and step-index decay."""
        if accumulator.rule_version != model_state.rule_version:
            raise GradientVersionMismatchError(
                f"Accumulator rule {accumulator.rule_version} != model {model_state.rule_version}"
            )

        effective_lr = self.config.base_lr / (1.0 + self.config.lr_decay * model_state.step_index)
        if accumulator.active_count == 0 or accumulator.total_weight <= 0.0:
            return StepUpdateOutcome(
                model_state=model_state,
                clipped=False,
                effective_lr=effective_lr,
                skipped_zero_weight=True,
            )

        raw_grads = accumulator.mean_feature_gradients()
        reg_grads = [
            raw_grads[idx] + self.config.l2_reg * model_state.weights[idx]
            for idx in range(FEATURE_DIM)
        ]
        bias_grad = accumulator.mean_bias_gradient()

        # Compute gradient L2 norm stably via hypot to avoid intermediate squaring overflow
        norm_sq_root = math.hypot(*reg_grads, bias_grad)
        clipped = False
        scale = 1.0
        if not math.isfinite(norm_sq_root):
            scale = 0.0
            clipped = True
        elif norm_sq_root > self.config.clip_norm and norm_sq_root > 0.0:
            scale = self.config.clip_norm / norm_sq_root
            clipped = True

        new_weights = tuple(
            model_state.weights[idx] - effective_lr * (reg_grads[idx] * scale)
            for idx in range(FEATURE_DIM)
        )
        new_bias = model_state.bias - effective_lr * (bias_grad * scale)
        mean_loss = accumulator.mean_loss()
        if not math.isfinite(mean_loss):
            mean_loss = 1e12

        updated = ThermalModelState(
            rule_version=model_state.rule_version,
            step_index=model_state.step_index + 1,
            weights=new_weights,  # type: ignore[arg-type]
            bias=new_bias,
            last_loss=mean_loss,
            last_grad_norm=min(norm_sq_root, self.config.clip_norm) if math.isfinite(norm_sq_root) else self.config.clip_norm,
        )
        return StepUpdateOutcome(
            model_state=updated,
            clipped=clipped,
            effective_lr=effective_lr,
            skipped_zero_weight=False,
        )
