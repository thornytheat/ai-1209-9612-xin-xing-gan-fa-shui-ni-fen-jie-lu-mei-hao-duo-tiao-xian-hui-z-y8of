"""Order-invariant cross-kiln heat-rate reduction and associative shard folding."""

from decimal import Decimal
import math
from typing import Iterable, Sequence

from calciner_coal_scale.clinker_pad_mask.contracts import ScaledClinkerRecord

from .contracts import (
    FEATURE_DIM,
    REDUCER_DECIMAL_CTX,
    HeatAccumulatorState,
    ReducedFeatureSummary,
    to_exact_decimal,
)


class RuleMismatchReductionError(ValueError):
    """Raised when attempting to fold states from incompatible calibration rule versions."""


class CoalHeatReducerService:
    """Aggregates masked clinker heat records deterministically across lines and shards."""

    def empty_state(self, rule_version: str) -> HeatAccumulatorState:
        """Create an empty associative accumulator state for the given rule version."""
        return HeatAccumulatorState(
            rule_version=rule_version,
            active_count=0,
            masked_count=0,
            total_weight_dec="0",
            mean_heat_dec="0",
            sum_sq_dev_dec="0",
            weighted_feature_sums_dec=("0", "0", "0", "0"),
            weighted_residual_sum_dec="0",
            per_kiln_counts=(),
        )

    def reduce_records(
        self,
        records: Iterable[ScaledClinkerRecord],
        rule_version: str | None = None,
    ) -> HeatAccumulatorState:
        """Reduce records in canonical key order using 50-digit centered accumulation."""
        ordered = sorted(records, key=lambda rec: rec.canonical_key())
        if not ordered:
            return self.empty_state(rule_version or "cal-2026.01")

        target_rule = rule_version or ordered[0].rule_version
        ctx = REDUCER_DECIMAL_CTX

        total_w = Decimal(0)
        mean_dec = Decimal(0)
        m2_dec = Decimal(0)
        feat_sums = [Decimal(0) for _ in range(FEATURE_DIM)]
        res_sum = Decimal(0)
        active_cnt = 0
        masked_cnt = 0
        kiln_counts: dict[str, int] = {}

        for rec in ordered:
            if rec.rule_version != target_rule:
                raise RuleMismatchReductionError(
                    f"Record {rec.sample_id} rule {rec.rule_version} != {target_rule}"
                )
            if rec.masked or rec.effective_weight <= 0.0 or not math.isfinite(rec.heat_rate_kcal_per_kg):
                masked_cnt += 1
                continue

            w_i = to_exact_decimal(rec.effective_weight)
            x_i = to_exact_decimal(rec.heat_rate_kcal_per_kg)
            new_w = ctx.add(total_w, w_i)
            delta = ctx.subtract(x_i, mean_dec)
            ratio = ctx.divide(w_i, new_w)
            new_mean = ctx.add(mean_dec, ctx.multiply(delta, ratio))
            delta2 = ctx.subtract(x_i, new_mean)
            m2_dec = ctx.add(m2_dec, ctx.multiply(w_i, ctx.multiply(delta, delta2)))
            total_w = new_w
            mean_dec = new_mean

            for idx in range(FEATURE_DIM):
                f_val = to_exact_decimal(rec.features[idx])
                feat_sums[idx] = ctx.add(feat_sums[idx], ctx.multiply(w_i, f_val))
            res_sum = ctx.add(res_sum, ctx.multiply(w_i, to_exact_decimal(rec.target_residual)))

            active_cnt += 1
            kiln_counts[rec.kiln_line_id] = kiln_counts.get(rec.kiln_line_id, 0) + 1

        return HeatAccumulatorState(
            rule_version=target_rule,
            active_count=active_cnt,
            masked_count=masked_cnt,
            total_weight_dec=str(total_w),
            mean_heat_dec=str(mean_dec),
            sum_sq_dev_dec=str(m2_dec),
            weighted_feature_sums_dec=tuple(str(val) for val in feat_sums),  # type: ignore[arg-type]
            weighted_residual_sum_dec=str(res_sum),
            per_kiln_counts=tuple(sorted(kiln_counts.items())),
        )

    def merge_states(self, left: HeatAccumulatorState, right: HeatAccumulatorState) -> HeatAccumulatorState:
        """Associatively fold two accumulator states without losing offset precision."""
        if left.rule_version != right.rule_version:
            raise RuleMismatchReductionError(
                f"Cannot merge state rule {left.rule_version} with {right.rule_version}"
            )
        if left.active_count == 0 and right.active_count == 0:
            return HeatAccumulatorState(
                rule_version=left.rule_version,
                active_count=0,
                masked_count=left.masked_count + right.masked_count,
                total_weight_dec="0",
                mean_heat_dec="0",
                sum_sq_dev_dec="0",
                weighted_feature_sums_dec=("0", "0", "0", "0"),
                weighted_residual_sum_dec="0",
                per_kiln_counts=(),
            )
        if left.active_count == 0:
            return HeatAccumulatorState(
                rule_version=right.rule_version,
                active_count=right.active_count,
                masked_count=left.masked_count + right.masked_count,
                total_weight_dec=right.total_weight_dec,
                mean_heat_dec=right.mean_heat_dec,
                sum_sq_dev_dec=right.sum_sq_dev_dec,
                weighted_feature_sums_dec=right.weighted_feature_sums_dec,
                weighted_residual_sum_dec=right.weighted_residual_sum_dec,
                per_kiln_counts=right.per_kiln_counts,
            )
        if right.active_count == 0:
            return HeatAccumulatorState(
                rule_version=left.rule_version,
                active_count=left.active_count,
                masked_count=left.masked_count + right.masked_count,
                total_weight_dec=left.total_weight_dec,
                mean_heat_dec=left.mean_heat_dec,
                sum_sq_dev_dec=left.sum_sq_dev_dec,
                weighted_feature_sums_dec=left.weighted_feature_sums_dec,
                weighted_residual_sum_dec=left.weighted_residual_sum_dec,
                per_kiln_counts=left.per_kiln_counts,
            )

        ctx = REDUCER_DECIMAL_CTX
        w_a = Decimal(left.total_weight_dec)
        w_b = Decimal(right.total_weight_dec)
        total_w = ctx.add(w_a, w_b)

        mean_a = Decimal(left.mean_heat_dec)
        mean_b = Decimal(right.mean_heat_dec)
        delta = ctx.subtract(mean_b, mean_a)
        merged_mean = ctx.add(mean_a, ctx.multiply(delta, ctx.divide(w_b, total_w)))

        m2_a = Decimal(left.sum_sq_dev_dec)
        m2_b = Decimal(right.sum_sq_dev_dec)
        cross_term = ctx.multiply(
            ctx.multiply(delta, delta),
            ctx.divide(ctx.multiply(w_a, w_b), total_w),
        )
        merged_m2 = ctx.add(ctx.add(m2_a, m2_b), cross_term)

        merged_feats = tuple(
            str(ctx.add(Decimal(left.weighted_feature_sums_dec[idx]), Decimal(right.weighted_feature_sums_dec[idx])))
            for idx in range(FEATURE_DIM)
        )
        merged_res = str(ctx.add(Decimal(left.weighted_residual_sum_dec), Decimal(right.weighted_residual_sum_dec)))

        kiln_map: dict[str, int] = dict(left.per_kiln_counts)
        for kiln_id, count in right.per_kiln_counts:
            kiln_map[kiln_id] = kiln_map.get(kiln_id, 0) + count

        return HeatAccumulatorState(
            rule_version=left.rule_version,
            active_count=left.active_count + right.active_count,
            masked_count=left.masked_count + right.masked_count,
            total_weight_dec=str(total_w),
            mean_heat_dec=str(merged_mean),
            sum_sq_dev_dec=str(merged_m2),
            weighted_feature_sums_dec=merged_feats,  # type: ignore[arg-type]
            weighted_residual_sum_dec=merged_res,
            per_kiln_counts=tuple(sorted(kiln_map.items())),
        )

    def fold_shard_states(self, states: Sequence[HeatAccumulatorState], rule_version: str) -> HeatAccumulatorState:
        """Fold multiple shard states deterministically into one global state."""
        acc = self.empty_state(rule_version)
        for state in states:
            acc = self.merge_states(acc, state)
        return acc

    def summarize(self, state: HeatAccumulatorState) -> ReducedFeatureSummary:
        """Build a consumer-ready feature summary from an accumulator state."""
        return ReducedFeatureSummary(
            rule_version=state.rule_version,
            active_count=state.active_count,
            masked_count=state.masked_count,
            total_weight=state.total_weight,
            mean_heat=state.mean_heat,
            variance=state.variance,
            feature_means=state.weighted_feature_means,
            residual_mean=state.weighted_residual_mean,
            state=state,
        )
