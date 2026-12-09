"""Scale-robust calorific normalization, downtime masking, and zero-variance guard."""

import math
from typing import Sequence

from calciner_coal_scale.kiln_feed_stream.contracts import (
    DEFAULT_CLINKER_YIELD_RATIO,
    KilnFeedSample,
    is_finite_positive,
)

from .contracts import (
    KJ_PER_KCAL,
    MIN_VARIANCE_FLOOR,
    MIN_WEIGHT_FLOOR,
    CoalScaleSpec,
    MaskedBatchResult,
    ScaledClinkerRecord,
)

_MAX_SAFE_EXP2 = 960
_MIN_SAFE_EXP2 = -960


def _frexp_pair(value: float) -> tuple[float, int]:
    """Decompose positive finite float into normalized mantissa in [0.5, 1) and base-2 exponent."""
    return math.frexp(value)


def _mul_div_frexp(
    numerators: Sequence[float],
    denominators: Sequence[float],
) -> tuple[float, int]:
    """Multiply numerators and divide by denominators in mantissa-exponent space to avoid overflow."""
    mantissa = 1.0
    exp2 = 0
    for val in numerators:
        m, e = _frexp_pair(val)
        mantissa *= m
        exp2 += e
        m, e = math.frexp(mantissa)
        mantissa = m
        exp2 += e
    for val in denominators:
        m, e = _frexp_pair(val)
        mantissa /= m
        exp2 -= e
        m, e = math.frexp(mantissa)
        mantissa = m
        exp2 += e
    return mantissa, exp2


def _project_frexp_to_float(mantissa: float, exp2: int) -> float:
    """Safely project exponent-separated number back into finite IEEE-754 range."""
    if exp2 > _MAX_SAFE_EXP2:
        return math.ldexp(mantissa, _MAX_SAFE_EXP2)
    if exp2 < _MIN_SAFE_EXP2:
        return math.ldexp(mantissa, _MIN_SAFE_EXP2)
    return math.ldexp(mantissa, exp2)


def _signed_log_ratio(mantissa: float, exp2: int, reference: float) -> float:
    """Compute log(value / reference) stably in exponent space without intermediate overflow."""
    ref_m, ref_e = _frexp_pair(reference)
    ratio_m = mantissa / ref_m
    ratio_e = exp2 - ref_e
    return math.log(ratio_m) + ratio_e * math.log(2.0)


class ClinkerPadMaskService:
    """Transforms raw kiln samples into masked, scale-safe clinker thermal features."""

    def __init__(self, spec: CoalScaleSpec | None = None) -> None:
        self._spec = spec or CoalScaleSpec(rule_version="cal-2026.01")

    @property
    def current_spec(self) -> CoalScaleSpec:
        """Return currently active coal calibration specification."""
        return self._spec

    def apply_rule_spec(self, spec: CoalScaleSpec) -> None:
        """Switch calibration specification atomically upon rule upgrade or rollback."""
        self._spec = spec

    def _zero_record(self, sample: KilnFeedSample, reason: str) -> ScaledClinkerRecord:
        return ScaledClinkerRecord(
            sample_id=sample.sample_id,
            kiln_line_id=sample.kiln_line_id,
            batch_seq=sample.batch_seq,
            sample_ts=sample.sample_ts,
            rule_version=self._spec.rule_version,
            effective_weight=0.0,
            masked=True,
            mask_reason=reason,
            heat_rate_kcal_per_kg=0.0,
            mantissa=0.0,
            exp2=0,
            features=(0.0, 0.0, 0.0, 0.0),
            target_residual=0.0,
        )

    def scale_and_mask_sample(self, sample: KilnFeedSample) -> ScaledClinkerRecord:
        """Apply strict zero-contribution mask or scale sample without overflow/underflow."""
        if sample.is_padding:
            return self._zero_record(sample, "downtime_padding")
        if sample.has_stop_or_sentinel():
            return self._zero_record(sample, "empty_hopper_or_sentinel")
        if sample.sample_weight <= MIN_WEIGHT_FLOOR:
            return self._zero_record(sample, "non_positive_weight")

        ash_frac = max(0.0, min(95.0, sample.ash_pct)) / 100.0
        moist_frac = max(0.0, min(95.0, sample.moisture_pct)) / 100.0
        quality_factor = max(
            0.1,
            1.0
            - self._spec.ash_penalty_coeff * ash_frac
            - self._spec.moisture_penalty_coeff * moist_frac,
        )

        mantissa, exp2 = _mul_div_frexp(
            numerators=(
                sample.coal_flow_tph,
                sample.qnet_ar_kj_kg,
                self._spec.scale_multiplier,
                quality_factor,
                DEFAULT_CLINKER_YIELD_RATIO,
            ),
            denominators=(sample.raw_meal_tph, KJ_PER_KCAL),
        )
        heat_rate = _project_frexp_to_float(mantissa, exp2)
        if not math.isfinite(heat_rate):
            return self._zero_record(sample, "non_finite_heat_rate")

        log_qnet_dev = _signed_log_ratio(
            *_frexp_pair(sample.qnet_ar_kj_kg),
            reference=max(1.0, self._spec.base_qnet_kj_per_kg),
        )
        coal_to_meal_m, coal_to_meal_e = _mul_div_frexp(
            numerators=(sample.coal_flow_tph,),
            denominators=(sample.raw_meal_tph,),
        )
        coal_meal_ratio = _project_frexp_to_float(coal_to_meal_m, coal_to_meal_e)
        # Bound feature magnitude when extreme test values are injected while keeping monotonic sensitivity
        bounded_ratio = math.tanh(coal_meal_ratio * 10.0)
        temp_norm = max(-5.0, min(5.0, (sample.calciner_temp_c - 880.0) / 100.0))
        ash_moist_index = max(-5.0, min(5.0, (ash_frac + moist_frac) - 0.22))

        features = (
            max(-20.0, min(20.0, log_qnet_dev)),
            bounded_ratio,
            temp_norm,
            ash_moist_index,
        )
        if not all(math.isfinite(f) for f in features):
            return self._zero_record(sample, "non_finite_feature")

        residual = heat_rate - self._spec.clinker_target_kcal_per_kg
        return ScaledClinkerRecord(
            sample_id=sample.sample_id,
            kiln_line_id=sample.kiln_line_id,
            batch_seq=sample.batch_seq,
            sample_ts=sample.sample_ts,
            rule_version=self._spec.rule_version,
            effective_weight=float(sample.sample_weight),
            masked=False,
            mask_reason="active",
            heat_rate_kcal_per_kg=heat_rate,
            mantissa=mantissa,
            exp2=exp2,
            features=features,
            target_residual=residual,
        )

    def process_batch(self, samples: Sequence[KilnFeedSample]) -> MaskedBatchResult:
        """Process a batch of samples and compute guarded batch variance diagnostics."""
        records = tuple(self.scale_and_mask_sample(sample) for sample in samples)
        active = [rec for rec in records if not rec.masked and is_finite_positive(rec.effective_weight)]
        masked_count = len(records) - len(active)

        if not active:
            return MaskedBatchResult(
                rule_version=self._spec.rule_version,
                records=records,
                active_count=0,
                masked_count=masked_count,
                total_effective_weight=0.0,
                flat_feed_variance_guarded=True,
                guarded_std_dev=math.sqrt(MIN_VARIANCE_FLOOR),
                max_abs_exp2=0,
            )

        anchor = active[0].heat_rate_kcal_per_kg
        total_w = 0.0
        shifted_sum = 0.0
        for rec in active:
            total_w += rec.effective_weight
            shifted_sum += rec.effective_weight * (rec.heat_rate_kcal_per_kg - anchor)

        mean_val = anchor + (shifted_sum / total_w)
        sq_dev_sum = 0.0
        for rec in active:
            diff = rec.heat_rate_kcal_per_kg - mean_val
            sq_dev_sum += rec.effective_weight * (diff * diff)

        raw_variance = sq_dev_sum / total_w
        guarded = raw_variance < MIN_VARIANCE_FLOOR
        safe_variance = MIN_VARIANCE_FLOOR if guarded else raw_variance
        max_abs_exp2 = max(abs(rec.exp2) for rec in active)

        return MaskedBatchResult(
            rule_version=self._spec.rule_version,
            records=records,
            active_count=len(active),
            masked_count=masked_count,
            total_effective_weight=total_w,
            flat_feed_variance_guarded=guarded,
            guarded_std_dev=math.sqrt(safe_variance),
            max_abs_exp2=max_abs_exp2,
        )
