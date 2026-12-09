"""Service enforcing ash/moisture spike attenuation and cross-version state isolation."""

import math
from typing import Sequence

from calciner_coal_scale.calciner_step_update.contracts import (
    GradientAccumulator,
    ThermalModelState,
)
from calciner_coal_scale.clinker_pad_mask.contracts import (
    MIN_VARIANCE_FLOOR,
    ScaledClinkerRecord,
)
from calciner_coal_scale.coal_heat_reducer.contracts import HeatAccumulatorState

from .contracts import (
    AshFencePolicy,
    FenceAuditItem,
    FenceEvaluationReport,
    StaleRuleFenceError,
)


class AshScaleFenceService:
    """Guards thermal regression against extreme coal spikes and rolled-back rule states."""

    def __init__(
        self,
        active_rule_version: str = "cal-2026.01",
        policy: AshFencePolicy | None = None,
    ) -> None:
        self._active_rule_version = active_rule_version
        self._policy = policy or AshFencePolicy()
        self._fenced_old_versions: set[str] = set()

    @property
    def active_rule_version(self) -> str:
        """Return currently enforced calibration rule version."""
        return self._active_rule_version

    @property
    def fenced_versions(self) -> frozenset[str]:
        """Return rule versions currently quarantined after upgrade or rollback."""
        return frozenset(self._fenced_old_versions)

    def switch_rule_version(self, target_rule_version: str, fence_previous: bool = True) -> None:
        """Update active rule version and optionally quarantine the outgoing version."""
        if not target_rule_version.strip():
            raise ValueError("target_rule_version must be non-empty")
        if fence_previous and self._active_rule_version != target_rule_version:
            self._fenced_old_versions.add(self._active_rule_version)
        self._fenced_old_versions.discard(target_rule_version)
        self._active_rule_version = target_rule_version

    def assert_rule_active(self, rule_version: str) -> None:
        """Verify that rule_version matches active rule and is not quarantined."""
        if rule_version in self._fenced_old_versions or rule_version != self._active_rule_version:
            raise StaleRuleFenceError(
                f"Rule version '{rule_version}' is fenced; active rule is '{self._active_rule_version}'"
            )

    def assert_pipeline_alignment(
        self,
        model_state: ThermalModelState,
        heat_state: HeatAccumulatorState,
    ) -> None:
        """Ensure model parameters and heat statistics share the active rule version."""
        self.assert_rule_active(model_state.rule_version)
        self.assert_rule_active(heat_state.rule_version)

    def quarantine_stale_accumulators(
        self,
        accumulators: Sequence[GradientAccumulator],
    ) -> tuple[list[GradientAccumulator], int]:
        """Filter out any gradient accumulators produced under stale or rolled-back rules."""
        fresh: list[GradientAccumulator] = []
        blocked = 0
        for acc in accumulators:
            if acc.rule_version == self._active_rule_version and acc.rule_version not in self._fenced_old_versions:
                fresh.append(acc)
            else:
                blocked += 1
        return fresh, blocked

    def evaluate_records(
        self,
        records: Sequence[ScaledClinkerRecord],
        baseline_mean: float,
        baseline_std: float,
        strict_version: bool = True,
    ) -> FenceEvaluationReport:
        """Attenuate ash/moisture/scale outliers and reject or mask stale-rule records."""
        safe_std = max(math.sqrt(MIN_VARIANCE_FLOOR), baseline_std if math.isfinite(baseline_std) else 0.0)
        safe_mean = baseline_mean if math.isfinite(baseline_mean) else 0.0

        gated: list[ScaledClinkerRecord] = []
        audits: list[FenceAuditItem] = []
        attenuated_count = 0
        blocked_stale_count = 0
        extreme_scale_count = 0

        for rec in records:
            if rec.rule_version != self._active_rule_version or rec.rule_version in self._fenced_old_versions:
                if strict_version:
                    raise StaleRuleFenceError(
                        f"Sample {rec.sample_id} carries stale rule '{rec.rule_version}' != '{self._active_rule_version}'"
                    )
                blocked_stale_count += 1
                gated.append(
                    ScaledClinkerRecord(
                        sample_id=rec.sample_id,
                        kiln_line_id=rec.kiln_line_id,
                        batch_seq=rec.batch_seq,
                        sample_ts=rec.sample_ts,
                        rule_version=self._active_rule_version,
                        effective_weight=0.0,
                        masked=True,
                        mask_reason="stale_rule_fenced",
                        heat_rate_kcal_per_kg=0.0,
                        mantissa=0.0,
                        exp2=0,
                        features=(0.0, 0.0, 0.0, 0.0),
                        target_residual=0.0,
                    )
                )
                audits.append(
                    FenceAuditItem(
                        sample_id=rec.sample_id,
                        kiln_line_id=rec.kiln_line_id,
                        original_weight=rec.effective_weight,
                        attenuated_weight=0.0,
                        reason="stale_rule_fenced",
                    )
                )
                continue

            if rec.masked or rec.effective_weight <= 0.0:
                gated.append(rec)
                continue

            factor = 1.0
            reason = ""
            if abs(rec.exp2) > self._policy.max_abs_exp2:
                extreme_scale_count += 1
                factor = min(factor, self._policy.attenuation_floor)
                reason = "extreme_scale_exponent"

            z_score = abs(rec.heat_rate_kcal_per_kg - safe_mean) / safe_std
            if math.isfinite(z_score) and z_score > self._policy.spike_z_threshold:
                z_factor = max(self._policy.attenuation_floor, self._policy.spike_z_threshold / z_score)
                if z_factor < factor:
                    factor = z_factor
                    reason = "thermal_spike_attenuated"

            ash_moist_excess = rec.features[3]
            if ash_moist_excess > self._policy.ash_moisture_excess_limit:
                factor = min(factor, max(self._policy.attenuation_floor, 0.5))
                reason = reason or "ash_moisture_spike"

            if factor < 1.0:
                new_weight = rec.effective_weight * factor
                attenuated_count += 1
                audits.append(
                    FenceAuditItem(
                        sample_id=rec.sample_id,
                        kiln_line_id=rec.kiln_line_id,
                        original_weight=rec.effective_weight,
                        attenuated_weight=new_weight,
                        reason=reason,
                    )
                )
                gated.append(
                    ScaledClinkerRecord(
                        sample_id=rec.sample_id,
                        kiln_line_id=rec.kiln_line_id,
                        batch_seq=rec.batch_seq,
                        sample_ts=rec.sample_ts,
                        rule_version=rec.rule_version,
                        effective_weight=new_weight,
                        masked=False,
                        mask_reason=reason,
                        heat_rate_kcal_per_kg=rec.heat_rate_kcal_per_kg,
                        mantissa=rec.mantissa,
                        exp2=rec.exp2,
                        features=rec.features,
                        target_residual=rec.target_residual,
                    )
                )
            else:
                gated.append(rec)

        return FenceEvaluationReport(
            active_rule_version=self._active_rule_version,
            gated_records=tuple(gated),
            attenuated_count=attenuated_count,
            blocked_stale_count=blocked_stale_count,
            extreme_scale_count=extreme_scale_count,
            audits=tuple(audits),
        )
