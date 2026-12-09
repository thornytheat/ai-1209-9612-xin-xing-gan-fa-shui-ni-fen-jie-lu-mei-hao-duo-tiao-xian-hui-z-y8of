"""Contracts for extreme coal-quality arbitration, adjacent-line adjudication, and audit evidence."""

from dataclasses import dataclass, field
from typing import Any

from calciner_coal_scale.clinker_pad_mask.contracts import ScaledClinkerRecord

# Adjudication labels emitted by the cross-line extreme coal guard.
DECISION_NORMAL = "normal"
DECISION_ALREADY_MASKED = "already_masked"
DECISION_DOWNWEIGHT = "downweight"
DECISION_ISOLATE = "isolate"
DECISION_ACCEPT_TRANSITION = "accept_transition"
DECISION_EMPTY_BUCKET_ISOLATED = "empty_bucket_isolated"

# Deterministic audit reasons (also used as gated record mask_reason).
REASON_LOCAL_EXTREME_SPIKE = "extreme_coal_spike_local_isolated"
REASON_EXTREME_SCALE_ISOLATED = "extreme_scale_exponent_isolated"
REASON_SPIKE_DOWNWEIGHT = "thermal_spike_robust_z_downweighted"
REASON_SPIKE_CROSS_LINE = "thermal_spike_cross_line_observed_downweighted"
REASON_TRANSITION_CORROBORATED = "inferior_coal_transition_cross_line_corroborated"
REASON_TRANSITION_LOCAL = "inferior_coal_transition_uncorroborated_downweighted"
REASON_EMPTY_BUCKET_BURST = "empty_bucket_batch_burst_isolated"


class ExtremeCoalGuardError(RuntimeError):
    """Base class for extreme coal guard contract violations."""


class GuardRuleMismatchError(ExtremeCoalGuardError):
    """Raised when a guard evaluation mixes records bound to different calibration rules."""


@dataclass(frozen=True)
class ExtremeCoalGuardPolicy:
    """Thresholds for robust spike detection, transition recognition, and neighbor corroboration.

    All thresholds are deterministic and tunable from ``config/defaults.json``.  The guard is a
    pure function of the canonical record multiset of an evaluation window, so decisions never
    depend on how the window was sliced, shuffled, or sharded.
    """

    spike_z_threshold: float = 4.5
    isolate_z_threshold: float = 8.0
    transition_z_threshold: float = 2.5
    transition_min_run: int = 3
    corroborate_min_lines: int = 1
    corroboration_tolerance_ts: int = 300
    downweight_floor: float = 0.10
    uncorroborated_transition_factor: float = 0.50
    isolate_extreme_exp2: int = 360
    empty_bucket_min_run: int = 3
    empty_bucket_heat_ratio: float = 0.02
    quality_qnet_shift_log: float = 0.08
    quality_ash_moist_index: float = 0.12
    quality_hard_qnet_log: float = 0.35
    max_ash_pct: float = 42.0
    max_moisture_pct: float = 22.0
    min_robust_sigma: float = 1.0
    relative_robust_sigma_floor: float = 0.03
    neighbor_shift_min_samples: int = 2
    enable_cross_line: bool = True

    def hard_ash_moist_index_threshold(self) -> float:
        """Combined ash+moisture feature[3] level implied by the raw percentage hard limits."""
        return (self.max_ash_pct + self.max_moisture_pct) / 100.0 - 0.22

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> "ExtremeCoalGuardPolicy":
        """Build a policy from a config mapping, ignoring unknown keys and coercing types."""
        if not mapping:
            return cls()
        known = {field_name for field_name in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for key, value in mapping.items():
            if key not in known or value is None:
                continue
            current = getattr(cls(), key)
            if isinstance(current, bool):
                kwargs[key] = bool(value)
            elif isinstance(current, int):
                kwargs[key] = int(value)
            else:
                kwargs[key] = float(value)
        return cls(**kwargs)

    def validate(self) -> None:
        """Fail fast on non-sensical threshold configuration."""
        if self.spike_z_threshold <= 0 or self.isolate_z_threshold < self.spike_z_threshold:
            raise ValueError("spike/isolate z thresholds must be positive and ordered")
        if not (0.0 < self.downweight_floor <= 1.0):
            raise ValueError("downweight_floor must lie in (0, 1]")
        if not (0.0 < self.uncorroborated_transition_factor <= 1.0):
            raise ValueError("uncorroborated_transition_factor must lie in (0, 1]")
        if self.transition_min_run <= 0 or self.empty_bucket_min_run <= 0:
            raise ValueError("minimum run lengths must be strictly positive")
        if self.corroborate_min_lines < 0 or self.neighbor_shift_min_samples <= 0:
            raise ValueError("corroboration counters must be non-negative/positive")


@dataclass(frozen=True)
class LineGuardProfile:
    """Robust per-line operating profile used for adjacent-line adjudication."""

    kiln_line_id: str
    active_count: int
    center_heat_kcal_per_kg: float
    robust_sigma_heat: float
    median_qnet_log_dev: float
    median_ash_moist_index: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "kiln_line_id": self.kiln_line_id,
            "active_count": self.active_count,
            "center_heat_kcal_per_kg": round(self.center_heat_kcal_per_kg, 6),
            "robust_sigma_heat": round(self.robust_sigma_heat, 6),
            "median_qnet_log_dev": round(self.median_qnet_log_dev, 6),
            "median_ash_moist_index": round(self.median_ash_moist_index, 6),
        }


@dataclass(frozen=True)
class GuardEvidenceItem:
    """Persistent audit trail for one adjudicated sample (isolate/downweight/transition/burst)."""

    sample_id: str
    kiln_line_id: str
    batch_seq: int
    sample_ts: int
    decision: str
    reason: str
    original_weight: float
    final_weight: float
    factor: float
    line_robust_z: float
    cross_line_robust_z: float
    neighbor_corroborated: bool
    transition_id: str = ""
    upstream_mask_reason: str = ""
    neighbor_lines: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "kiln_line_id": self.kiln_line_id,
            "batch_seq": self.batch_seq,
            "sample_ts": self.sample_ts,
            "decision": self.decision,
            "reason": self.reason,
            "original_weight": self.original_weight,
            "final_weight": self.final_weight,
            "factor": self.factor,
            "line_robust_z": round(self.line_robust_z, 6),
            "cross_line_robust_z": round(self.cross_line_robust_z, 6),
            "neighbor_corroborated": self.neighbor_corroborated,
            "transition_id": self.transition_id,
            "upstream_mask_reason": self.upstream_mask_reason,
            "neighbor_lines": list(self.neighbor_lines),
        }


@dataclass(frozen=True)
class RegimeTransition:
    """A sustained same-direction coal-quality shift on one line, with neighbor corroboration."""

    transition_id: str
    kiln_line_id: str
    direction: str
    start_ts: int
    end_ts: int
    sample_ids: tuple[str, ...]
    run_length: int
    corroborated: bool
    corroborating_lines: tuple[str, ...]
    mean_qnet_log_dev: float
    mean_ash_moist_index: float
    applied_factor: float
    decision: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "kiln_line_id": self.kiln_line_id,
            "direction": self.direction,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "sample_ids": list(self.sample_ids),
            "run_length": self.run_length,
            "corroborated": self.corroborated,
            "corroborating_lines": list(self.corroborating_lines),
            "mean_qnet_log_dev": round(self.mean_qnet_log_dev, 6),
            "mean_ash_moist_index": round(self.mean_ash_moist_index, 6),
            "applied_factor": self.applied_factor,
            "decision": self.decision,
        }


@dataclass(frozen=True)
class CoalGuardReport:
    """Deterministic adjudication result over one canonical evaluation window."""

    rule_version: str
    input_count: int
    gated_records: tuple[ScaledClinkerRecord, ...]
    decision_counts: dict[str, int] = field(default_factory=dict)
    evidence: tuple[GuardEvidenceItem, ...] = ()
    transitions: tuple[RegimeTransition, ...] = ()
    line_profiles: tuple[LineGuardProfile, ...] = ()
    fingerprint: str = ""

    @property
    def isolated_count(self) -> int:
        return self.decision_counts.get(DECISION_ISOLATE, 0) + self.decision_counts.get(
            DECISION_EMPTY_BUCKET_ISOLATED, 0
        )

    @property
    def hard_isolated_count(self) -> int:
        return self.decision_counts.get(DECISION_ISOLATE, 0)

    @property
    def empty_bucket_count(self) -> int:
        return self.decision_counts.get(DECISION_EMPTY_BUCKET_ISOLATED, 0)

    @property
    def downweighted_count(self) -> int:
        return self.decision_counts.get(DECISION_DOWNWEIGHT, 0)

    @property
    def transition_accepted_count(self) -> int:
        return self.decision_counts.get(DECISION_ACCEPT_TRANSITION, 0)

    @property
    def transition_count(self) -> int:
        return len(self.transitions)

    def weight_map(self) -> dict[str, tuple[str, float, bool]]:
        """Return ``sample_id -> (decision label, final weight, masked)`` for parity checks."""
        return {
            rec.sample_id: (
                self._decision_of(rec),
                rec.effective_weight,
                rec.masked,
            )
            for rec in self.gated_records
        }

    def _decision_of(self, rec: ScaledClinkerRecord) -> str:
        for item in self.evidence:
            if item.sample_id == rec.sample_id:
                return item.decision
        return DECISION_ALREADY_MASKED if rec.masked else DECISION_NORMAL

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-friendly diagnostics/audit payload."""
        return {
            "rule_version": self.rule_version,
            "input_count": self.input_count,
            "fingerprint": self.fingerprint,
            "decision_counts": dict(sorted(self.decision_counts.items())),
            "isolated_count": self.isolated_count,
            "hard_isolated_count": self.hard_isolated_count,
            "empty_bucket_count": self.empty_bucket_count,
            "downweighted_count": self.downweighted_count,
            "transition_accepted_count": self.transition_accepted_count,
            "transition_count": self.transition_count,
            "evidence_count": len(self.evidence),
            "line_profiles": [profile.to_dict() for profile in self.line_profiles],
            "transitions": [transition.to_dict() for transition in self.transitions],
            "evidence": [item.to_dict() for item in self.evidence],
        }
