"""Contracts for ash/moisture spike attenuation and stale rule version fencing."""

from dataclasses import dataclass

from calciner_coal_scale.clinker_pad_mask.contracts import ScaledClinkerRecord


class StaleRuleFenceError(RuntimeError):
    """Raised when an operation attempts to merge or commit stale calibration rule state."""


@dataclass(frozen=True)
class AshFencePolicy:
    """Thresholds controlling coal ash/moisture spike attenuation and scale limits."""

    spike_z_threshold: float = 4.5
    attenuation_floor: float = 0.1
    max_abs_exp2: int = 360
    ash_moisture_excess_limit: float = 0.30


@dataclass(frozen=True)
class FenceAuditItem:
    """Audit entry for a sample attenuated or quarantined by the fence."""

    sample_id: str
    kiln_line_id: str
    original_weight: float
    attenuated_weight: float
    reason: str


@dataclass(frozen=True)
class FenceEvaluationReport:
    """Summary of fence attenuation and version validation over a batch."""

    active_rule_version: str
    gated_records: tuple[ScaledClinkerRecord, ...]
    attenuated_count: int
    blocked_stale_count: int
    extreme_scale_count: int
    audits: tuple[FenceAuditItem, ...]
