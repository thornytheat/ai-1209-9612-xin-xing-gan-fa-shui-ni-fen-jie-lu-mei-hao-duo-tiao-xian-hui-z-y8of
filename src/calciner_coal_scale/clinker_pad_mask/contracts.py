"""Contracts for coal calorific scaling, downtime masking, and variance guards."""

from dataclasses import dataclass

MIN_VARIANCE_FLOOR = 1e-12
MIN_WEIGHT_FLOOR = 1e-15
KJ_PER_KCAL = 4.184


@dataclass(frozen=True)
class CoalScaleSpec:
    """Calibration specification governing coal net calorific scaling."""

    rule_version: str
    base_qnet_kj_per_kg: float = 22600.0
    ash_penalty_coeff: float = 0.012
    moisture_penalty_coeff: float = 0.018
    scale_multiplier: float = 1.0
    clinker_target_kcal_per_kg: float = 735.0


@dataclass(frozen=True)
class ScaledClinkerRecord:
    """Scale-normalized and downtime-masked record ready for cross-kiln reduction."""

    sample_id: str
    kiln_line_id: str
    batch_seq: int
    sample_ts: int
    rule_version: str
    effective_weight: float
    masked: bool
    mask_reason: str
    heat_rate_kcal_per_kg: float
    mantissa: float
    exp2: int
    features: tuple[float, float, float, float]
    target_residual: float

    def canonical_key(self) -> tuple[str, int, int, str]:
        """Return deterministic ordering key aligned with stream ingestion."""
        return (self.kiln_line_id, self.batch_seq, self.sample_ts, self.sample_id)


@dataclass(frozen=True)
class MaskedBatchResult:
    """Output of masking and calorific scaling over a batch slice."""

    rule_version: str
    records: tuple[ScaledClinkerRecord, ...]
    active_count: int
    masked_count: int
    total_effective_weight: float
    flat_feed_variance_guarded: bool
    guarded_std_dev: float
    max_abs_exp2: int
