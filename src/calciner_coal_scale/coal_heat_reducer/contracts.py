"""Contracts for deterministic cross-kiln heat-rate reduction and shard folding."""

from dataclasses import dataclass
from decimal import Context, Decimal

REDUCER_DECIMAL_CTX = Context(prec=50)
FEATURE_DIM = 4


def to_exact_decimal(value: float) -> Decimal:
    """Convert a finite float into an exact Decimal without binary-to-decimal rounding loss."""
    return Decimal.from_float(float(value))


@dataclass(frozen=True)
class HeatAccumulatorState:
    """Associative sufficient statistics for cross-kiln clinker heat-rate aggregation."""

    rule_version: str
    active_count: int
    masked_count: int
    total_weight_dec: str
    mean_heat_dec: str
    sum_sq_dev_dec: str
    weighted_feature_sums_dec: tuple[str, str, str, str]
    weighted_residual_sum_dec: str
    per_kiln_counts: tuple[tuple[str, int], ...]

    @property
    def total_weight(self) -> float:
        return float(Decimal(self.total_weight_dec))

    @property
    def mean_heat(self) -> float:
        return float(Decimal(self.mean_heat_dec))

    @property
    def sum_sq_dev(self) -> float:
        return float(Decimal(self.sum_sq_dev_dec))

    @property
    def variance(self) -> float:
        total_w = Decimal(self.total_weight_dec)
        if total_w <= 0:
            return 0.0
        val = REDUCER_DECIMAL_CTX.divide(Decimal(self.sum_sq_dev_dec), total_w)
        return max(0.0, float(val))

    @property
    def weighted_feature_means(self) -> tuple[float, float, float, float]:
        total_w = Decimal(self.total_weight_dec)
        if total_w <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        return tuple(
            float(REDUCER_DECIMAL_CTX.divide(Decimal(item), total_w))
            for item in self.weighted_feature_sums_dec
        )  # type: ignore[return-value]

    @property
    def weighted_residual_mean(self) -> float:
        total_w = Decimal(self.total_weight_dec)
        if total_w <= 0:
            return 0.0
        return float(REDUCER_DECIMAL_CTX.divide(Decimal(self.weighted_residual_sum_dec), total_w))

    def to_summary_dict(self) -> dict[str, object]:
        """Serialize numerical summary for diagnostics and checkpointing."""
        return {
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "total_weight": self.total_weight,
            "mean_heat": self.mean_heat,
            "variance": self.variance,
            "sum_sq_dev": self.sum_sq_dev,
            "weighted_feature_means": list(self.weighted_feature_means),
            "weighted_residual_mean": self.weighted_residual_mean,
            "per_kiln_counts": dict(self.per_kiln_counts),
        }


@dataclass(frozen=True)
class ReducedFeatureSummary:
    """Reduced cross-kiln thermal feature statistics ready for model step updates."""

    rule_version: str
    active_count: int
    masked_count: int
    total_weight: float
    mean_heat: float
    variance: float
    feature_means: tuple[float, float, float, float]
    residual_mean: float
    state: HeatAccumulatorState
