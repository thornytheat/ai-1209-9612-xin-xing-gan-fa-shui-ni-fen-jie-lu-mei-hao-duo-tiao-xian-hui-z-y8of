"""Contracts for calciner thermal regression gradient accumulation and step updates."""

from dataclasses import dataclass
from decimal import Decimal

from calciner_coal_scale.coal_heat_reducer.contracts import (
    FEATURE_DIM,
    REDUCER_DECIMAL_CTX,
)


@dataclass(frozen=True)
class RegressionStepConfig:
    """Hyperparameters for ridge-regularized thermal heat-rate step updates."""

    base_lr: float = 0.04
    lr_decay: float = 0.015
    l2_reg: float = 0.001
    clip_norm: float = 25.0
    feature_dim: int = FEATURE_DIM


@dataclass(frozen=True)
class GradientAccumulator:
    """Associative high-precision gradient buffer across kiln shards."""

    rule_version: str
    active_count: int
    total_weight_dec: str
    grad_sums_dec: tuple[str, str, str, str]
    bias_grad_sum_dec: str
    loss_sum_dec: str

    @property
    def total_weight(self) -> float:
        return float(Decimal(self.total_weight_dec))

    def mean_feature_gradients(self) -> tuple[float, float, float, float]:
        total_w = Decimal(self.total_weight_dec)
        if total_w <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        return tuple(
            float(REDUCER_DECIMAL_CTX.divide(Decimal(g), total_w))
            for g in self.grad_sums_dec
        )  # type: ignore[return-value]

    def mean_bias_gradient(self) -> float:
        total_w = Decimal(self.total_weight_dec)
        if total_w <= 0:
            return 0.0
        return float(REDUCER_DECIMAL_CTX.divide(Decimal(self.bias_grad_sum_dec), total_w))

    def mean_loss(self) -> float:
        total_w = Decimal(self.total_weight_dec)
        if total_w <= 0:
            return 0.0
        return float(REDUCER_DECIMAL_CTX.divide(Decimal(self.loss_sum_dec), total_w))


@dataclass(frozen=True)
class ThermalModelState:
    """Immutable parameter snapshot of the calciner thermal regression model."""

    rule_version: str
    step_index: int
    weights: tuple[float, float, float, float]
    bias: float
    last_loss: float
    last_grad_norm: float

    def to_dict(self) -> dict[str, object]:
        """Serialize model state to JSON-friendly dictionary."""
        return {
            "rule_version": self.rule_version,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "bias": self.bias,
            "last_loss": self.last_loss,
            "last_grad_norm": self.last_grad_norm,
        }


@dataclass(frozen=True)
class StepUpdateOutcome:
    """Result returned by a single regression optimizer step."""

    model_state: ThermalModelState
    clipped: bool
    effective_lr: float
    skipped_zero_weight: bool
