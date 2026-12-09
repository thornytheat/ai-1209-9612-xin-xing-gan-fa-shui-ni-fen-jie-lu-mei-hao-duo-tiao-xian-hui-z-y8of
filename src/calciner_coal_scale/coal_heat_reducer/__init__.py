"""Public facade for coal_heat_reducer subpackage."""

from .contracts import (
    FEATURE_DIM,
    REDUCER_DECIMAL_CTX,
    HeatAccumulatorState,
    ReducedFeatureSummary,
    to_exact_decimal,
)
from .service import CoalHeatReducerService, RuleMismatchReductionError

__all__ = [
    "CoalHeatReducerService",
    "FEATURE_DIM",
    "HeatAccumulatorState",
    "REDUCER_DECIMAL_CTX",
    "ReducedFeatureSummary",
    "RuleMismatchReductionError",
    "to_exact_decimal",
]
