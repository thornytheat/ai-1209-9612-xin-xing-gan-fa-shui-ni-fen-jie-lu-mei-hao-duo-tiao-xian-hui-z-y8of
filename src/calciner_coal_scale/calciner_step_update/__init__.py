"""Public facade for calciner_step_update subpackage."""

from .contracts import (
    GradientAccumulator,
    RegressionStepConfig,
    StepUpdateOutcome,
    ThermalModelState,
)
from .service import CalcinerStepUpdateService, GradientVersionMismatchError

__all__ = [
    "CalcinerStepUpdateService",
    "GradientAccumulator",
    "GradientVersionMismatchError",
    "RegressionStepConfig",
    "StepUpdateOutcome",
    "ThermalModelState",
]
