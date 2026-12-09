"""Public facade for clinker_pad_mask subpackage."""

from .contracts import (
    KJ_PER_KCAL,
    MIN_VARIANCE_FLOOR,
    MIN_WEIGHT_FLOOR,
    CoalScaleSpec,
    MaskedBatchResult,
    ScaledClinkerRecord,
)
from .service import ClinkerPadMaskService

__all__ = [
    "ClinkerPadMaskService",
    "CoalScaleSpec",
    "KJ_PER_KCAL",
    "MIN_VARIANCE_FLOOR",
    "MIN_WEIGHT_FLOOR",
    "MaskedBatchResult",
    "ScaledClinkerRecord",
]
