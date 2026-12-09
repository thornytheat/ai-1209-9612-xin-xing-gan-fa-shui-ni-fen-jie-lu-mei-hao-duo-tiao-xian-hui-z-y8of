"""Public facade for the extreme_coal_guard subpackage.

The layer links empty-bucket isolation, extreme coal-quality protection, and
adjacent-line arbitration with persisted audit evidence and split-invariant output.
"""

from .contracts import (
    DECISION_ACCEPT_TRANSITION,
    DECISION_ALREADY_MASKED,
    DECISION_DOWNWEIGHT,
    DECISION_EMPTY_BUCKET_ISOLATED,
    DECISION_ISOLATE,
    DECISION_NORMAL,
    REASON_EMPTY_BUCKET_BURST,
    REASON_EXTREME_SCALE_ISOLATED,
    REASON_LOCAL_EXTREME_SPIKE,
    REASON_SPIKE_CROSS_LINE,
    REASON_SPIKE_DOWNWEIGHT,
    REASON_TRANSITION_CORROBORATED,
    REASON_TRANSITION_LOCAL,
    CoalGuardReport,
    ExtremeCoalGuardError,
    ExtremeCoalGuardPolicy,
    GuardEvidenceItem,
    GuardRuleMismatchError,
    LineGuardProfile,
    RegimeTransition,
)
from .service import ExtremeCoalGuardService

# Descriptive aliases for callers that prefer the "coal guard arbitration" naming.
CoalGuardPolicy = ExtremeCoalGuardPolicy
GuardPolicy = ExtremeCoalGuardPolicy
CoalGuardService = ExtremeCoalGuardService
CoalSpikeGuardService = ExtremeCoalGuardService
CoalQualityGuardService = ExtremeCoalGuardService
CrossLineGuardService = ExtremeCoalGuardService
CoalArbitrationService = ExtremeCoalGuardService
GuardReport = CoalGuardReport
ArbitrationReport = CoalGuardReport
GuardEvidence = GuardEvidenceItem
CoalArbitrationReport = CoalGuardReport

__all__ = [
    "CoalGuardPolicy",
    "CoalGuardReport",
    "CoalGuardService",
    "CoalQualityGuardService",
    "CoalArbitrationReport",
    "CoalArbitrationService",
    "CoalSpikeGuardService",
    "CrossLineGuardService",
    "GuardPolicy",
    "GuardReport",
    "GuardEvidence",
    "ArbitrationReport",
    "DECISION_ACCEPT_TRANSITION",
    "DECISION_ALREADY_MASKED",
    "DECISION_DOWNWEIGHT",
    "DECISION_EMPTY_BUCKET_ISOLATED",
    "DECISION_ISOLATE",
    "DECISION_NORMAL",
    "ExtremeCoalGuardError",
    "ExtremeCoalGuardPolicy",
    "ExtremeCoalGuardService",
    "GuardEvidenceItem",
    "GuardRuleMismatchError",
    "LineGuardProfile",
    "REASON_EMPTY_BUCKET_BURST",
    "REASON_EXTREME_SCALE_ISOLATED",
    "REASON_LOCAL_EXTREME_SPIKE",
    "REASON_SPIKE_CROSS_LINE",
    "REASON_SPIKE_DOWNWEIGHT",
    "REASON_TRANSITION_CORROBORATED",
    "REASON_TRANSITION_LOCAL",
    "RegimeTransition",
]
