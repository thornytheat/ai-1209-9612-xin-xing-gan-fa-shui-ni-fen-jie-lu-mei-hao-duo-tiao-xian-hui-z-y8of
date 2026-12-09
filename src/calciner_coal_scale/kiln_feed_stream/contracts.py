"""Contracts and canonical key structures for kiln feed stream intake."""

from dataclasses import dataclass
from typing import Any, Mapping
import math

SENTINEL_READINGS = (-9999.0, -999.0, -1.0)
DEFAULT_CLINKER_YIELD_RATIO = 1.58


class StreamValidationError(ValueError):
    """Raised when an incoming kiln feed payload violates structural invariants."""


def is_finite_positive(value: float) -> bool:
    """Return True when value is finite and strictly greater than zero."""
    return math.isfinite(value) and value > 0.0


def is_sentinel_reading(value: float) -> bool:
    """Return True when value matches a known empty-hopper or sensor-fault sentinel."""
    if not math.isfinite(value):
        return True
    return any(abs(value - sentinel) <= 1e-9 for sentinel in SENTINEL_READINGS)


@dataclass(frozen=True)
class KilnFeedSample:
    """Single measurement tick from one cement calciner production line."""

    sample_id: str
    kiln_line_id: str
    batch_seq: int
    sample_ts: int
    coal_flow_tph: float
    raw_meal_tph: float
    qnet_ar_kj_kg: float
    ash_pct: float
    moisture_pct: float
    calciner_temp_c: float
    sample_weight: float = 1.0
    is_padding: bool = False
    rule_version: str = "cal-2026.01"

    def canonical_key(self) -> tuple[str, int, int, str]:
        """Return total-order deterministic key across kilns and shards."""
        return (self.kiln_line_id, self.batch_seq, self.sample_ts, self.sample_id)

    def has_stop_or_sentinel(self) -> bool:
        """Return True if this slot represents kiln downtime padding or sensor sentinel."""
        if self.is_padding:
            return True
        if not is_finite_positive(self.sample_weight):
            return True
        if not is_finite_positive(self.coal_flow_tph) or not is_finite_positive(self.raw_meal_tph):
            return True
        if not is_finite_positive(self.qnet_ar_kj_kg):
            return True
        for reading in (
            self.coal_flow_tph,
            self.raw_meal_tph,
            self.qnet_ar_kj_kg,
            self.ash_pct,
            self.moisture_pct,
            self.calciner_temp_c,
        ):
            if is_sentinel_reading(reading):
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample into plain JSON-compatible dictionary."""
        return {
            "sample_id": self.sample_id,
            "kiln_line_id": self.kiln_line_id,
            "batch_seq": self.batch_seq,
            "sample_ts": self.sample_ts,
            "coal_flow_tph": self.coal_flow_tph,
            "raw_meal_tph": self.raw_meal_tph,
            "qnet_ar_kj_kg": self.qnet_ar_kj_kg,
            "ash_pct": self.ash_pct,
            "moisture_pct": self.moisture_pct,
            "calciner_temp_c": self.calciner_temp_c,
            "sample_weight": self.sample_weight,
            "is_padding": self.is_padding,
            "rule_version": self.rule_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], default_rule: str = "cal-2026.01") -> "KilnFeedSample":
        """Build a validated sample from an untyped dictionary."""
        required = ("sample_id", "kiln_line_id", "batch_seq", "sample_ts")
        for field_name in required:
            if field_name not in payload:
                raise StreamValidationError(f"Missing required field: {field_name}")
        sample_id = str(payload["sample_id"]).strip()
        kiln_line_id = str(payload["kiln_line_id"]).strip()
        if not sample_id or not kiln_line_id:
            raise StreamValidationError("sample_id and kiln_line_id must be non-empty")
        return cls(
            sample_id=sample_id,
            kiln_line_id=kiln_line_id,
            batch_seq=int(payload["batch_seq"]),
            sample_ts=int(payload["sample_ts"]),
            coal_flow_tph=float(payload.get("coal_flow_tph", 0.0)),
            raw_meal_tph=float(payload.get("raw_meal_tph", 0.0)),
            qnet_ar_kj_kg=float(payload.get("qnet_ar_kj_kg", 0.0)),
            ash_pct=float(payload.get("ash_pct", 0.0)),
            moisture_pct=float(payload.get("moisture_pct", 0.0)),
            calciner_temp_c=float(payload.get("calciner_temp_c", 880.0)),
            sample_weight=float(payload.get("sample_weight", 1.0)),
            is_padding=bool(payload.get("is_padding", False)),
            rule_version=str(payload.get("rule_version", default_rule)),
        )


@dataclass(frozen=True)
class FeedSliceBatch:
    """Validated, causally truncated batch of kiln feed samples."""

    shard_id: str
    window_cutoff_ts: int
    rule_version: str
    samples: tuple[KilnFeedSample, ...]
    dropped_future_count: int
    masked_padding_count: int
    total_ingested_count: int

    def active_count(self) -> int:
        """Return count of samples that are not downtime padding or sentinels."""
        return sum(1 for item in self.samples if not item.has_stop_or_sentinel())
