"""Contracts for five-way numerical parity verification, O(N) benching, and fault replay."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParityReport:
    """Comparison summary across single, micro-batch, full-batch, shuffled, and sharded runs."""

    passed: bool
    sample_count: int
    active_count: int
    max_mean_diff: float
    max_var_diff: float
    max_weight_diff: float
    baseline_mean_heat: float
    baseline_variance: float
    mode_means: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "sample_count": self.sample_count,
            "active_count": self.active_count,
            "max_mean_diff": self.max_mean_diff,
            "max_var_diff": self.max_var_diff,
            "max_weight_diff": self.max_weight_diff,
            "baseline_mean_heat": self.baseline_mean_heat,
            "baseline_variance": self.baseline_variance,
            "mode_means": self.mode_means,
        }


@dataclass(frozen=True)
class ScaleBenchmarkReport:
    """Latency and peak traced memory metrics for an N-item end-to-end probe."""

    items_requested: int
    active_items: int
    elapsed_ms: float
    peak_kib: float
    throughput_items_per_sec: float
    extreme_scale_finite: bool
    mean_heat: float

    def to_dict(self) -> dict[str, object]:
        return {
            "items_requested": self.items_requested,
            "active_items": self.active_items,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_kib": round(self.peak_kib, 2),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 1),
            "extreme_scale_finite": self.extreme_scale_finite,
            "mean_heat": self.mean_heat,
        }


@dataclass(frozen=True)
class FaultReplayItem:
    """Outcome of a single deterministic fault-injection replay scenario."""

    case_name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {"case_name": self.case_name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class GuardSplitParityReport:
    """Guard arbitration equivalence across full/micro/line/hash/shuffled split modes."""

    passed: bool
    sample_count: int
    fingerprint_full: str
    mode_fingerprints: dict[str, str]
    max_weight_diff: float
    decision_counts_full: dict[str, int]
    modes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "sample_count": self.sample_count,
            "fingerprint_full": self.fingerprint_full,
            "mode_fingerprints": dict(sorted(self.mode_fingerprints.items())),
            "max_weight_diff": self.max_weight_diff,
            "decision_counts_full": dict(sorted(self.decision_counts_full.items())),
            "modes": list(self.modes),
        }


@dataclass(frozen=True)
class FaultReplaySuiteReport:
    """Aggregated report over all fault-injection scenarios."""

    passed_count: int
    total_count: int
    all_passed: bool
    items: tuple[FaultReplayItem, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed_count": self.passed_count,
            "total_count": self.total_count,
            "all_passed": self.all_passed,
            "items": [item.to_dict() for item in self.items],
        }
