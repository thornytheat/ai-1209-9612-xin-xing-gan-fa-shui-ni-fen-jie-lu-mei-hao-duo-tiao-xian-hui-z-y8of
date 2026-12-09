"""Contracts for SQLite WAL kiln checkpointing, optimistic locking, and rollback."""

from dataclasses import dataclass
from typing import Any

from calciner_coal_scale.calciner_step_update.contracts import ThermalModelState
from calciner_coal_scale.clinker_pad_mask.contracts import CoalScaleSpec
from calciner_coal_scale.coal_heat_reducer.contracts import HeatAccumulatorState


class OptimisticLockError(RuntimeError):
    """Raised when expected_lock_rev does not match current SQLite WAL ledger revision."""


class LedgerNotFoundError(KeyError):
    """Raised when a requested rule version or shard idempotency key is absent."""


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Persisted checkpoint snapshot combining thermal statistics and model weights."""

    ckpt_id: int
    rule_version: str
    lock_rev: int
    step_index: int
    model_state: ThermalModelState
    heat_state: HeatAccumulatorState
    state_hash: str
    status: str
    journal_mode: str


@dataclass(frozen=True)
class CommitReceipt:
    """Receipt returned after committing or replaying a shard batch."""

    idempotency_key: str
    shard_id: str
    rule_version: str
    lock_rev: int
    idempotent_replay: bool
    checkpoint: CheckpointSnapshot
    guard_report: Any | None = None


@dataclass(frozen=True)
class RetractionReceipt:
    """Receipt returned after retracting a committed late shard and recomputing state."""

    retracted_key: str
    reason: str
    prev_lock_rev: int
    new_lock_rev: int
    remaining_shard_count: int
    checkpoint: CheckpointSnapshot
    guard_report: Any | None = None


@dataclass(frozen=True)
class RollbackOutcome:
    """Outcome of rolling back calibration rules and isolating stale checkpoints/shards."""

    target_rule: CoalScaleSpec
    prev_rule_version: str
    prev_lock_rev: int
    new_lock_rev: int
    isolated_shard_count: int
    isolated_ckpt_count: int
    checkpoint: CheckpointSnapshot
    guard_report: Any | None = None
