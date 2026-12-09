"""Unit tests for cement_wal_ckpt SQLite WAL locks, idempotency, retraction, and rollback."""

from pathlib import Path
import tempfile
import unittest

from calciner_coal_scale.ash_scale_fence import StaleRuleFenceError
from calciner_coal_scale.cement_wal_ckpt import (
    CementWalCheckpointService,
    LedgerNotFoundError,
    OptimisticLockError,
)
from calciner_coal_scale.clinker_pad_mask import ClinkerPadMaskService, CoalScaleSpec
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample


class TestCementWalCkpt(unittest.TestCase):
    """Tests WAL journal mode, BEGIN IMMEDIATE optimistic lock, idempotency, retraction, and rollback."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "kiln_wal.sqlite3"
        self.spec_v1 = CoalScaleSpec(rule_version="cal-2026.01")
        self.masker = ClinkerPadMaskService(self.spec_v1)
        self.wal = CementWalCheckpointService(self.db_path, initial_rule=self.spec_v1)

    def tearDown(self) -> None:
        self.wal.close()
        self.tmpdir.cleanup()

    def _make_records(self, prefix: str, count: int, rule_version: str = "cal-2026.01") -> tuple:
        spec = CoalScaleSpec(rule_version=rule_version)
        masker = ClinkerPadMaskService(spec)
        samples = [
            KilnFeedSample(
                f"{prefix}-{i}",
                f"K{(i % 2) + 1}",
                i,
                1_760_000_000 + i * 60,
                14.0 + 0.2 * i,
                225.0,
                22500.0 + 80.0 * i,
                18.0,
                5.0,
                880.0 + i,
                1.0,
                False,
                rule_version,
            )
            for i in range(count)
        ]
        return masker.process_batch(samples).records

    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        rev, spec, ckpt = self.wal.current_status()
        self.assertEqual(rev, 0)
        self.assertEqual(spec.rule_version, "cal-2026.01")
        self.assertEqual(ckpt.journal_mode, "WAL")

    def test_optimistic_lock_rejects_stale_expected_rev(self) -> None:
        recs = self._make_records("L", 3)
        r1 = self.wal.commit_shard_batch("key-1", "shard-1", recs, expected_lock_rev=0)
        self.assertEqual(r1.lock_rev, 1)
        with self.assertRaises(OptimisticLockError):
            self.wal.commit_shard_batch("key-2", "shard-2", recs, expected_lock_rev=0)

    def test_idempotency_key_replay_does_not_double_count(self) -> None:
        recs = self._make_records("IDEM", 4)
        first = self.wal.commit_shard_batch("idem-abc", "shard-1", recs, expected_lock_rev=0)
        replay = self.wal.commit_shard_batch("idem-abc", "shard-1", recs, expected_lock_rev=0)
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.lock_rev, first.lock_rev)
        self.assertEqual(replay.checkpoint.heat_state.active_count, 4)

    def test_late_shard_retraction_recomputes_exact_remaining_state(self) -> None:
        recs_a = self._make_records("A", 3)
        recs_b = self._make_records("B", 4)
        ra = self.wal.commit_shard_batch("key-a", "shard-a", recs_a, expected_lock_rev=0)
        rb = self.wal.commit_shard_batch("key-b", "shard-b", recs_b, expected_lock_rev=ra.lock_rev)
        self.assertEqual(rb.checkpoint.heat_state.active_count, 7)

        retract = self.wal.retract_shard("key-b", reason="faulty_weigher", expected_lock_rev=rb.lock_rev)
        self.assertEqual(retract.remaining_shard_count, 1)
        self.assertEqual(retract.checkpoint.heat_state.active_count, 3)
        self.assertAlmostEqual(
            retract.checkpoint.heat_state.mean_heat,
            ra.checkpoint.heat_state.mean_heat,
            places=12,
        )
        self.assertEqual(retract.checkpoint.state_hash, ra.checkpoint.state_hash)

    def test_rule_rollback_isolates_newer_shards_and_restores_prior_rule(self) -> None:
        recs_v1 = self._make_records("V1", 3, rule_version="cal-2026.01")
        r1 = self.wal.commit_shard_batch("k-v1", "shard-v1", recs_v1, expected_lock_rev=0)

        spec_v2 = CoalScaleSpec(rule_version="cal-2026.02", scale_multiplier=1.10)
        rev_v2 = self.wal.register_rule_version(spec_v2, activate=True, expected_lock_rev=r1.lock_rev)
        recs_v2 = self._make_records("V2", 5, rule_version="cal-2026.02")
        r2 = self.wal.commit_shard_batch("k-v2", "shard-v2", recs_v2, expected_lock_rev=rev_v2)

        rb = self.wal.rollback_to_rule("cal-2026.01", expected_lock_rev=r2.lock_rev)
        self.assertEqual(rb.target_rule.rule_version, "cal-2026.01")
        self.assertEqual(rb.isolated_shard_count, 1)
        self.assertGreaterEqual(rb.isolated_ckpt_count, 1)
        self.assertEqual(rb.checkpoint.heat_state.active_count, 3)
        self.assertEqual(rb.checkpoint.state_hash, r1.checkpoint.state_hash)

    def test_committing_stale_rule_records_after_switch_raises_fence_error(self) -> None:
        spec_v2 = CoalScaleSpec(rule_version="cal-2026.02")
        rev_v2 = self.wal.register_rule_version(spec_v2, activate=True, expected_lock_rev=0)
        stale_recs = self._make_records("OLD", 2, rule_version="cal-2026.01")
        with self.assertRaises(StaleRuleFenceError):
            self.wal.commit_shard_batch("k-stale", "shard-stale", stale_recs, expected_lock_rev=rev_v2)

    def test_retract_missing_key_raises_not_found(self) -> None:
        with self.assertRaises(LedgerNotFoundError):
            self.wal.retract_shard("unknown-key", reason="missing", expected_lock_rev=0)
