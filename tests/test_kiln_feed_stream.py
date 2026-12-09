"""Unit tests for kiln_feed_stream intake, causal cutoff, and batch slicing."""

import unittest

from calciner_coal_scale.kiln_feed_stream import (
    KilnFeedSample,
    KilnFeedStreamService,
    StreamValidationError,
    is_sentinel_reading,
)


class TestKilnFeedStream(unittest.TestCase):
    """Tests multi-kiln ingestion, causal window cutoff, padding detection, and sharding."""

    def setUp(self) -> None:
        self.svc = KilnFeedStreamService(default_rule_version="cal-2026.01")

    def test_causal_cutoff_drops_future_samples(self) -> None:
        cutoff = 1_760_000_600
        rows = [
            KilnFeedSample("S1", "K1", 1, cutoff - 60, 14.0, 220.0, 22600.0, 18.0, 5.0, 880.0),
            KilnFeedSample("S2", "K1", 2, cutoff, 14.2, 221.0, 22650.0, 18.2, 5.1, 882.0),
            KilnFeedSample("S3", "K1", 3, cutoff + 1, 35.0, 220.0, 29000.0, 10.0, 2.0, 950.0),
        ]
        batch = self.svc.ingest_records(rows, window_cutoff_ts=cutoff, shard_id="k1-win")
        self.assertEqual(len(batch.samples), 2)
        self.assertEqual(batch.dropped_future_count, 1)
        self.assertEqual([s.sample_id for s in batch.samples], ["S1", "S2"])

    def test_sentinel_and_downtime_padding_detection(self) -> None:
        cutoff = 1_760_000_600
        rows = [
            {"sample_id": "A1", "kiln_line_id": "K1", "batch_seq": 1, "sample_ts": cutoff - 10,
             "coal_flow_tph": 14.5, "raw_meal_tph": 225.0, "qnet_ar_kj_kg": 22500.0,
             "ash_pct": 18.0, "moisture_pct": 5.0, "calciner_temp_c": 880.0},
            {"sample_id": "A2", "kiln_line_id": "K1", "batch_seq": 2, "sample_ts": cutoff - 5,
             "coal_flow_tph": -9999.0, "raw_meal_tph": 225.0, "qnet_ar_kj_kg": 22500.0,
             "ash_pct": 18.0, "moisture_pct": 5.0, "calciner_temp_c": 880.0},
            {"sample_id": "A3", "kiln_line_id": "K2", "batch_seq": 1, "sample_ts": cutoff - 5,
             "coal_flow_tph": 0.0, "raw_meal_tph": 0.0, "qnet_ar_kj_kg": 0.0,
             "is_padding": True, "sample_weight": 0.0},
        ]
        batch = self.svc.ingest_records(rows, window_cutoff_ts=cutoff)
        self.assertEqual(batch.masked_padding_count, 2)
        self.assertEqual(batch.active_count(), 1)
        self.assertTrue(is_sentinel_reading(-9999.0))

    def test_canonical_sorting_order_is_deterministic(self) -> None:
        cutoff = 1_760_000_500
        rows = [
            KilnFeedSample("S-B", "K2", 2, cutoff - 10, 14.0, 220.0, 22600.0, 18.0, 5.0, 880.0),
            KilnFeedSample("S-A", "K1", 1, cutoff - 20, 14.0, 220.0, 22600.0, 18.0, 5.0, 880.0),
            KilnFeedSample("S-C", "K1", 2, cutoff - 15, 14.0, 220.0, 22600.0, 18.0, 5.0, 880.0),
        ]
        batch = self.svc.ingest_records(rows, window_cutoff_ts=cutoff, canonical_sort=True)
        self.assertEqual([s.sample_id for s in batch.samples], ["S-A", "S-C", "S-B"])

    def test_duplicate_canonical_key_raises(self) -> None:
        cutoff = 1_760_000_500
        s = KilnFeedSample("DUP", "K1", 1, cutoff - 10, 14.0, 220.0, 22600.0, 18.0, 5.0, 880.0)
        with self.assertRaises(StreamValidationError):
            self.svc.ingest_records([s, s], window_cutoff_ts=cutoff)

    def test_micro_batch_and_kiln_line_slicing(self) -> None:
        samples, cutoff = self.svc.generate_plant_samples(num_lines=3, samples_per_line=5, include_padding=False)
        batch = self.svc.ingest_records(samples, window_cutoff_ts=cutoff)
        slices = self.svc.slice_micro_batches(batch.samples, batch_size=4)
        self.assertEqual([len(c) for c in slices], [4, 4, 4, 3])
        by_line = self.svc.split_by_kiln_line(batch.samples)
        self.assertEqual(sorted(by_line.keys()), ["K1", "K2", "K3"])
        self.assertEqual(len(by_line["K1"]), 5)

    def test_hash_sharding_preserves_all_samples(self) -> None:
        samples, cutoff = self.svc.generate_plant_samples(num_lines=2, samples_per_line=9, include_padding=True)
        shards = self.svc.split_into_shards(samples, shard_count=3)
        flattened = [item for shard in shards for item in shard]
        self.assertEqual(len(flattened), len(samples))
        self.assertEqual({s.sample_id for s in flattened}, {s.sample_id for s in samples})
        with self.assertRaises(StreamValidationError):
            self.svc.split_into_shards(samples, shard_count=0)
