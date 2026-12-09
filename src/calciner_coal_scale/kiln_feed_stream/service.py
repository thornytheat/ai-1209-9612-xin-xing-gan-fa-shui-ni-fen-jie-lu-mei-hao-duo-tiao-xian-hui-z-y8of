"""Service routines for multi-line kiln feed intake, causal cutoff, and batch slicing."""

import hashlib
from typing import Iterable, Mapping, Sequence

from .contracts import (
    FeedSliceBatch,
    KilnFeedSample,
    StreamValidationError,
)


class KilnFeedStreamService:
    """Ingests multi-kiln calciner measurements with causal window and padding guards."""

    def __init__(self, default_rule_version: str = "cal-2026.01") -> None:
        self.default_rule_version = default_rule_version

    def ingest_records(
        self,
        raw_records: Iterable[KilnFeedSample | Mapping[str, object]],
        window_cutoff_ts: int,
        shard_id: str = "shard-default",
        rule_version: str | None = None,
        canonical_sort: bool = True,
    ) -> FeedSliceBatch:
        """Normalize incoming records, reject future timestamps, and tag downtime padding."""
        if window_cutoff_ts < 0:
            raise StreamValidationError("window_cutoff_ts must be non-negative")
        if not shard_id.strip():
            raise StreamValidationError("shard_id must be non-empty")

        active_rule = rule_version or self.default_rule_version
        accepted: list[KilnFeedSample] = []
        seen_keys: set[tuple[str, int, int, str]] = set()
        dropped_future = 0
        masked_padding = 0
        total_seen = 0

        for raw in raw_records:
            total_seen += 1
            sample = (
                raw
                if isinstance(raw, KilnFeedSample)
                else KilnFeedSample.from_dict(raw, default_rule=active_rule)
            )
            if sample.sample_ts > window_cutoff_ts:
                dropped_future += 1
                continue

            norm_sample = sample
            if sample.rule_version != active_rule and not sample.rule_version:
                norm_sample = KilnFeedSample(
                    sample_id=sample.sample_id,
                    kiln_line_id=sample.kiln_line_id,
                    batch_seq=sample.batch_seq,
                    sample_ts=sample.sample_ts,
                    coal_flow_tph=sample.coal_flow_tph,
                    raw_meal_tph=sample.raw_meal_tph,
                    qnet_ar_kj_kg=sample.qnet_ar_kj_kg,
                    ash_pct=sample.ash_pct,
                    moisture_pct=sample.moisture_pct,
                    calciner_temp_c=sample.calciner_temp_c,
                    sample_weight=sample.sample_weight,
                    is_padding=sample.is_padding,
                    rule_version=active_rule,
                )

            key = norm_sample.canonical_key()
            if key in seen_keys:
                raise StreamValidationError(f"Duplicate canonical sample key detected: {key}")
            seen_keys.add(key)

            if norm_sample.has_stop_or_sentinel():
                masked_padding += 1
            accepted.append(norm_sample)

        if canonical_sort:
            accepted.sort(key=lambda item: item.canonical_key())

        return FeedSliceBatch(
            shard_id=shard_id,
            window_cutoff_ts=window_cutoff_ts,
            rule_version=active_rule,
            samples=tuple(accepted),
            dropped_future_count=dropped_future,
            masked_padding_count=masked_padding,
            total_ingested_count=total_seen,
        )

    def slice_micro_batches(
        self,
        samples: Sequence[KilnFeedSample],
        batch_size: int,
    ) -> list[tuple[KilnFeedSample, ...]]:
        """Split a sequence of samples into deterministic micro-batches."""
        if batch_size <= 0:
            raise StreamValidationError("batch_size must be strictly positive")
        return [tuple(samples[idx : idx + batch_size]) for idx in range(0, len(samples), batch_size)]

    def split_by_kiln_line(
        self,
        samples: Sequence[KilnFeedSample],
    ) -> dict[str, tuple[KilnFeedSample, ...]]:
        """Partition samples by kiln line ID while preserving canonical order per line."""
        buckets: dict[str, list[KilnFeedSample]] = {}
        for item in samples:
            buckets.setdefault(item.kiln_line_id, []).append(item)
        return {
            line_id: tuple(sorted(items, key=lambda s: s.canonical_key()))
            for line_id, items in sorted(buckets.items())
        }

    def split_into_shards(
        self,
        samples: Sequence[KilnFeedSample],
        shard_count: int,
    ) -> list[tuple[KilnFeedSample, ...]]:
        """Assign samples to shards deterministically by hash of canonical sample_id."""
        if shard_count <= 0:
            raise StreamValidationError("shard_count must be strictly positive")
        shards: list[list[KilnFeedSample]] = [[] for _ in range(shard_count)]
        for item in samples:
            digest = hashlib.blake2b(item.sample_id.encode("utf-8"), digest_size=4).digest()
            bucket_idx = int.from_bytes(digest, "big") % shard_count
            shards[bucket_idx].append(item)
        return [tuple(shard) for shard in shards if shard]

    def generate_plant_samples(
        self,
        num_lines: int = 3,
        samples_per_line: int = 12,
        base_ts: int = 1_760_000_000,
        rule_version: str = "cal-2026.01",
        include_padding: bool = True,
        include_future: bool = False,
        heat_offset_qnet: float = 0.0,
    ) -> tuple[list[KilnFeedSample], int]:
        """Generate reproducible multi-kiln calciner feed data for verification and benchmarks."""
        if num_lines <= 0 or samples_per_line <= 0:
            raise StreamValidationError("num_lines and samples_per_line must be positive")
        cutoff_ts = base_ts + samples_per_line * 60
        out: list[KilnFeedSample] = []

        for line_idx in range(1, num_lines + 1):
            line_id = f"K{line_idx}"
            for tick in range(samples_per_line):
                phase = ((line_idx * 17 + tick * 13) % 29) / 29.0
                coal_flow = 14.2 + 0.35 * line_idx + 1.1 * (phase - 0.5)
                raw_meal = 225.0 + 6.0 * line_idx + 4.5 * (0.5 - phase)
                qnet = (22400.0 + heat_offset_qnet) + 180.0 * (phase - 0.5)
                ash = 18.5 + 2.4 * phase
                moisture = 5.2 + 1.1 * (1.0 - phase)
                temp = 876.0 + 4.0 * line_idx + 9.0 * (phase - 0.5)
                sample_ts = base_ts + tick * 60
                is_pad = include_padding and (tick % 7 == 6)
                out.append(
                    KilnFeedSample(
                        sample_id=f"{line_id}-B{tick:04d}",
                        kiln_line_id=line_id,
                        batch_seq=tick,
                        sample_ts=sample_ts,
                        coal_flow_tph=0.0 if is_pad else round(coal_flow, 6),
                        raw_meal_tph=raw_meal,
                        qnet_ar_kj_kg=qnet,
                        ash_pct=ash,
                        moisture_pct=moisture,
                        calciner_temp_c=temp,
                        sample_weight=0.0 if is_pad else (1.0 + 0.25 * (line_idx % 3)),
                        is_padding=is_pad,
                        rule_version=rule_version,
                    )
                )

            if include_future:
                out.append(
                    KilnFeedSample(
                        sample_id=f"{line_id}-FUTURE",
                        kiln_line_id=line_id,
                        batch_seq=samples_per_line + 1,
                        sample_ts=cutoff_ts + 300,
                        coal_flow_tph=39.0,
                        raw_meal_tph=210.0,
                        qnet_ar_kj_kg=29500.0,
                        ash_pct=12.0,
                        moisture_pct=2.0,
                        calciner_temp_c=965.0,
                        sample_weight=2.5,
                        is_padding=False,
                        rule_version=rule_version,
                    )
                )

        return out, cutoff_ts
