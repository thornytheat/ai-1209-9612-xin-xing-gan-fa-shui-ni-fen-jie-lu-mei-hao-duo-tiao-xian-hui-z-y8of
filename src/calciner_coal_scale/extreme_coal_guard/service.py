"""Deterministic extreme coal-quality guard with adjacent-line arbitration and audit evidence.

The service is a pure, order-independent function over the canonical record multiset of an
evaluation window.  It coordinates three protections requested by the operations review:

1. **Empty-bucket isolation** - contiguous batches of zero/sentinel slots (flagged padding or
   unflagged trickle readings after a kiln stop) are quarantined as one burst.
2. **Extreme coal-quality protection** - robust z-scores against each line's own profile and the
   cross-line consensus plus exponent-scale hard guards select isolate vs downweight actions.
3. **Real inferior-coal transition preservation** - sustained adverse quality runs that are
   corroborated by adjacent kiln lines are accepted at full weight and recorded as regime
   transitions, so genuine coal cut-ins are never purged as peaks.

Every adjudication is deterministic and carries an evidence item; the report fingerprint binds
decisions and final weights so the WAL ledger reconciliation can verify identical outputs across
any shard split, shuffle, retraction, or rule rollback.
"""

import bisect
import hashlib
import math
from statistics import median
from typing import Any, Sequence

from calciner_coal_scale.clinker_pad_mask.contracts import ScaledClinkerRecord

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
    ExtremeCoalGuardPolicy,
    GuardEvidenceItem,
    GuardRuleMismatchError,
    LineGuardProfile,
    RegimeTransition,
)


def _robust_sigma(values: Sequence[float], floor: float, relative_floor: float = 0.0) -> tuple[float, float]:
    """Return ``(median, robust_sigma)`` using MAD with absolute and relative denominator floors.

    The relative floor prevents small-sample lines with near-identical readings (MAD == 0) from
    producing inflated z-scores for mild monotonic variation.
    """
    if not values:
        return 0.0, floor
    center = median(values)
    mad = median([abs(value - center) for value in values])
    sigma = max(1.4826 * float(mad), floor, relative_floor * abs(float(center)))
    return float(center), float(sigma)


class ExtremeCoalGuardService:
    """Adjudicates extreme coal samples across kiln lines and emits immutable audit evidence."""

    def __init__(self, policy: ExtremeCoalGuardPolicy | None = None) -> None:
        self._policy = policy or ExtremeCoalGuardPolicy()
        self._policy.validate()

    @property
    def policy(self) -> ExtremeCoalGuardPolicy:
        """Return the active adjudication policy."""
        return self._policy

    @staticmethod
    def compute_fingerprint(
        rule_version: str,
        ordered: Sequence[ScaledClinkerRecord],
        decisions: dict[str, tuple[str, float]],
    ) -> str:
        """Hash canonical keys, decisions, and final weights for ledger reconciliation."""
        payload = [rule_version]
        for rec in ordered:
            label, final_weight = decisions[rec.sample_id]
            payload.append(
                f"{rec.canonical_key()}|{label}|{format(float(final_weight), '.17g')}"
            )
        digest = hashlib.sha256("\n".join(payload).encode("utf-8")).hexdigest()
        return digest[:16]

    def arbitrate(
        self,
        records: Sequence[ScaledClinkerRecord],
        rule_version: str | None = None,
    ) -> CoalGuardReport:
        """Adjudicate a full canonical window and return gated records plus audit evidence."""
        policy = self._policy
        ordered = sorted(records, key=lambda rec: rec.canonical_key())
        target_rule = rule_version or (ordered[0].rule_version if ordered else "cal-2026.01")
        for rec in ordered:
            if rec.rule_version != target_rule:
                raise GuardRuleMismatchError(
                    f"Record {rec.sample_id} carries rule '{rec.rule_version}' "
                    f"while guard target is '{target_rule}'"
                )

        line_seq: dict[str, list[ScaledClinkerRecord]] = {}
        for rec in ordered:
            line_seq.setdefault(rec.kiln_line_id, []).append(rec)
        line_ids = sorted(line_seq)

        profiles: dict[str, LineGuardProfile] = {}
        for line_id in line_ids:
            active = [
                rec
                for rec in line_seq[line_id]
                if not rec.masked
                and rec.effective_weight > 0.0
                and math.isfinite(rec.heat_rate_kcal_per_kg)
            ]
            if active:
                center, sigma = _robust_sigma(
                    [rec.heat_rate_kcal_per_kg for rec in active],
                    policy.min_robust_sigma,
                    policy.relative_robust_sigma_floor,
                )
                q_med = float(median([rec.features[0] for rec in active]))
                ash_med = float(median([rec.features[3] for rec in active]))
                active_count = len(active)
            else:
                center, sigma, q_med, ash_med, active_count = (
                    0.0,
                    policy.min_robust_sigma,
                    0.0,
                    0.0,
                    0,
                )
            profiles[line_id] = LineGuardProfile(
                kiln_line_id=line_id,
                active_count=active_count,
                center_heat_kcal_per_kg=center,
                robust_sigma_heat=sigma,
                median_qnet_log_dev=q_med,
                median_ash_moist_index=ash_med,
            )

        profiled = [profile for profile in profiles.values() if profile.active_count > 0]
        ref_center = float(median([p.center_heat_kcal_per_kg for p in profiled])) if profiled else 0.0
        ref_sigma = (
            max(float(median([p.robust_sigma_heat for p in profiled])), policy.min_robust_sigma)
            if profiled
            else policy.min_robust_sigma
        )

        def z_line(rec: ScaledClinkerRecord) -> float:
            profile = profiles[rec.kiln_line_id]
            if profile.active_count == 0 or profile.robust_sigma_heat <= 0.0:
                return 0.0
            return abs(rec.heat_rate_kcal_per_kg - profile.center_heat_kcal_per_kg) / (
                profile.robust_sigma_heat
            )

        def z_cross(rec: ScaledClinkerRecord) -> float:
            if ref_sigma <= 0.0:
                return 0.0
            return abs(rec.heat_rate_kcal_per_kg - ref_center) / ref_sigma

        def is_zero_slot(rec: ScaledClinkerRecord) -> bool:
            return rec.masked or rec.effective_weight <= 0.0 or not math.isfinite(
                rec.heat_rate_kcal_per_kg
            )

        def is_inferior_quality(rec: ScaledClinkerRecord) -> bool:
            return rec.features[0] <= -policy.quality_qnet_shift_log or (
                rec.features[3] >= policy.quality_ash_moist_index
            )

        def is_hard_quality_extreme(rec: ScaledClinkerRecord) -> bool:
            """True when coal quality crosses the configured hard ash/moisture/calorific limits."""
            return rec.features[0] <= -policy.quality_hard_qnet_log or (
                rec.features[3] >= policy.hard_ash_moist_index_threshold()
            )

        # --- 1. Empty-bucket / downtime batch burst detection (canonical per-line runs) ----
        burst_of: dict[str, str] = {}
        for line_id in line_ids:
            seq = line_seq[line_id]
            profile = profiles[line_id]

            def is_burst_slot(rec: ScaledClinkerRecord) -> bool:
                if is_zero_slot(rec):
                    return True
                return (
                    profile.center_heat_kcal_per_kg > 0.0
                    and rec.heat_rate_kcal_per_kg
                    <= policy.empty_bucket_heat_ratio * profile.center_heat_kcal_per_kg
                )

            start = 0
            while start < len(seq):
                if not is_burst_slot(seq[start]):
                    start += 1
                    continue
                end = start
                while end < len(seq) and is_burst_slot(seq[end]):
                    end += 1
                run = seq[start:end]
                if len(run) >= policy.empty_bucket_min_run:
                    burst_id = f"EB-{line_id}-{run[0].sample_id}"
                    for rec in run:
                        burst_of[rec.sample_id] = burst_id
                start = end

        # --- 2. Sustained inferior-coal quality transition runs ---------------------------
        raw_runs: list[dict[str, Any]] = []
        transition_members: dict[str, str] = {}
        for line_id in line_ids:
            seq = line_seq[line_id]
            start = 0
            while start < len(seq):
                rec0 = seq[start]
                if rec0.sample_id in burst_of or is_zero_slot(rec0):
                    start += 1
                    continue
                shifted = is_inferior_quality(rec0) or (
                    z_line(rec0) >= policy.transition_z_threshold
                )
                if not shifted:
                    start += 1
                    continue
                end = start
                members: list[ScaledClinkerRecord] = []
                while end < len(seq):
                    rec = seq[end]
                    if rec.sample_id in burst_of or is_zero_slot(rec):
                        break
                    member_shifted = is_inferior_quality(rec) or (
                        z_line(rec) >= policy.transition_z_threshold
                    )
                    if not member_shifted:
                        break
                    members.append(rec)
                    end += 1
                if len(members) >= policy.transition_min_run:
                    transition_id = f"TR-{line_id}-{members[0].sample_id}"
                    for member in members:
                        transition_members[member.sample_id] = transition_id
                    raw_runs.append(
                        {
                            "transition_id": transition_id,
                            "kiln_line_id": line_id,
                            "members": members,
                            "start_ts": members[0].sample_ts,
                            "end_ts": members[-1].sample_ts,
                        }
                    )
                start = end

        # Time-sorted neighbor indexes for O(log N) window probes.
        ts_index: dict[str, tuple[list[int], list[ScaledClinkerRecord]]] = {}
        for line_id in line_ids:
            pairs = sorted(
                ((rec.sample_ts, rec) for rec in line_seq[line_id]),
                key=lambda pair: (pair[0], pair[1].canonical_key()),
            )
            ts_index[line_id] = ([ts for ts, _ in pairs], [rec for _, rec in pairs])

        def neighbor_window(line_id: str, t0: int, t1: int) -> list[ScaledClinkerRecord]:
            ts_list, recs = ts_index[line_id]
            lo = bisect.bisect_left(ts_list, t0 - policy.corroboration_tolerance_ts)
            hi = bisect.bisect_right(ts_list, t1 + policy.corroboration_tolerance_ts)
            return recs[lo:hi]

        def corroborating_lines_for_run(run: dict[str, Any]) -> tuple[str, ...]:
            if not policy.enable_cross_line:
                return ()
            line_id = run["kiln_line_id"]
            t0 = int(run["start_ts"])
            t1 = int(run["end_ts"])
            found: set[str] = set()
            for other in line_ids:
                if other == line_id:
                    continue
                hits = 0
                for rec in neighbor_window(other, t0, t1):
                    if rec.sample_id in burst_of:
                        continue
                    if is_inferior_quality(rec) or rec.sample_id in transition_members:
                        hits += 1
                if hits >= policy.neighbor_shift_min_samples:
                    found.add(other)
            return tuple(sorted(found))

        transitions_by_id: dict[str, RegimeTransition] = {}
        for run in raw_runs:
            corr = corroborating_lines_for_run(run)
            corroborated = len(corr) >= policy.corroborate_min_lines
            members = run["members"]
            q_mean = float(median([rec.features[0] for rec in members]))
            ash_mean = float(median([rec.features[3] for rec in members]))
            if q_mean <= -policy.quality_qnet_shift_log or ash_mean >= policy.quality_ash_moist_index:
                direction = "inferior_coal"
            else:
                direction = "thermal_level_shift"
            decision = DECISION_ACCEPT_TRANSITION if corroborated else DECISION_DOWNWEIGHT
            factor = 1.0 if corroborated else policy.uncorroborated_transition_factor
            transition = RegimeTransition(
                transition_id=run["transition_id"],
                kiln_line_id=run["kiln_line_id"],
                direction=direction,
                start_ts=int(run["start_ts"]),
                end_ts=int(run["end_ts"]),
                sample_ids=tuple(rec.sample_id for rec in members),
                run_length=len(members),
                corroborated=corroborated,
                corroborating_lines=corr,
                mean_qnet_log_dev=q_mean,
                mean_ash_moist_index=ash_mean,
                applied_factor=factor,
                decision=decision,
            )
            transitions_by_id[transition.transition_id] = transition

        def neighbor_anomaly_lines(rec: ScaledClinkerRecord) -> tuple[str, ...]:
            if not policy.enable_cross_line:
                return ()
            found: set[str] = set()
            for other in line_ids:
                if other == rec.kiln_line_id:
                    continue
                for neighbor in neighbor_window(other, rec.sample_ts, rec.sample_ts):
                    if neighbor.sample_id in burst_of:
                        continue
                    if is_inferior_quality(neighbor):
                        found.add(other)
                        break
                    profile = profiles[other]
                    if profile.active_count > 0 and profile.robust_sigma_heat > 0.0:
                        z_neighbor = abs(
                            neighbor.heat_rate_kcal_per_kg - profile.center_heat_kcal_per_kg
                        ) / profile.robust_sigma_heat
                        if z_neighbor >= policy.spike_z_threshold:
                            found.add(other)
                            break
            return tuple(sorted(found))

        # --- 3. Per-record adjudication, gated materialization, and evidence ---------------
        gated: list[ScaledClinkerRecord] = []
        evidence: list[GuardEvidenceItem] = []
        counts: dict[str, int] = {
            DECISION_NORMAL: 0,
            DECISION_ALREADY_MASKED: 0,
            DECISION_DOWNWEIGHT: 0,
            DECISION_ISOLATE: 0,
            DECISION_ACCEPT_TRANSITION: 0,
            DECISION_EMPTY_BUCKET_ISOLATED: 0,
        }
        decisions: dict[str, tuple[str, float]] = {}

        for rec in ordered:
            sid = rec.sample_id
            z_l = z_line(rec)
            z_c = z_cross(rec)
            final_weight = rec.effective_weight
            label = DECISION_NORMAL
            factor = 1.0
            reason = ""
            transition_id = transition_members.get(sid, "")
            neighbor_lines: tuple[str, ...] = ()
            neighbor_corroborated = False

            if sid in burst_of:
                label = DECISION_EMPTY_BUCKET_ISOLATED
                factor = 0.0
                final_weight = 0.0
                reason = REASON_EMPTY_BUCKET_BURST
            elif transition_id and transition_id in transitions_by_id:
                transition = transitions_by_id[transition_id]
                neighbor_lines = transition.corroborating_lines
                neighbor_corroborated = transition.corroborated
                if transition.corroborated:
                    label = DECISION_ACCEPT_TRANSITION
                    factor = 1.0
                    reason = REASON_TRANSITION_CORROBORATED
                else:
                    label = DECISION_DOWNWEIGHT
                    factor = transition.applied_factor
                    final_weight = rec.effective_weight * factor
                    reason = REASON_TRANSITION_LOCAL
            else:
                is_active = (
                    not rec.masked
                    and rec.effective_weight > 0.0
                    and math.isfinite(rec.heat_rate_kcal_per_kg)
                )
                extreme_exp = abs(rec.exp2) > policy.isolate_extreme_exp2
                hard_quality = is_hard_quality_extreme(rec)
                candidate = is_active and (
                    z_l > policy.spike_z_threshold
                    or z_c > policy.spike_z_threshold
                    or extreme_exp
                    or hard_quality
                )
                if candidate:
                    severe = (
                        z_l >= policy.isolate_z_threshold
                        or z_c >= policy.isolate_z_threshold
                        or extreme_exp
                        or hard_quality
                    )
                    neighbor_lines = neighbor_anomaly_lines(rec)
                    neighbor_corroborated = bool(neighbor_lines)
                    if severe and not neighbor_lines:
                        label = DECISION_ISOLATE
                        factor = 0.0
                        final_weight = 0.0
                        if extreme_exp and z_l < policy.isolate_z_threshold and z_c < policy.isolate_z_threshold and not hard_quality:
                            reason = REASON_EXTREME_SCALE_ISOLATED
                        else:
                            reason = REASON_LOCAL_EXTREME_SPIKE
                    else:
                        z_used = max(z_l, z_c, policy.spike_z_threshold)
                        factor = max(
                            policy.downweight_floor,
                            policy.spike_z_threshold / z_used,
                        )
                        factor = min(1.0, factor)
                        label = DECISION_DOWNWEIGHT
                        final_weight = rec.effective_weight * factor
                        reason = (
                            REASON_SPIKE_CROSS_LINE
                            if neighbor_lines
                            else REASON_SPIKE_DOWNWEIGHT
                        )
                elif rec.masked or rec.effective_weight <= 0.0 or not math.isfinite(
                    rec.heat_rate_kcal_per_kg
                ):
                    label = DECISION_ALREADY_MASKED
                    final_weight = rec.effective_weight

            counts[label] += 1
            decisions[sid] = (label, final_weight)

            if label == DECISION_NORMAL or label == DECISION_ALREADY_MASKED:
                gated.append(rec)
                continue

            if label in (DECISION_ISOLATE, DECISION_EMPTY_BUCKET_ISOLATED):
                gated_rec = ScaledClinkerRecord(
                    sample_id=rec.sample_id,
                    kiln_line_id=rec.kiln_line_id,
                    batch_seq=rec.batch_seq,
                    sample_ts=rec.sample_ts,
                    rule_version=rec.rule_version,
                    effective_weight=0.0,
                    masked=True,
                    mask_reason=reason,
                    heat_rate_kcal_per_kg=rec.heat_rate_kcal_per_kg,
                    mantissa=rec.mantissa,
                    exp2=rec.exp2,
                    features=rec.features,
                    target_residual=rec.target_residual,
                )
            else:
                gated_rec = ScaledClinkerRecord(
                    sample_id=rec.sample_id,
                    kiln_line_id=rec.kiln_line_id,
                    batch_seq=rec.batch_seq,
                    sample_ts=rec.sample_ts,
                    rule_version=rec.rule_version,
                    effective_weight=final_weight,
                    masked=False,
                    mask_reason=reason,
                    heat_rate_kcal_per_kg=rec.heat_rate_kcal_per_kg,
                    mantissa=rec.mantissa,
                    exp2=rec.exp2,
                    features=rec.features,
                    target_residual=rec.target_residual,
                )
            gated.append(gated_rec)

            evidence.append(
                GuardEvidenceItem(
                    sample_id=rec.sample_id,
                    kiln_line_id=rec.kiln_line_id,
                    batch_seq=rec.batch_seq,
                    sample_ts=rec.sample_ts,
                    decision=label,
                    reason=reason,
                    original_weight=float(rec.effective_weight),
                    final_weight=float(final_weight),
                    factor=float(factor),
                    line_robust_z=float(z_l),
                    cross_line_robust_z=float(z_c),
                    neighbor_corroborated=neighbor_corroborated,
                    transition_id=transition_id,
                    upstream_mask_reason=rec.mask_reason if rec.masked else "",
                    neighbor_lines=neighbor_lines,
                )
            )

        fingerprint = self.compute_fingerprint(target_rule, ordered, decisions)
        return CoalGuardReport(
            rule_version=target_rule,
            input_count=len(ordered),
            gated_records=tuple(gated),
            decision_counts=counts,
            evidence=tuple(evidence),
            transitions=tuple(transitions_by_id[run["transition_id"]] for run in raw_runs),
            line_profiles=tuple(profiles[line_id] for line_id in line_ids),
            fingerprint=fingerprint,
        )
