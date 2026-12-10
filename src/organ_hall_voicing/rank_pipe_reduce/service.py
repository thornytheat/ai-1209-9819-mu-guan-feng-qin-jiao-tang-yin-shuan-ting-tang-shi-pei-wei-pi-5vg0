"""Compensated (hi, lo) pair reduction and canonical stop-rank shard merging."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from typing import Iterable, Sequence

from organ_hall_voicing.reverb_stop_norm.contracts import NormalizedStopFeature
from .contracts import (
    CompensatedPair,
    HallAggregateState,
    ZoneShardSummary,
)


def two_sum(a: float, b: float) -> tuple[float, float]:
    """Error-free transformation returning (rounded_sum, exact_rounding_error)."""
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    return s, err


def add_scalar(pair: CompensatedPair, value: float) -> CompensatedPair:
    """Fold a finite scalar into a compensated (hi, lo) pair without losing tail bits."""
    if not math.isfinite(value):
        raise ValueError("Cannot accumulate non-finite scalar into CompensatedPair")
    s, err = two_sum(pair.hi, value)
    lo_sum = pair.lo + err
    hi_out, lo_out = two_sum(s, lo_sum)
    return CompensatedPair(hi=hi_out, lo=lo_out)


def merge_pairs(left: CompensatedPair, right: CompensatedPair) -> CompensatedPair:
    """Merge two compensated (hi, lo) pairs preserving extended double-component precision."""
    s, err_hi = two_sum(left.hi, right.hi)
    t, err_lo = two_sum(left.lo, right.lo)
    c = err_hi + t
    hi_mid, lo_mid = two_sum(s, c)
    lo_combined = lo_mid + err_lo
    hi_out, lo_out = two_sum(hi_mid, lo_combined)
    return CompensatedPair(hi=hi_out, lo=lo_out)


def sub_pairs(left: CompensatedPair, right: CompensatedPair) -> CompensatedPair:
    """Subtract right compensated pair from left with exact zero cancellation."""
    if left.hi == right.hi and left.lo == right.lo:
        return CompensatedPair(hi=0.0, lo=0.0)
    diff = merge_pairs(left, right.negated())
    if abs(diff.hi) < 1e-15 and abs(diff.lo) < 1e-15:
        return CompensatedPair(hi=0.0, lo=0.0)
    return diff


def _feature_digest(ordered_features: Sequence[NormalizedStopFeature]) -> str:
    """Compute a deterministic digest of canonically ordered stop features."""
    hasher = hashlib.sha256()
    for feat in ordered_features:
        token = (
            f"{feat.zone_id}|{feat.division}|{feat.stop_id}|{feat.survey_ts}|"
            f"{feat.acoustic_fit_score:.12f}"
        )
        hasher.update(token.encode("utf-8"))
    return hasher.hexdigest()[:16]


def reduce_stop_features(
    features: Iterable[NormalizedStopFeature],
    shard_id: str,
    zone_id: str,
    policy_version: int = 1,
) -> ZoneShardSummary:
    """Reduce normalized stop features in canonical stop-rank order into a shard summary."""
    ordered = sorted(features, key=lambda item: item.canonical_key())
    score_pair = CompensatedPair()
    weight_pair = CompensatedPair()
    rt60_z_pair = CompensatedPair()
    max_abs_rt60_z = 0.0

    for feat in ordered:
        score_pair = add_scalar(score_pair, feat.acoustic_fit_score)
        weight_pair = add_scalar(weight_pair, feat.resonance_weight)
        rt60_z_pair = add_scalar(rt60_z_pair, feat.rt60_z)
        abs_z = abs(feat.rt60_z)
        if abs_z > max_abs_rt60_z:
            max_abs_rt60_z = abs_z

    return ZoneShardSummary(
        shard_id=shard_id,
        zone_id=zone_id,
        policy_version=policy_version,
        stop_count=len(ordered),
        score_pair=score_pair,
        weight_pair=weight_pair,
        rt60_z_pair=rt60_z_pair,
        max_abs_rt60_z=max_abs_rt60_z,
        canonical_digest=_feature_digest(ordered),
    )


def build_zone_summaries(
    features: Iterable[NormalizedStopFeature],
    policy_version: int = 1,
    shard_prefix: str = "zone",
) -> tuple[ZoneShardSummary, ...]:
    """Partition normalized features by acoustic zone and build deterministic summaries."""
    grouped: dict[str, list[NormalizedStopFeature]] = defaultdict(list)
    for feat in features:
        grouped[feat.zone_id].append(feat)

    summaries: list[ZoneShardSummary] = []
    for zone_id in sorted(grouped.keys()):
        shard_id = f"{shard_prefix}:{zone_id}"
        summaries.append(
            reduce_stop_features(
                features=grouped[zone_id],
                shard_id=shard_id,
                zone_id=zone_id,
                policy_version=policy_version,
            )
        )
    return tuple(summaries)


def merge_zone_summaries(
    summaries: Iterable[ZoneShardSummary],
    hall_id: str,
    policy_version: int = 1,
    attenuation_by_shard: dict[str, float] | None = None,
) -> HallAggregateState:
    """Merge zone shard summaries in canonical (zone_id, shard_id) order.

    Optional attenuation weights scale shard score/weight contributions while
    skipping zero-weight or empty shards completely.
    """
    ordered = sorted(summaries, key=lambda s: (s.zone_id, s.shard_id, s.canonical_digest))
    score_pair = CompensatedPair()
    weight_pair = CompensatedPair()
    rt60_z_pair = CompensatedPair()
    active_stops = 0
    included_ids: list[str] = []

    for shard in ordered:
        if shard.stop_count <= 0:
            continue
        factor = 1.0
        if attenuation_by_shard is not None:
            factor = float(attenuation_by_shard.get(shard.shard_id, 1.0))
        if factor <= 0.0:
            continue
        if factor == 1.0:
            scaled_score = shard.score_pair
            scaled_weight = shard.weight_pair
            scaled_rt60 = shard.rt60_z_pair
        else:
            scaled_score = CompensatedPair(
                hi=shard.score_pair.hi * factor,
                lo=shard.score_pair.lo * factor,
            )
            scaled_weight = CompensatedPair(
                hi=shard.weight_pair.hi * factor,
                lo=shard.weight_pair.lo * factor,
            )
            scaled_rt60 = CompensatedPair(
                hi=shard.rt60_z_pair.hi * factor,
                lo=shard.rt60_z_pair.lo * factor,
            )
        score_pair = merge_pairs(score_pair, scaled_score)
        weight_pair = merge_pairs(weight_pair, scaled_weight)
        rt60_z_pair = merge_pairs(rt60_z_pair, scaled_rt60)
        active_stops += shard.stop_count
        included_ids.append(shard.shard_id)

    return HallAggregateState(
        hall_id=hall_id,
        policy_version=policy_version,
        active_stop_count=active_stops,
        shard_count=len(included_ids),
        score_pair=score_pair,
        weight_pair=weight_pair,
        rt60_z_pair=rt60_z_pair,
        included_shard_ids=tuple(included_ids),
    )


def retract_zone_summary(
    state: HallAggregateState,
    retracted_shard: ZoneShardSummary,
    attenuation_factor: float = 1.0,
) -> HallAggregateState:
    """Subtract a previously merged zone shard with exact compensated cancellation."""
    if retracted_shard.stop_count <= 0 or attenuation_factor <= 0.0:
        return state
    if retracted_shard.shard_id not in state.included_shard_ids:
        return state

    if attenuation_factor == 1.0:
        delta_score = retracted_shard.score_pair
        delta_weight = retracted_shard.weight_pair
        delta_rt60 = retracted_shard.rt60_z_pair
    else:
        delta_score = CompensatedPair(
            hi=retracted_shard.score_pair.hi * attenuation_factor,
            lo=retracted_shard.score_pair.lo * attenuation_factor,
        )
        delta_weight = CompensatedPair(
            hi=retracted_shard.weight_pair.hi * attenuation_factor,
            lo=retracted_shard.weight_pair.lo * attenuation_factor,
        )
        delta_rt60 = CompensatedPair(
            hi=retracted_shard.rt60_z_pair.hi * attenuation_factor,
            lo=retracted_shard.rt60_z_pair.lo * attenuation_factor,
        )

    new_score = sub_pairs(state.score_pair, delta_score)
    new_weight = sub_pairs(state.weight_pair, delta_weight)
    new_rt60 = sub_pairs(state.rt60_z_pair, delta_rt60)
    remaining_stops = max(0, state.active_stop_count - retracted_shard.stop_count)
    remaining_ids = tuple(
        sid for sid in state.included_shard_ids if sid != retracted_shard.shard_id
    )
    if remaining_stops == 0:
        new_score = CompensatedPair(0.0, 0.0)
        new_weight = CompensatedPair(0.0, 0.0)
        new_rt60 = CompensatedPair(0.0, 0.0)

    return HallAggregateState(
        hall_id=state.hall_id,
        policy_version=state.policy_version,
        active_stop_count=remaining_stops,
        shard_count=len(remaining_ids),
        score_pair=new_score,
        weight_pair=new_weight,
        rt60_z_pair=new_rt60,
        included_shard_ids=remaining_ids,
    )
