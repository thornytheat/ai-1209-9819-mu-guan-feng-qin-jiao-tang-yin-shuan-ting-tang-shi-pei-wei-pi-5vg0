"""Outlier hall-shard attenuation, quarantine arbitration, and stable softmax."""

from __future__ import annotations

import math
from statistics import median
from typing import Mapping, Sequence

from organ_hall_voicing.rank_pipe_reduce.contracts import ZoneShardSummary
from .contracts import (
    EchoGateConfig,
    EchoGateVerdict,
    HallGateDecision,
)


def stable_acoustic_softmax(
    logits_by_key: Mapping[str, float],
    temperature: float = 1.0,
) -> dict[str, float]:
    """Compute overflow/underflow-safe normalized probabilities from acoustic logits.

    Shifts scaled scores by the global maximum prior to exponentiation so
    extreme magnitudes (such as +1000.0 or -1000.0) always produce finite,
    non-negative probabilities summing to 1.0.
    """
    if temperature <= 0.0:
        raise ValueError("softmax_temperature must be strictly positive")
    if not logits_by_key:
        return {}

    keys = sorted(logits_by_key.keys())
    scaled: list[tuple[str, float]] = []
    for key in keys:
        val = float(logits_by_key[key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite acoustic logit for key '{key}'")
        scaled.append((key, val / temperature))

    max_scaled = max(val for _, val in scaled)
    shifted_exps: list[tuple[str, float]] = []
    for key, val in scaled:
        diff = val - max_scaled
        exp_val = 0.0 if diff < -700.0 else math.exp(diff)
        shifted_exps.append((key, exp_val))

    denom = math.fsum(val for _, val in shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(keys))
        return {key: uniform for key in keys}

    return {key: val / denom for key, val in shifted_exps}


def _robust_center_and_mad(values: Sequence[float], mad_floor: float) -> tuple[float, float]:
    """Compute median and scaled median absolute deviation for outlier scoring."""
    if not values:
        return 0.0, mad_floor
    med = float(median(values))
    abs_devs = [abs(v - med) for v in values]
    raw_mad = float(median(abs_devs))
    scaled_mad = 1.4826 * raw_mad
    return med, max(scaled_mad, mad_floor)


def _classify_shard(
    shard: ZoneShardSummary,
    active_policy_version: int,
    med_score: float,
    mad_score: float,
    peer_count: int,
    cfg: EchoGateConfig,
) -> EchoGateVerdict:
    """Evaluate a single shard for policy freshness, flutter echo, or dead zone."""
    if shard.policy_version != active_policy_version:
        return EchoGateVerdict(
            shard_id=shard.shard_id,
            zone_id=shard.zone_id,
            policy_version=shard.policy_version,
            accepted=False,
            quarantined=True,
            attenuation_factor=0.0,
            severity_score=99.0,
            reason="STALE_POLICY",
        )

    if shard.stop_count <= 0:
        return EchoGateVerdict(
            shard_id=shard.shard_id,
            zone_id=shard.zone_id,
            policy_version=shard.policy_version,
            accepted=False,
            quarantined=True,
            attenuation_factor=0.0,
            severity_score=10.0,
            reason="EMPTY_SHARD",
        )

    mean_score = shard.mean_score
    if not math.isfinite(mean_score):
        return EchoGateVerdict(
            shard_id=shard.shard_id,
            zone_id=shard.zone_id,
            policy_version=shard.policy_version,
            accepted=False,
            quarantined=True,
            attenuation_factor=0.0,
            severity_score=99.0,
            reason="NON_FINITE_SCORE",
        )

    if mean_score < cfg.dead_zone_score_floor:
        return EchoGateVerdict(
            shard_id=shard.shard_id,
            zone_id=shard.zone_id,
            policy_version=shard.policy_version,
            accepted=False,
            quarantined=True,
            attenuation_factor=0.0,
            severity_score=abs(mean_score - cfg.dead_zone_score_floor) + 5.0,
            reason="DEAD_ZONE_COLLAPSE",
        )

    if shard.max_abs_rt60_z >= cfg.max_abs_rt60_z_quarantine:
        return EchoGateVerdict(
            shard_id=shard.shard_id,
            zone_id=shard.zone_id,
            policy_version=shard.policy_version,
            accepted=False,
            quarantined=True,
            attenuation_factor=0.0,
            severity_score=shard.max_abs_rt60_z,
            reason="FLUTTER_ECHO_PEAK",
        )

    robust_z = 0.0 if peer_count < 3 else abs(mean_score - med_score) / mad_score
    if robust_z >= cfg.quarantine_mad_threshold:
        reason = "FLUTTER_ECHO_OUTLIER" if mean_score > med_score else "DEAD_ZONE_OUTLIER"
        return EchoGateVerdict(
            shard_id=shard.shard_id,
            zone_id=shard.zone_id,
            policy_version=shard.policy_version,
            accepted=False,
            quarantined=True,
            attenuation_factor=0.0,
            severity_score=robust_z,
            reason=reason,
        )

    if robust_z >= cfg.attenuate_mad_threshold:
        span = max(cfg.quarantine_mad_threshold - cfg.attenuate_mad_threshold, 1e-6)
        progress = min(1.0, (robust_z - cfg.attenuate_mad_threshold) / span)
        factor = max(cfg.min_attenuation_factor, 1.0 - progress * (1.0 - cfg.min_attenuation_factor))
        return EchoGateVerdict(
            shard_id=shard.shard_id,
            zone_id=shard.zone_id,
            policy_version=shard.policy_version,
            accepted=True,
            quarantined=False,
            attenuation_factor=factor,
            severity_score=robust_z,
            reason="ATTENUATED_ECHO_DRIFT",
        )

    return EchoGateVerdict(
        shard_id=shard.shard_id,
        zone_id=shard.zone_id,
        policy_version=shard.policy_version,
        accepted=True,
        quarantined=False,
        attenuation_factor=1.0,
        severity_score=robust_z,
        reason="NOMINAL",
    )


def evaluate_zone_shards(
    summaries: Sequence[ZoneShardSummary],
    active_policy_version: int,
    config: EchoGateConfig | None = None,
) -> HallGateDecision:
    """Gate all zone shards, quarantine outliers/stale policies, and score survivors."""
    cfg = config or EchoGateConfig()
    ordered = sorted(summaries, key=lambda s: (s.zone_id, s.shard_id))

    fresh_scores = [
        s.mean_score
        for s in ordered
        if s.policy_version == active_policy_version
        and s.stop_count > 0
        and math.isfinite(s.mean_score)
    ]
    med_score, mad_score = _robust_center_and_mad(fresh_scores, cfg.mad_floor)

    verdicts: list[EchoGateVerdict] = []
    attenuation_map: dict[str, float] = {}
    surviving_logits: dict[str, float] = {}
    quarantined: list[EchoGateVerdict] = []
    stale_rejected = 0

    for shard in ordered:
        verdict = _classify_shard(
            shard=shard,
            active_policy_version=active_policy_version,
            med_score=med_score,
            mad_score=mad_score,
            peer_count=len(fresh_scores),
            cfg=cfg,
        )
        verdicts.append(verdict)
        attenuation_map[shard.shard_id] = verdict.attenuation_factor
        if verdict.reason == "STALE_POLICY":
            stale_rejected += 1
        if verdict.quarantined:
            quarantined.append(verdict)
        else:
            surviving_logits[shard.shard_id] = shard.mean_score * verdict.attenuation_factor

    softmax_weights = stable_acoustic_softmax(
        surviving_logits,
        temperature=cfg.softmax_temperature,
    )

    return HallGateDecision(
        active_policy_version=active_policy_version,
        verdicts=tuple(verdicts),
        attenuation_map=attenuation_map,
        softmax_weights=softmax_weights,
        quarantined_shards=tuple(quarantined),
        stale_policy_rejected=stale_rejected,
    )
