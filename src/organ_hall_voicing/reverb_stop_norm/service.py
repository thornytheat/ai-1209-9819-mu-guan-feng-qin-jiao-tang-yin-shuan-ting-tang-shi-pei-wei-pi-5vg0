"""Shifted centered moment alignment and resonance-peak safe weighting."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from organ_hall_voicing.nave_acoustic_in.contracts import StopDivisionRecord
from .contracts import (
    AcousticMomentStats,
    DivisionNormBundle,
    NormalizedStopFeature,
    ResonanceScaleConfig,
)


def _exact_float_sum(values: Sequence[float]) -> float:
    """Full-precision floating-point sum over sorted finite values."""
    if not values:
        return 0.0
    return math.fsum(values)


def compute_shifted_moments(
    values: Sequence[float],
    feature_name: str,
    variance_eps: float = 1e-12,
) -> AcousticMomentStats:
    """Compute cancellation-safe mean and population variance via anchor shifting.

    All values are first shifted relative to their exact minimum anchor before
    accumulating first and second central moments, avoiding catastrophic
    precision loss when baseline offsets are orders of magnitude larger than
    inter-stop variations.
    """
    finite_values = [float(v) for v in values if math.isfinite(v)]
    count = len(finite_values)
    if count == 0:
        return AcousticMomentStats(
            feature_name=feature_name,
            count=0,
            anchor=0.0,
            mean=0.0,
            variance=0.0,
            stddev=0.0,
            zero_variance_guarded=True,
            is_empty=True,
        )

    ordered = sorted(finite_values)
    anchor = ordered[0]
    shifted = [x - anchor for x in ordered]
    shifted_mean = _exact_float_sum(shifted) / float(count)
    mean = anchor + shifted_mean

    if count == 1:
        return AcousticMomentStats(
            feature_name=feature_name,
            count=1,
            anchor=anchor,
            mean=mean,
            variance=0.0,
            stddev=0.0,
            zero_variance_guarded=True,
            is_empty=False,
        )

    residuals = [s - shifted_mean for s in shifted]
    sq_residuals = [r * r for r in residuals]
    sum_sq = _exact_float_sum(sq_residuals)
    raw_variance = max(0.0, sum_sq / float(count))

    if raw_variance <= variance_eps * variance_eps:
        return AcousticMomentStats(
            feature_name=feature_name,
            count=count,
            anchor=anchor,
            mean=mean,
            variance=0.0,
            stddev=0.0,
            zero_variance_guarded=True,
            is_empty=False,
        )

    stddev = math.sqrt(raw_variance)
    return AcousticMomentStats(
        feature_name=feature_name,
        count=count,
        anchor=anchor,
        mean=mean,
        variance=raw_variance,
        stddev=stddev,
        zero_variance_guarded=False,
        is_empty=False,
    )


def safe_z_score(
    value: float,
    stats: AcousticMomentStats,
    max_z_clip: float = 8.0,
) -> float:
    """Normalize a single acoustic measurement with zero-variance and clip guards."""
    if stats.is_empty or stats.zero_variance_guarded or stats.stddev <= 0.0:
        return 0.0
    raw = ((value - stats.anchor) - (stats.mean - stats.anchor)) / stats.stddev
    if not math.isfinite(raw):
        return 0.0
    if raw > max_z_clip:
        return max_z_clip
    if raw < -max_z_clip:
        return -max_z_clip
    return raw


def compute_resonance_weights(
    resonance_peaks_db: Sequence[float],
    temperature: float = 4.0,
) -> tuple[float, ...]:
    """Compute overflow/underflow-safe normalized weights from resonance peaks.

    Shifts scaled peaks by their maximum before exponentiation so extreme
    positive or negative resonance peaks never yield NaN, Inf, or zero-sum
    denominators.
    """
    n = len(resonance_peaks_db)
    if n == 0:
        return ()
    if temperature <= 0.0:
        raise ValueError("resonance_temperature must be strictly positive")

    scaled = [float(p) / temperature for p in resonance_peaks_db]
    max_scaled = max(scaled)
    exps: list[float] = []
    for val in scaled:
        diff = val - max_scaled
        if diff < -700.0:
            exps.append(0.0)
        else:
            exps.append(math.exp(diff))

    denom = _exact_float_sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(n)
        return tuple(uniform for _ in range(n))
    return tuple(e / denom for e in exps)


def _canonical_record_key(record: StopDivisionRecord) -> tuple[str, str, str, int]:
    return (record.zone_id, record.division, record.stop_id, record.survey_ts)


def normalize_stop_division(
    records: Sequence[StopDivisionRecord],
    config: ResonanceScaleConfig | None = None,
    reference_stats: tuple[
        AcousticMomentStats, AcousticMomentStats, AcousticMomentStats
    ]
    | None = None,
    resonance_weight_by_key: Mapping[tuple[str, str, str, int], float] | None = None,
) -> DivisionNormBundle:
    """Align active organ stop measurements while completely isolating masked rows.

    When reference_stats is provided (for instance from a global hall baseline),
    each micro-batch uses the same shift/scale statistics so single-item and
    micro-batch normalization remain exact matches to full-batch normalization.

    When ``resonance_weight_by_key`` is provided it supplies hall-global,
    partition-independent resonance weights keyed by the canonical stop key;
    otherwise resonance weights are normalized inside this call (legacy
    per-batch behavior).
    """
    cfg = config or ResonanceScaleConfig()
    active: list[StopDivisionRecord] = []
    masked_skipped = 0
    for rec in records:
        if rec.muted or rec.is_sentinel_slot() or not rec.is_finite_measurement():
            masked_skipped += 1
            continue
        active.append(rec)

    active.sort(key=_canonical_record_key)

    if reference_stats is not None:
        rt60_stats, pressure_stats, brightness_stats = reference_stats
    else:
        rt60_stats = compute_shifted_moments(
            [r.rt60_sec for r in active],
            feature_name="rt60_sec",
            variance_eps=cfg.variance_eps,
        )
        pressure_stats = compute_shifted_moments(
            [r.wind_pressure_pa for r in active],
            feature_name="wind_pressure_pa",
            variance_eps=cfg.variance_eps,
        )
        brightness_stats = compute_shifted_moments(
            [r.harmonic_brightness for r in active],
            feature_name="harmonic_brightness",
            variance_eps=cfg.variance_eps,
        )

    if not active:
        return DivisionNormBundle(
            rt60_stats=rt60_stats,
            pressure_stats=pressure_stats,
            brightness_stats=brightness_stats,
            features=(),
            active_count=0,
            masked_skipped=masked_skipped,
        )

    if resonance_weight_by_key is not None:
        # Hall-global resonance weighting: identical for every partition,
        # shuffle order, or micro-batch size so the weight channel keeps the
        # same strict invariance as the score channel.
        res_weights = tuple(
            float(resonance_weight_by_key[_canonical_record_key(rec)])
            for rec in active
        )
        if any(not math.isfinite(w) or w < 0.0 for w in res_weights):
            raise ValueError("Hall-global resonance weights must be finite and non-negative")
    else:
        res_weights = compute_resonance_weights(
            [r.resonance_peak_db for r in active],
            temperature=cfg.resonance_temperature,
        )

    normalized: list[NormalizedStopFeature] = []
    for rec, res_w in zip(active, res_weights):
        rt60_z = safe_z_score(rec.rt60_sec, rt60_stats, cfg.max_z_clip)
        pressure_z = safe_z_score(rec.wind_pressure_pa, pressure_stats, cfg.max_z_clip)
        brightness_z = safe_z_score(
            rec.harmonic_brightness, brightness_stats, cfg.max_z_clip
        )
        fit_score = (
            cfg.rt60_weight * (1.0 - 0.15 * abs(rt60_z))
            + cfg.pressure_weight * (1.0 - 0.10 * abs(pressure_z))
            + cfg.brightness_weight * (0.5 + 0.25 * brightness_z)
        )
        normalized.append(
            NormalizedStopFeature(
                stop_id=rec.stop_id,
                division=rec.division,
                zone_id=rec.zone_id,
                survey_ts=rec.survey_ts,
                rt60_z=rt60_z,
                pressure_z=pressure_z,
                brightness_z=brightness_z,
                resonance_weight=res_w,
                acoustic_fit_score=fit_score,
                target_fit=rec.target_fit,
            )
        )

    return DivisionNormBundle(
        rt60_stats=rt60_stats,
        pressure_stats=pressure_stats,
        brightness_stats=brightness_stats,
        features=tuple(normalized),
        active_count=len(normalized),
        masked_skipped=masked_skipped,
    )
