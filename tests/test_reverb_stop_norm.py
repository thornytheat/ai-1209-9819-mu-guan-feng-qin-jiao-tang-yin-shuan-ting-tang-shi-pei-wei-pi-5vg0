"""Tests for reverb_stop_norm shifted moments, guards, and resonance scaling."""

from __future__ import annotations

import math
import unittest

from organ_hall_voicing.nave_acoustic_in.contracts import StopDivisionRecord
from organ_hall_voicing.reverb_stop_norm import (
    ResonanceScaleConfig,
    compute_resonance_weights,
    compute_shifted_moments,
    normalize_stop_division,
    safe_z_score,
)


def _stop(
    stop_id: str,
    rt60: float,
    pressure: float = 800.0,
    brightness: float = 0.6,
    peak: float = 5.0,
    muted: bool = False,
    is_padding: bool = False,
) -> StopDivisionRecord:
    return StopDivisionRecord(
        stop_id=stop_id,
        division="great",
        zone_id="nave_west",
        survey_ts=1730416000,
        rt60_sec=rt60,
        wind_pressure_pa=pressure,
        harmonic_brightness=brightness,
        resonance_peak_db=peak,
        muted=muted,
        is_padding=is_padding,
    )


class TestReverbStopNorm(unittest.TestCase):
    def test_catastrophic_cancellation_safe_large_offset_moments(self) -> None:
        base = 1e9
        values = [base + 1.0, base + 2.0, base + 3.0]
        stats = compute_shifted_moments(values, "wind_pressure_pa")
        self.assertAlmostEqual(stats.mean, base + 2.0, places=9)
        self.assertAlmostEqual(stats.variance, 2.0 / 3.0, places=12)
        self.assertAlmostEqual(stats.stddev, math.sqrt(2.0 / 3.0), places=12)
        self.assertFalse(stats.zero_variance_guarded)

    def test_zero_variance_and_single_item_guard(self) -> None:
        const_stats = compute_shifted_moments([3.5, 3.5, 3.5], "rt60_sec")
        self.assertTrue(const_stats.zero_variance_guarded)
        self.assertEqual(const_stats.variance, 0.0)
        self.assertEqual(safe_z_score(3.5, const_stats), 0.0)

        single_stats = compute_shifted_moments([4.2], "rt60_sec")
        self.assertTrue(single_stats.zero_variance_guarded)
        self.assertEqual(safe_z_score(4.2, single_stats), 0.0)

    def test_empty_division_guard_returns_safe_bundle(self) -> None:
        bundle = normalize_stop_division([])
        self.assertEqual(bundle.active_count, 0)
        self.assertTrue(bundle.rt60_stats.is_empty)
        self.assertEqual(bundle.features, ())

    def test_muted_and_padded_rows_never_affect_moments(self) -> None:
        clean = [_stop("a", 3.0, 800.0, 0.5), _stop("b", 4.0, 900.0, 0.9)]
        dirty = clean + [
            _stop("muted_extreme", 500.0, 99999.0, 1.0, muted=True),
            _stop("__PAD_0__", -999.0, -999.0, -999.0, is_padding=True),
        ]
        b_clean = normalize_stop_division(clean)
        b_dirty = normalize_stop_division(dirty)
        self.assertEqual(b_clean.rt60_stats, b_dirty.rt60_stats)
        self.assertEqual(b_clean.pressure_stats, b_dirty.pressure_stats)
        self.assertEqual(b_clean.features, b_dirty.features)
        self.assertEqual(b_dirty.masked_skipped, 2)

    def test_extreme_resonance_peak_weights_never_overflow_or_underflow(self) -> None:
        high_w = compute_resonance_weights([1200.0, 1204.0, 1196.0], temperature=1.0)
        low_w = compute_resonance_weights([-1200.0, -1198.0, -1205.0], temperature=1.0)
        for weights in (high_w, low_w):
            self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights))
            self.assertAlmostEqual(sum(weights), 1.0, places=12)

    def test_moments_invariant_under_input_permutation(self) -> None:
        vals = [1e8 + 0.12, 1e8 + 0.87, 1e8 + 0.44, 1e8 + 1.29, 1e8 + 0.03]
        s1 = compute_shifted_moments(vals, "rt60_sec")
        s2 = compute_shifted_moments(list(reversed(vals)), "rt60_sec")
        self.assertEqual(s1.mean, s2.mean)
        self.assertEqual(s1.variance, s2.variance)
        self.assertEqual(s1.stddev, s2.stddev)

    def test_reference_stats_preserve_micro_batch_alignment(self) -> None:
        stops = [_stop("s1", 2.8, 780.0, 0.4), _stop("s2", 3.6, 860.0, 0.8), _stop("s3", 3.2, 820.0, 0.6)]
        cfg = ResonanceScaleConfig()
        full = normalize_stop_division(stops, config=cfg)
        ref = (full.rt60_stats, full.pressure_stats, full.brightness_stats)
        part_a = normalize_stop_division(stops[:1], config=cfg, reference_stats=ref)
        part_b = normalize_stop_division(stops[1:], config=cfg, reference_stats=ref)
        self.assertAlmostEqual(part_a.features[0].rt60_z, full.features[0].rt60_z, places=14)
        self.assertAlmostEqual(part_b.features[0].rt60_z, full.features[1].rt60_z, places=14)


if __name__ == "__main__":
    unittest.main()
