"""Tests for voicing_equiv_probe execution parity, fault replay, and memory bounds."""

from __future__ import annotations

import unittest

from organ_hall_voicing.voicing_equiv_probe import (
    generate_synthetic_cathedral_stops,
    probe_linear_memory,
    run_fault_replay_probe,
    run_parity_probe,
)


class TestVoicingEquivProbe(unittest.TestCase):
    def test_six_mode_parity_probe_passes_within_strict_tolerance(self) -> None:
        report = run_parity_probe(tolerance=1e-12)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.snapshots), 6)
        self.assertLessEqual(report.max_score_drift, 1e-12)
        self.assertLessEqual(report.max_weight_drift, 1e-12)

    def test_synthetic_generator_is_deterministic_per_seed(self) -> None:
        s1 = generate_synthetic_cathedral_stops(count=12, seed=777)
        s2 = generate_synthetic_cathedral_stops(count=12, seed=777)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 12)

    def test_parity_probe_with_custom_large_offset_dataset(self) -> None:
        base = generate_synthetic_cathedral_stops(count=16, seed=123)
        shifted = [
            type(r)(
                stop_id=r.stop_id,
                division=r.division,
                zone_id=r.zone_id,
                survey_ts=r.survey_ts,
                rt60_sec=r.rt60_sec,
                wind_pressure_pa=1e8 + r.wind_pressure_pa,
                harmonic_brightness=r.harmonic_brightness,
                resonance_peak_db=500.0 + r.resonance_peak_db,
                target_fit=r.target_fit,
            )
            for r in base
        ]
        report = run_parity_probe(records=shifted, tolerance=1e-12)
        self.assertTrue(report.passed)
        for snap in report.snapshots:
            self.assertAlmostEqual(snap.softmax_checksum, 1.0, places=12)

    def test_fault_replay_verifies_retraction_and_cross_module_policy_fencing(self) -> None:
        fault = run_fault_replay_probe()
        self.assertTrue(fault.all_passed)
        self.assertTrue(fault.retraction_exact_restore)
        self.assertLessEqual(fault.retraction_drift, 1e-12)
        self.assertTrue(fault.stale_accumulator_blocked)
        self.assertTrue(fault.stale_gate_shard_quarantined)
        self.assertTrue(fault.stale_wal_commit_blocked)
        self.assertEqual(fault.policy_version_after, fault.policy_version_before + 1)

    def test_tracemalloc_linear_memory_baseline_is_bounded(self) -> None:
        mem = probe_linear_memory(small_n=80, large_n=320)
        self.assertTrue(mem.linear_bounded)
        self.assertGreater(mem.small_peak_kb, 0.0)
        self.assertGreater(mem.large_peak_kb, 0.0)
        self.assertLessEqual(mem.peak_growth_ratio, mem.scale_factor * 2.2)

    def test_memory_probe_rejects_invalid_size_arguments(self) -> None:
        with self.assertRaises(ValueError):
            probe_linear_memory(small_n=200, large_n=100)


if __name__ == "__main__":
    unittest.main()
