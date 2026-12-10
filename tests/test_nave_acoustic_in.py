"""Tests for nave_acoustic_in causal cutoff, mask isolation, and canonical slicing."""

from __future__ import annotations

from pathlib import Path
import unittest

from organ_hall_voicing.nave_acoustic_in import (
    CausalWindowConfig,
    StopDivisionRecord,
    canonical_stop_key,
    filter_active_stops,
    load_hall_records,
    partition_by_zone,
    slice_micro_batches,
)


def _rec(
    stop_id: str,
    zone_id: str = "nave_west",
    division: str = "great",
    survey_ts: int = 1000,
    rt60: float = 3.2,
    pressure: float = 820.0,
    brightness: float = 0.7,
    peak: float = 5.0,
    muted: bool = False,
    is_padding: bool = False,
) -> StopDivisionRecord:
    return StopDivisionRecord(
        stop_id=stop_id,
        division=division,
        zone_id=zone_id,
        survey_ts=survey_ts,
        rt60_sec=rt60,
        wind_pressure_pa=pressure,
        harmonic_brightness=brightness,
        resonance_peak_db=peak,
        muted=muted,
        is_padding=is_padding,
    )


class TestNaveAcousticIn(unittest.TestCase):
    def test_causal_cutoff_rejects_future_timestamps(self) -> None:
        cfg = CausalWindowConfig(cutoff_ts=1000, allow_equal_cutoff=True)
        rows = [
            _rec("past_stop", survey_ts=950),
            _rec("boundary_stop", survey_ts=1000),
            _rec("future_stop", survey_ts=1001),
        ]
        report = filter_active_stops(rows, cfg, hall_id="st_paul")
        self.assertEqual([r.stop_id for r in report.active_records], ["boundary_stop", "past_stop"])
        self.assertEqual(report.excluded_future, 1)

    def test_strict_causal_cutoff_excludes_equal_timestamp(self) -> None:
        cfg = CausalWindowConfig(cutoff_ts=1000, allow_equal_cutoff=False)
        rows = [_rec("before", survey_ts=999), _rec("exact", survey_ts=1000)]
        report = filter_active_stops(rows, cfg)
        self.assertEqual([r.stop_id for r in report.active_records], ["before"])
        self.assertEqual(report.excluded_future, 1)

    def test_muted_and_padding_sentinels_zero_contribution(self) -> None:
        cfg = CausalWindowConfig(cutoff_ts=2000)
        rows = [
            _rec("principal_8", survey_ts=1200),
            _rec("muted_reed", survey_ts=1200, muted=True, rt60=99.0),
            _rec("__PAD_SLOT_1__", survey_ts=1200, is_padding=True, rt60=-1.0),
            _rec("PAD_AUTODETECT", survey_ts=1200, rt60=5.0),
        ]
        report = filter_active_stops(rows, cfg)
        self.assertEqual(len(report.active_records), 1)
        self.assertEqual(report.active_records[0].stop_id, "principal_8")
        self.assertEqual(report.excluded_muted, 1)
        self.assertEqual(report.excluded_padding, 2)

    def test_invalid_non_finite_and_negative_physics_filtered(self) -> None:
        cfg = CausalWindowConfig(cutoff_ts=2000)
        rows = [
            _rec("valid_stop", survey_ts=1200),
            _rec("nan_stop", survey_ts=1200, rt60=float("nan")),
            _rec("zero_rt60", survey_ts=1200, rt60=0.0),
            _rec("neg_pressure", survey_ts=1200, pressure=-12.0),
        ]
        report = filter_active_stops(rows, cfg)
        self.assertEqual([r.stop_id for r in report.active_records], ["valid_stop"])
        self.assertEqual(report.excluded_invalid, 3)

    def test_canonical_ordering_invariant_under_shuffled_input(self) -> None:
        cfg = CausalWindowConfig(cutoff_ts=2000)
        a = _rec("bourdon_16", zone_id="choir_north", division="pedal", survey_ts=1100)
        b = _rec("principal_8", zone_id="nave_west", division="great", survey_ts=1050)
        c = _rec("nazard_223", zone_id="choir_north", division="choir", survey_ts=1150)
        r1 = filter_active_stops([a, b, c], cfg)
        r2 = filter_active_stops([b, c, a], cfg)
        self.assertEqual(r1.active_records, r2.active_records)
        keys = [canonical_stop_key(item) for item in r1.active_records]
        self.assertEqual(keys, sorted(keys))

    def test_micro_batch_slicing_and_zone_partitioning(self) -> None:
        cfg = CausalWindowConfig(cutoff_ts=2000)
        rows = [
            _rec(f"stop_{i}", zone_id="nave_west" if i % 2 == 0 else "choir_north", survey_ts=1000 + i)
            for i in range(5)
        ]
        slices, report = slice_micro_batches(rows, cfg, micro_batch_size=2)
        self.assertEqual(len(slices), 3)
        self.assertEqual(sum(s.active_count for s in slices), 5)
        self.assertEqual(report.total_input, 5)

        zones, _ = partition_by_zone(rows, cfg)
        self.assertEqual(list(zones.keys()), ["choir_north", "nave_west"])
        self.assertEqual(len(zones["choir_north"]), 2)
        self.assertEqual(len(zones["nave_west"]), 3)

    def test_load_sample_cathedral_json(self) -> None:
        sample = Path(__file__).resolve().parents[1] / "sample_data" / "cathedral_nave_a.json"
        hall_id, cutoff_ts, policy_ver, records = load_hall_records(sample)
        self.assertEqual(hall_id, "st_aurelia_cathedral")
        self.assertEqual(policy_ver, 1)
        report = filter_active_stops(records, CausalWindowConfig(cutoff_ts=cutoff_ts))
        self.assertEqual(len(report.active_records), 6)
        self.assertEqual(report.excluded_future, 1)
        self.assertEqual(report.excluded_muted, 1)
        self.assertEqual(report.excluded_padding, 1)


if __name__ == "__main__":
    unittest.main()
