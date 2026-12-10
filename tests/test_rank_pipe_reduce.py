"""Tests for rank_pipe_reduce compensated pairs, invariance, and exact retraction."""

from __future__ import annotations

import random
import unittest

from organ_hall_voicing.rank_pipe_reduce import (
    CompensatedPair,
    add_scalar,
    build_zone_summaries,
    merge_pairs,
    merge_zone_summaries,
    reduce_stop_features,
    retract_zone_summary,
    sub_pairs,
    two_sum,
)
from organ_hall_voicing.reverb_stop_norm.contracts import NormalizedStopFeature


def _feat(stop_id: str, zone_id: str, score: float, weight: float = 0.25, rt60_z: float = 0.1) -> NormalizedStopFeature:
    return NormalizedStopFeature(
        stop_id=stop_id,
        division="great",
        zone_id=zone_id,
        survey_ts=1730416000,
        rt60_z=rt60_z,
        pressure_z=0.0,
        brightness_z=0.2,
        resonance_weight=weight,
        acoustic_fit_score=score,
        target_fit=0.8,
    )


class TestRankPipeReduce(unittest.TestCase):
    def test_compensated_pair_preserves_tiny_terms_added_to_huge_base(self) -> None:
        pair = CompensatedPair()
        pair = add_scalar(pair, 1e16)
        for _ in range(1000):
            pair = add_scalar(pair, 1.0)
        pair = add_scalar(pair, -1e16)
        self.assertAlmostEqual(pair.value, 1000.0, places=12)

    def test_two_sum_exact_error_recovery(self) -> None:
        s, err = two_sum(1.0, 1e-16)
        self.assertEqual(s, 1.0)
        self.assertAlmostEqual(err, 1e-16, places=20)

    def test_order_and_partition_invariance_across_single_micro_full_shuffled(self) -> None:
        feats = [
            _feat(f"stop_{i:02d}", f"zone_{i % 3}", score=1000.0 if i == 0 else 1e-7 * (i + 1))
            for i in range(15)
        ]
        full_sum = reduce_stop_features(feats, "full", "all")
        full_state = merge_zone_summaries([full_sum], hall_id="nave")

        single_shards = [
            reduce_stop_features([f], f"single_{idx}", f.zone_id)
            for idx, f in enumerate(feats)
        ]
        single_state = merge_zone_summaries(single_shards, hall_id="nave")

        rng = random.Random(42)
        shuffled = list(feats)
        rng.shuffle(shuffled)
        micro_shards = [
            reduce_stop_features(shuffled[i : i + 4], f"micro_{i}", "mixed")
            for i in range(0, len(shuffled), 4)
        ]
        micro_state = merge_zone_summaries(list(reversed(micro_shards)), hall_id="nave")

        self.assertAlmostEqual(full_state.score_pair.value, single_state.score_pair.value, places=13)
        self.assertAlmostEqual(full_state.score_pair.value, micro_state.score_pair.value, places=13)
        self.assertEqual(full_state.active_stop_count, micro_state.active_stop_count)

    def test_retract_zone_summary_exact_cancellation(self) -> None:
        feats = [
            _feat("s1", "nave_west", 1e8 + 0.125),
            _feat("s2", "nave_west", 0.375),
            _feat("s3", "choir_north", 0.625),
            _feat("s4", "choir_north", 0.875),
        ]
        zones = build_zone_summaries(feats, policy_version=1)
        merged_all = merge_zone_summaries(zones, hall_id="cathedral")
        west_only = merge_zone_summaries([z for z in zones if z.zone_id == "nave_west"], hall_id="cathedral")
        choir_shard = [z for z in zones if z.zone_id == "choir_north"][0]

        retracted = retract_zone_summary(merged_all, choir_shard)
        self.assertEqual(retracted.active_stop_count, west_only.active_stop_count)
        self.assertAlmostEqual(retracted.score_pair.value, west_only.score_pair.value, places=12)
        self.assertNotIn(choir_shard.shard_id, retracted.included_shard_ids)

    def test_retract_all_shards_zeros_cleanly(self) -> None:
        feats = [_feat("s1", "nave_west", 123.456789)]
        zones = build_zone_summaries(feats)
        state = merge_zone_summaries(zones, hall_id="cathedral")
        after = retract_zone_summary(state, zones[0])
        self.assertEqual(after.active_stop_count, 0)
        self.assertEqual(after.score_pair, CompensatedPair(0.0, 0.0))

    def test_merge_and_sub_pairs_zero_residual(self) -> None:
        a = add_scalar(add_scalar(CompensatedPair(), 1e12), 0.123456789)
        b = add_scalar(CompensatedPair(), 98765.4321)
        combined = merge_pairs(a, b)
        restored = sub_pairs(combined, b)
        self.assertAlmostEqual(restored.value, a.value, places=12)
        self.assertEqual(sub_pairs(a, a), CompensatedPair(0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
