"""Tests for echo_outlier_gate quarantine, attenuation, policy fencing, and softmax."""

from __future__ import annotations

import math
import unittest

from organ_hall_voicing.echo_outlier_gate import (
    EchoGateConfig,
    evaluate_zone_shards,
    stable_acoustic_softmax,
)
from organ_hall_voicing.rank_pipe_reduce.contracts import CompensatedPair, ZoneShardSummary


def _shard(
    zone_id: str,
    mean_score: float,
    stop_count: int = 4,
    policy_version: int = 1,
    max_abs_rt60_z: float = 0.8,
) -> ZoneShardSummary:
    return ZoneShardSummary(
        shard_id=f"zone:{zone_id}",
        zone_id=zone_id,
        policy_version=policy_version,
        stop_count=stop_count,
        score_pair=CompensatedPair(hi=mean_score * stop_count, lo=0.0),
        weight_pair=CompensatedPair(hi=1.0, lo=0.0),
        rt60_z_pair=CompensatedPair(hi=0.0, lo=0.0),
        max_abs_rt60_z=max_abs_rt60_z,
        canonical_digest=f"dig_{zone_id}",
    )


class TestEchoOutlierGate(unittest.TestCase):
    def test_extreme_positive_and_negative_softmax_safe(self) -> None:
        pos = stable_acoustic_softmax({"a": 1000.0, "b": 1002.0, "c": 999.0})
        neg = stable_acoustic_softmax({"a": -1000.0, "b": -1001.0, "c": -1005.0})
        for dist in (pos, neg):
            self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in dist.values()))
            self.assertAlmostEqual(sum(dist.values()), 1.0, places=12)
        self.assertGreater(pos["b"], pos["a"])
        self.assertGreater(neg["a"], neg["c"])

    def test_stale_policy_shard_quarantined_and_zero_weight(self) -> None:
        shards = [
            _shard("nave_west", 0.82, policy_version=2),
            _shard("choir_north", 0.80, policy_version=1),
        ]
        decision = evaluate_zone_shards(shards, active_policy_version=2)
        self.assertEqual(decision.stale_policy_rejected, 1)
        self.assertEqual(decision.attenuation_map["zone:choir_north"], 0.0)
        self.assertNotIn("zone:choir_north", decision.softmax_weights)
        self.assertAlmostEqual(decision.softmax_weights["zone:nave_west"], 1.0, places=12)

    def test_flutter_echo_peak_quarantined(self) -> None:
        shards = [
            _shard("nave_west", 0.80, max_abs_rt60_z=0.5),
            _shard("choir_north", 0.81, max_abs_rt60_z=0.6),
            _shard("crypt_alcove", 0.83, max_abs_rt60_z=6.2),
        ]
        decision = evaluate_zone_shards(shards, active_policy_version=1)
        quarantined_zones = [v.zone_id for v in decision.quarantined_shards]
        self.assertEqual(quarantined_zones, ["crypt_alcove"])
        self.assertEqual(decision.attenuation_map["zone:crypt_alcove"], 0.0)

    def test_dead_zone_collapse_quarantined(self) -> None:
        shards = [
            _shard("nave_west", 0.80),
            _shard("dead_vault", -4.5),
        ]
        decision = evaluate_zone_shards(shards, active_policy_version=1)
        self.assertEqual(len(decision.quarantined_shards), 1)
        self.assertEqual(decision.quarantined_shards[0].reason, "DEAD_ZONE_COLLAPSE")

    def test_moderate_outlier_attenuated_not_quarantined(self) -> None:
        cfg = EchoGateConfig(attenuate_mad_threshold=2.0, quarantine_mad_threshold=6.0)
        shards = [
            _shard("z1", 0.80),
            _shard("z2", 0.81),
            _shard("z3", 0.79),
            _shard("z4", 0.80),
            _shard("z_drift", 0.85),
        ]
        decision = evaluate_zone_shards(shards, active_policy_version=1, config=cfg)
        factor = decision.attenuation_map["zone:z_drift"]
        self.assertGreater(factor, 0.0)
        self.assertLess(factor, 1.0)
        self.assertEqual(len(decision.quarantined_shards), 0)

    def test_empty_and_all_quarantined_shards_return_empty_softmax(self) -> None:
        decision = evaluate_zone_shards(
            [_shard("stale_only", 0.80, policy_version=1)],
            active_policy_version=3,
        )
        self.assertEqual(decision.softmax_weights, {})
        self.assertEqual(stable_acoustic_softmax({}), {})


if __name__ == "__main__":
    unittest.main()
