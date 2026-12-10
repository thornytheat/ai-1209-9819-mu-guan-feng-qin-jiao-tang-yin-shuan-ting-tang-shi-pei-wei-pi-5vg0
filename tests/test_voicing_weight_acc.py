"""Tests for voicing_weight_acc micro-batch accumulation, L2 clipping, decay, and fencing."""

from __future__ import annotations

import math
import unittest

from organ_hall_voicing.reverb_stop_norm.contracts import NormalizedStopFeature
from organ_hall_voicing.voicing_weight_acc import (
    MicroBatchVoicingAccumulator,
    StalePolicyFenceError,
    VoicingAccConfig,
    VoicingWeights,
    clip_gradient_l2,
    effective_tuning_rate,
    score_stop_with_weights,
)


def _feat(idx: int, rt60_z: float, pressure_z: float, brightness_z: float, target: float) -> NormalizedStopFeature:
    return NormalizedStopFeature(
        stop_id=f"stop_{idx:02d}",
        division="great",
        zone_id="nave_west",
        survey_ts=1730416000 + idx,
        rt60_z=rt60_z,
        pressure_z=pressure_z,
        brightness_z=brightness_z,
        resonance_weight=0.25,
        acoustic_fit_score=0.75,
        target_fit=target,
    )


class TestVoicingWeightAcc(unittest.TestCase):
    def test_micro_batch_accumulation_matches_full_batch_exactly(self) -> None:
        features = [
            _feat(0, 0.8, -0.4, 1.1, 0.90),
            _feat(1, -0.5, 0.7, -0.2, 0.72),
            _feat(2, 1.2, 0.3, -0.9, 0.84),
            _feat(3, -0.9, -0.6, 0.5, 0.65),
            _feat(4, 0.2, 0.9, 0.4, 0.88),
        ]
        cfg = VoicingAccConfig(base_lr=0.1, decay_rate=0.9, max_grad_norm=2.0)

        acc_full = MicroBatchVoicingAccumulator(config=cfg, policy_version=1)
        acc_full.accumulate_micro_batch(features, policy_version=1)
        step_full = acc_full.apply_accumulated_step(policy_version=1)

        acc_single = MicroBatchVoicingAccumulator(config=cfg, policy_version=1)
        for feat in features:
            acc_single.accumulate_micro_batch([feat], policy_version=1)
        step_single = acc_single.apply_accumulated_step(policy_version=1)

        for w1, w2 in zip(step_full.weights_after.as_tuple(), step_single.weights_after.as_tuple()):
            self.assertAlmostEqual(w1, w2, places=14)
        self.assertEqual(step_full.accumulated_samples, step_single.accumulated_samples)

    def test_l2_norm_cap_bounds_large_gradients(self) -> None:
        clipped, raw_norm, clipped_norm, was_clipped = clip_gradient_l2((3.0, 4.0, 0.0, 0.0), 1.0)
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 5.0, places=12)
        self.assertAlmostEqual(clipped_norm, 1.0, places=12)
        self.assertAlmostEqual(clipped[0], 0.6, places=12)
        self.assertAlmostEqual(clipped[1], 0.8, places=12)

    def test_tuning_pass_decay_schedule_respects_floor(self) -> None:
        cfg = VoicingAccConfig(base_lr=0.10, decay_rate=0.5, min_lr=0.02)
        self.assertAlmostEqual(effective_tuning_rate(0, cfg), 0.10, places=12)
        self.assertAlmostEqual(effective_tuning_rate(1, cfg), 0.05, places=12)
        self.assertAlmostEqual(effective_tuning_rate(2, cfg), 0.025, places=12)
        self.assertAlmostEqual(effective_tuning_rate(10, cfg), 0.02, places=12)

    def test_policy_version_fence_rejects_stale_micro_batch(self) -> None:
        acc = MicroBatchVoicingAccumulator(policy_version=3)
        feat = _feat(0, 0.5, 0.1, 0.2, 0.8)
        with self.assertRaises(StalePolicyFenceError):
            acc.accumulate_micro_batch([feat], policy_version=2)
        self.assertEqual(acc.pending_samples, 0)

    def test_reset_from_checkpoint_discards_pending_and_advances_fence(self) -> None:
        acc = MicroBatchVoicingAccumulator(policy_version=1)
        acc.accumulate_micro_batch([_feat(0, 1.0, 0.5, -0.3, 0.9)], policy_version=1)
        self.assertEqual(acc.pending_samples, 1)

        checkpoint_w = VoicingWeights(0.42, 0.22, 0.28, 0.51)
        acc.reset_from_checkpoint(checkpoint_w, policy_version=2, tuning_pass=4)
        self.assertEqual(acc.pending_samples, 0)
        self.assertEqual(acc.policy_version, 2)
        self.assertEqual(acc.tuning_pass, 4)
        self.assertEqual(acc.weights, checkpoint_w)

        with self.assertRaises(StalePolicyFenceError):
            acc.apply_accumulated_step(policy_version=1)

    def test_empty_step_is_noop_and_score_helper_is_finite(self) -> None:
        acc = MicroBatchVoicingAccumulator(policy_version=1)
        receipt = acc.apply_accumulated_step(policy_version=1)
        self.assertEqual(receipt.accumulated_samples, 0)
        self.assertEqual(receipt.tuning_pass_after, 0)
        s = score_stop_with_weights(_feat(0, 0.5, -0.2, 0.3, 0.8), acc.weights)
        self.assertTrue(math.isfinite(s))


if __name__ == "__main__":
    unittest.main()
