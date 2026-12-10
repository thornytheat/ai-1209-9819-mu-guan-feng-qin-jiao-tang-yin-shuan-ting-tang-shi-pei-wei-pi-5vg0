"""Micro-batch voicing gradient accumulation with L2 norm cap and version fencing."""

from __future__ import annotations

import math
from typing import Mapping, Iterable, Sequence

from organ_hall_voicing.rank_pipe_reduce.contracts import CompensatedPair
from organ_hall_voicing.rank_pipe_reduce.service import add_scalar
from organ_hall_voicing.reverb_stop_norm.contracts import NormalizedStopFeature
from .contracts import (
    StalePolicyFenceError,
    VoicingAccConfig,
    VoicingWeights,
    WeightStepReceipt,
)


def effective_tuning_rate(tuning_pass: int, config: VoicingAccConfig) -> float:
    """Compute decayed tuning-pass step size bounded below by min_lr."""
    if tuning_pass < 0:
        raise ValueError("tuning_pass must be non-negative")
    decayed = config.base_lr * (config.decay_rate ** tuning_pass)
    return max(config.min_lr, decayed)


def clip_gradient_l2(
    grad: Sequence[float],
    max_grad_norm: float,
) -> tuple[tuple[float, ...], float, float, bool]:
    """Apply L2 norm ceiling to a gradient vector and report pre/post norms."""
    if max_grad_norm <= 0.0:
        raise ValueError("max_grad_norm must be strictly positive")
    sq_sum = math.fsum(g * g for g in grad)
    raw_norm = math.sqrt(sq_sum)
    if not math.isfinite(raw_norm) or raw_norm <= 0.0:
        return tuple(0.0 for _ in grad), 0.0, 0.0, False
    if raw_norm <= max_grad_norm:
        return tuple(float(g) for g in grad), raw_norm, raw_norm, False
    scale = max_grad_norm / raw_norm
    clipped = tuple(float(g) * scale for g in grad)
    clipped_norm = math.sqrt(math.fsum(c * c for c in clipped))
    return clipped, raw_norm, clipped_norm, True


def score_stop_with_weights(
    feature: NormalizedStopFeature,
    weights: VoicingWeights,
) -> float:
    """Compute linear acoustic-fit ranking score for one normalized organ stop."""
    return (
        weights.rt60_fit * feature.rt60_z
        + weights.pressure_fit * feature.pressure_z
        + weights.brightness_fit * feature.brightness_z
        + weights.hall_bias
    )


class MicroBatchVoicingAccumulator:
    """Stateful micro-batch gradient accumulator guarded by voicing-policy fencing.

    Gradients across arbitrary micro-batch splits are folded into compensated
    (hi, lo) pairs and normalized by total accumulated samples only when
    apply_accumulated_step() commits a tuning pass.
    """

    def __init__(
        self,
        initial_weights: VoicingWeights | None = None,
        policy_version: int = 1,
        tuning_pass: int = 0,
        config: VoicingAccConfig | None = None,
    ) -> None:
        self._config = config or VoicingAccConfig()
        self._weights = initial_weights or VoicingWeights()
        self._policy_version = int(policy_version)
        self._tuning_pass = int(tuning_pass)
        self._grad_pairs: list[CompensatedPair] = [CompensatedPair() for _ in range(4)]
        self._accumulated_samples = 0

    @property
    def weights(self) -> VoicingWeights:
        return self._weights

    @property
    def policy_version(self) -> int:
        return self._policy_version

    @property
    def tuning_pass(self) -> int:
        return self._tuning_pass

    @property
    def pending_samples(self) -> int:
        return self._accumulated_samples

    def pending_mean_gradient(self) -> tuple[float, float, float, float]:
        """Inspect current averaged gradient without committing an update step."""
        if self._accumulated_samples <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        denom = float(self._accumulated_samples)
        return (
            self._grad_pairs[0].value / denom,
            self._grad_pairs[1].value / denom,
            self._grad_pairs[2].value / denom,
            self._grad_pairs[3].value / denom,
        )

    def accumulate_micro_batch(
        self,
        features: Iterable[NormalizedStopFeature],
        policy_version: int,
        sample_weight: float = 1.0,
        attenuation_by_zone: Mapping[str, float] | None = None,
    ) -> int:
        """Fold one micro-batch of stop features into compensated gradient pairs.

        ``attenuation_by_zone`` carries the echo gate's per-zone attenuation
        factor (``1.0`` nominal, ``0.0`` quarantined, intermediate for
        moderate drift). Each stop's gradient is multiplied by its zone factor
        so a moderate decay reshapes the committed voicing weights, not only
        the ledger score/weight totals. The fold order is canonical and the
        pairs are compensated, so arbitrary micro-batch splits and shuffled
        arrival orders produce identical weights.
        """
        if policy_version != self._policy_version:
            raise StalePolicyFenceError(
                expected_policy=self._policy_version,
                received_policy=policy_version,
            )
        if sample_weight <= 0.0 or not math.isfinite(sample_weight):
            return 0

        ordered = sorted(features, key=lambda item: item.canonical_key())
        added = 0
        for feat in ordered:
            zone_factor = 1.0
            if attenuation_by_zone is not None:
                zone_factor = float(attenuation_by_zone.get(feat.zone_id, 1.0))
            if not math.isfinite(zone_factor) or zone_factor < 0.0:
                raise ValueError(
                    f"Attenuation factor for zone '{feat.zone_id}' must be finite and non-negative"
                )
            # A quarantined zone contributes no gradient mass; its stops are
            # still counted for sample accounting symmetry with the unweighted
            # path. The pipeline already excludes factor-0 features.
            effective_weight = sample_weight * zone_factor
            pred = score_stop_with_weights(feat, self._weights)
            error = (pred - feat.target_fit) * effective_weight
            grads = (
                error * feat.rt60_z,
                error * feat.pressure_z,
                error * feat.brightness_z,
                error,
            )
            for idx, g_val in enumerate(grads):
                self._grad_pairs[idx] = add_scalar(self._grad_pairs[idx], g_val)
            added += 1

        self._accumulated_samples += added
        return added

    def apply_accumulated_step(self, policy_version: int) -> WeightStepReceipt:
        """Apply clipped, decayed update from buffered micro-batch gradients."""
        if policy_version != self._policy_version:
            raise StalePolicyFenceError(
                expected_policy=self._policy_version,
                received_policy=policy_version,
            )

        pass_before = self._tuning_pass
        lr = effective_tuning_rate(pass_before, self._config)
        samples = self._accumulated_samples
        if samples <= 0:
            return WeightStepReceipt(
                policy_version=self._policy_version,
                tuning_pass_before=pass_before,
                tuning_pass_after=pass_before,
                accumulated_samples=0,
                effective_lr=lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                weights_after=self._weights,
            )

        mean_grads = self.pending_mean_gradient()
        w_vec = self._weights.as_tuple()
        reg_grads = tuple(
            g + self._config.l2_weight_decay * w for g, w in zip(mean_grads, w_vec)
        )
        clipped, raw_norm, clipped_norm, was_clipped = clip_gradient_l2(
            reg_grads,
            self._config.max_grad_norm,
        )
        next_vec = tuple(w - lr * g for w, g in zip(w_vec, clipped))
        self._weights = VoicingWeights.from_tuple(
            (next_vec[0], next_vec[1], next_vec[2], next_vec[3])
        )
        self._tuning_pass = pass_before + 1
        self._clear_buffer()

        return WeightStepReceipt(
            policy_version=self._policy_version,
            tuning_pass_before=pass_before,
            tuning_pass_after=self._tuning_pass,
            accumulated_samples=samples,
            effective_lr=lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            weights_after=self._weights,
        )

    def reset_from_checkpoint(
        self,
        weights: VoicingWeights,
        policy_version: int,
        tuning_pass: int,
    ) -> None:
        """Restore checkpoint state, advance policy fence, and drop stale gradients."""
        if not weights.is_finite():
            raise ValueError("Checkpoint weights must be finite")
        self._weights = weights
        self._policy_version = int(policy_version)
        self._tuning_pass = int(tuning_pass)
        self._clear_buffer()

    def _clear_buffer(self) -> None:
        self._grad_pairs = [CompensatedPair() for _ in range(4)]
        self._accumulated_samples = 0
