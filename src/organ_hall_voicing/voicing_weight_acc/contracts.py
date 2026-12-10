"""Data contracts for micro-batch voicing gradient accumulation and policy fencing."""

from __future__ import annotations

from dataclasses import dataclass
import math


class StalePolicyFenceError(RuntimeError):
    """Raised when a micro-batch targets a superseded voicing policy version."""

    def __init__(self, expected_policy: int, received_policy: int) -> None:
        super().__init__(
            f"Stale voicing policy {received_policy}; active fenced policy is {expected_policy}"
        )
        self.expected_policy = expected_policy
        self.received_policy = received_policy


@dataclass(frozen=True)
class VoicingWeights:
    """Acoustic-fit ranking weight vector across four organ voicing dimensions."""

    rt60_fit: float = 0.40
    pressure_fit: float = 0.25
    brightness_fit: float = 0.25
    hall_bias: float = 0.50

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.rt60_fit, self.pressure_fit, self.brightness_fit, self.hall_bias)

    @classmethod
    def from_tuple(cls, vals: tuple[float, float, float, float]) -> "VoicingWeights":
        return cls(
            rt60_fit=float(vals[0]),
            pressure_fit=float(vals[1]),
            brightness_fit=float(vals[2]),
            hall_bias=float(vals[3]),
        )

    @classmethod
    def from_dict(cls, payload: dict[str, float]) -> "VoicingWeights":
        return cls(
            rt60_fit=float(payload.get("rt60_fit", 0.40)),
            pressure_fit=float(payload.get("pressure_fit", 0.25)),
            brightness_fit=float(payload.get("brightness_fit", 0.25)),
            hall_bias=float(payload.get("hall_bias", 0.50)),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "rt60_fit": self.rt60_fit,
            "pressure_fit": self.pressure_fit,
            "brightness_fit": self.brightness_fit,
            "hall_bias": self.hall_bias,
        }

    def is_finite(self) -> bool:
        return all(math.isfinite(v) for v in self.as_tuple())


@dataclass(frozen=True)
class VoicingAccConfig:
    """Hyperparameters for gradient clipping and tuning-pass learning rate decay."""

    base_lr: float = 0.08
    decay_rate: float = 0.92
    min_lr: float = 0.005
    max_grad_norm: float = 1.5
    l2_weight_decay: float = 1e-4


@dataclass(frozen=True)
class WeightStepReceipt:
    """Immutable audit record emitted after applying an accumulated gradient step."""

    policy_version: int
    tuning_pass_before: int
    tuning_pass_after: int
    accumulated_samples: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    weights_after: VoicingWeights

    def to_dict(self) -> dict[str, object]:
        return {
            "policy_version": self.policy_version,
            "tuning_pass_before": self.tuning_pass_before,
            "tuning_pass_after": self.tuning_pass_after,
            "accumulated_samples": self.accumulated_samples,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "weights_after": self.weights_after.to_dict(),
        }
