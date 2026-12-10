"""Data contracts for acoustic flutter-echo / dead-zone shard gating."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EchoGateConfig:
    """Thresholds for flutter-echo attenuation, quarantine, and softmax scaling."""

    attenuate_mad_threshold: float = 2.5
    quarantine_mad_threshold: float = 4.5
    max_abs_rt60_z_quarantine: float = 4.0
    dead_zone_score_floor: float = -2.5
    min_attenuation_factor: float = 0.25
    softmax_temperature: float = 1.0
    mad_floor: float = 1e-6


@dataclass(frozen=True)
class EchoGateVerdict:
    """Gate decision for a single nave zone shard."""

    shard_id: str
    zone_id: str
    policy_version: int
    accepted: bool
    quarantined: bool
    attenuation_factor: float
    severity_score: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "shard_id": self.shard_id,
            "zone_id": self.zone_id,
            "policy_version": self.policy_version,
            "accepted": self.accepted,
            "quarantined": self.quarantined,
            "attenuation_factor": self.attenuation_factor,
            "severity_score": self.severity_score,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class HallGateDecision:
    """Aggregated gating output with normalized softmax weights for surviving shards."""

    active_policy_version: int
    verdicts: tuple[EchoGateVerdict, ...]
    attenuation_map: dict[str, float]
    softmax_weights: dict[str, float]
    quarantined_shards: tuple[EchoGateVerdict, ...]
    stale_policy_rejected: int

    def to_dict(self) -> dict[str, object]:
        return {
            "active_policy_version": self.active_policy_version,
            "verdicts": [v.to_dict() for v in self.verdicts],
            "attenuation_map": dict(self.attenuation_map),
            "softmax_weights": dict(self.softmax_weights),
            "quarantined_count": len(self.quarantined_shards),
            "stale_policy_rejected": self.stale_policy_rejected,
        }
