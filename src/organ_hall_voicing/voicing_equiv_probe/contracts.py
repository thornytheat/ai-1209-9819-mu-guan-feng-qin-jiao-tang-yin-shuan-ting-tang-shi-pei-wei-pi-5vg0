"""Data contracts for parity invariance, fault replay, and memory scaling probes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeEvaluationSnapshot:
    """Reduced voicing state captured under one execution partitioning strategy."""

    mode_name: str
    active_stops: int
    score_total: float
    hall_mean_score: float
    weights_tuple: tuple[float, float, float, float]
    softmax_checksum: float
    weight_total: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "mode_name": self.mode_name,
            "active_stops": self.active_stops,
            "score_total": self.score_total,
            "hall_mean_score": self.hall_mean_score,
            "weights": list(self.weights_tuple),
            "softmax_checksum": self.softmax_checksum,
            "weight_total": self.weight_total,
        }


@dataclass(frozen=True)
class ParityProbeReport:
    """Cross-mode invariance comparison across single, micro, full, shuffled, zone, padded."""

    passed: bool
    tolerance: float
    max_score_drift: float
    max_weight_drift: float
    baseline_mode: str
    snapshots: tuple[ModeEvaluationSnapshot, ...]
    max_weight_pair_drift: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "max_score_drift": self.max_score_drift,
            "max_weight_drift": self.max_weight_drift,
            "max_weight_pair_drift": self.max_weight_pair_drift,
            "baseline_mode": self.baseline_mode,
            "snapshots": [s.to_dict() for s in self.snapshots],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification of late-zone retraction cancellation and rollback policy fencing."""

    retraction_exact_restore: bool
    retraction_drift: float
    stale_accumulator_blocked: bool
    stale_gate_shard_quarantined: bool
    stale_wal_commit_blocked: bool
    policy_version_before: int
    policy_version_after: int

    @property
    def all_passed(self) -> bool:
        return (
            self.retraction_exact_restore
            and self.stale_accumulator_blocked
            and self.stale_gate_shard_quarantined
            and self.stale_wal_commit_blocked
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "all_passed": self.all_passed,
            "retraction_exact_restore": self.retraction_exact_restore,
            "retraction_drift": self.retraction_drift,
            "stale_accumulator_blocked": self.stale_accumulator_blocked,
            "stale_gate_shard_quarantined": self.stale_gate_shard_quarantined,
            "stale_wal_commit_blocked": self.stale_wal_commit_blocked,
            "policy_version_before": self.policy_version_before,
            "policy_version_after": self.policy_version_after,
        }


@dataclass(frozen=True)
class MemoryProbeReport:
    """Tracemalloc peak memory comparison verifying bounded O(N) scaling."""

    small_n: int
    large_n: int
    small_peak_kb: float
    large_peak_kb: float
    scale_factor: float
    peak_growth_ratio: float
    linear_bounded: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "small_n": self.small_n,
            "large_n": self.large_n,
            "small_peak_kb": round(self.small_peak_kb, 3),
            "large_peak_kb": round(self.large_peak_kb, 3),
            "scale_factor": round(self.scale_factor, 3),
            "peak_growth_ratio": round(self.peak_growth_ratio, 3),
            "linear_bounded": self.linear_bounded,
        }
