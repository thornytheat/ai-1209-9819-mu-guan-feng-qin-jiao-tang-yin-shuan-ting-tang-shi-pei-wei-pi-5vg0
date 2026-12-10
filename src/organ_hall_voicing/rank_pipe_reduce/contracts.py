"""Data contracts for compensated pair arithmetic and acoustic shard summaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CompensatedPair:
    """Error-free double-component accumulator preserving low-order rounding residue."""

    hi: float = 0.0
    lo: float = 0.0

    @property
    def value(self) -> float:
        """Collapse compensated components into the nearest IEEE-754 float."""
        return self.hi + self.lo

    def negated(self) -> "CompensatedPair":
        return CompensatedPair(hi=-self.hi, lo=-self.lo)

    def to_dict(self) -> dict[str, float]:
        return {"hi": self.hi, "lo": self.lo, "value": self.value}


@dataclass(frozen=True)
class ZoneShardSummary:
    """Reduced acoustic metrics for one nave zone or micro-batch shard."""

    shard_id: str
    zone_id: str
    policy_version: int
    stop_count: int
    score_pair: CompensatedPair
    weight_pair: CompensatedPair
    rt60_z_pair: CompensatedPair
    max_abs_rt60_z: float
    canonical_digest: str

    @property
    def mean_score(self) -> float:
        if self.stop_count <= 0:
            return 0.0
        return self.score_pair.value / float(self.stop_count)

    @property
    def mean_rt60_z(self) -> float:
        if self.stop_count <= 0:
            return 0.0
        return self.rt60_z_pair.value / float(self.stop_count)

    def to_dict(self) -> dict[str, object]:
        return {
            "shard_id": self.shard_id,
            "zone_id": self.zone_id,
            "policy_version": self.policy_version,
            "stop_count": self.stop_count,
            "score_hi": self.score_pair.hi,
            "score_lo": self.score_pair.lo,
            "score_total": self.score_pair.value,
            "weight_hi": self.weight_pair.hi,
            "weight_lo": self.weight_pair.lo,
            "weight_total": self.weight_pair.value,
            "mean_score": self.mean_score,
            "max_abs_rt60_z": self.max_abs_rt60_z,
            "canonical_digest": self.canonical_digest,
        }


@dataclass(frozen=True)
class HallAggregateState:
    """Hall-wide reduced voicing state merged across zone shards."""

    hall_id: str
    policy_version: int
    active_stop_count: int
    shard_count: int
    score_pair: CompensatedPair
    weight_pair: CompensatedPair
    rt60_z_pair: CompensatedPair
    included_shard_ids: tuple[str, ...]

    @property
    def hall_mean_score(self) -> float:
        if self.active_stop_count <= 0:
            return 0.0
        return self.score_pair.value / float(self.active_stop_count)

    def to_dict(self) -> dict[str, object]:
        return {
            "hall_id": self.hall_id,
            "policy_version": self.policy_version,
            "active_stop_count": self.active_stop_count,
            "shard_count": self.shard_count,
            "score_hi": self.score_pair.hi,
            "score_lo": self.score_pair.lo,
            "score_total": self.score_pair.value,
            "weight_hi": self.weight_pair.hi,
            "weight_lo": self.weight_pair.lo,
            "hall_mean_score": self.hall_mean_score,
            "included_shard_ids": list(self.included_shard_ids),
        }
