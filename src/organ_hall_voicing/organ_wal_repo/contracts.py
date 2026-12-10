"""Data contracts and concurrency exceptions for the SQLite WAL voicing ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from organ_hall_voicing.echo_outlier_gate.contracts import EchoGateVerdict
from organ_hall_voicing.rank_pipe_reduce.contracts import CompensatedPair
from organ_hall_voicing.voicing_weight_acc.contracts import VoicingWeights


class RevisionConflictError(RuntimeError):
    """Raised on optimistic concurrency mismatch during BEGIN IMMEDIATE commit."""


class PolicyFenceError(RuntimeError):
    """Raised when a commit carries a stale voicing policy version."""


class IdempotencyConflictError(RuntimeError):
    """Raised when a duplicate batch_key arrives with a different payload digest."""


class RevisionNotFoundError(KeyError):
    """Raised when a requested hall revision does not exist."""


class CommitNotFoundError(KeyError):
    """Raised when a batch_key to retract is not found."""


@dataclass(frozen=True)
class OrganRevisionRecord:
    """Persisted checkpoint snapshot in organ_revisions."""

    hall_id: str
    revision_id: int
    policy_version: int
    tuning_pass: int
    weights: VoicingWeights
    score_pair: CompensatedPair
    weight_pair: CompensatedPair
    active_stop_count: int
    status: str
    created_at: float

    def to_dict(self) -> dict[str, object]:
        return {
            "hall_id": self.hall_id, "revision_id": self.revision_id,
            "policy_version": self.policy_version, "tuning_pass": self.tuning_pass,
            "weights": self.weights.to_dict(), "score_hi": self.score_pair.hi,
            "score_lo": self.score_pair.lo, "score_total": self.score_pair.value,
            "weight_hi": self.weight_pair.hi, "weight_lo": self.weight_pair.lo,
            "active_stop_count": self.active_stop_count, "status": self.status,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class EchoHoldRecord:
    """Quarantined outlier shard audit entry persisted in echo_holds."""

    hold_id: int
    batch_key: str
    hall_id: str
    zone_id: str
    policy_version: int
    reason: str
    severity_score: float
    created_at: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class HallSnapshot:
    """Point-in-time coherent read of one hall's checkpoint, ledger, and holds.

    All three collections are read inside a single SQLite read transaction so
    concurrent rollback/commit writers cannot mix an ``latest`` checkpoint from
    one version with revision history or isolation holds from another.
    """

    hall_id: str
    latest: OrganRevisionRecord | None
    revisions: list[OrganRevisionRecord]
    echo_holds: list[EchoHoldRecord]

    def to_dict(self) -> dict[str, object]:
        return {
            "hall_id": self.hall_id,
            "latest": self.latest.to_dict() if self.latest is not None else None,
            "revisions": [r.to_dict() for r in self.revisions],
            "echo_holds": [h.to_dict() for h in self.echo_holds],
        }


@dataclass(frozen=True)
class CommitBatchRequest:
    """Atomic commit payload for a hall voicing batch."""

    batch_key: str
    hall_id: str
    zone_scope: str
    expected_revision: int
    policy_version: int
    tuning_pass: int
    weights_after: VoicingWeights
    delta_score_pair: CompensatedPair
    delta_weight_pair: CompensatedPair
    delta_stop_count: int
    payload_hash: str
    quarantined_verdicts: tuple[EchoGateVerdict, ...] = ()


@dataclass(frozen=True)
class CommitReceipt:
    """Result returned by OrganWalRepository.commit_batch."""

    batch_key: str
    hall_id: str
    revision_id: int
    policy_version: int
    deduplicated: bool
    score_pair: CompensatedPair
    active_stop_count: int
    quarantined_saved: int

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key, "hall_id": self.hall_id,
            "revision_id": self.revision_id, "policy_version": self.policy_version,
            "deduplicated": self.deduplicated, "score_hi": self.score_pair.hi,
            "score_lo": self.score_pair.lo, "score_total": self.score_pair.value,
            "active_stop_count": self.active_stop_count, "quarantined_saved": self.quarantined_saved,
        }


@dataclass(frozen=True)
class RetractionReceipt:
    """Result returned after exact late-zone batch retraction."""

    batch_key: str
    hall_id: str
    new_revision_id: int
    policy_version: int
    already_retracted: bool
    score_pair_after: CompensatedPair
    active_stop_count_after: int
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key, "hall_id": self.hall_id,
            "new_revision_id": self.new_revision_id, "policy_version": self.policy_version,
            "already_retracted": self.already_retracted, "score_hi": self.score_pair_after.hi,
            "score_lo": self.score_pair_after.lo, "score_total": self.score_pair_after.value,
            "active_stop_count_after": self.active_stop_count_after, "reason": self.reason,
        }


@dataclass(frozen=True)
class RollbackReceipt:
    """Result returned after rolling back to an earlier revision with new fencing."""

    hall_id: str
    restored_from_revision: int
    new_revision_id: int
    previous_policy_version: int
    new_policy_version: int
    restored_tuning_pass: int
    restored_weights: VoicingWeights
    restored_score_pair: CompensatedPair
    rolled_back_commits: int

    def to_dict(self) -> dict[str, object]:
        return {
            "hall_id": self.hall_id, "restored_from_revision": self.restored_from_revision,
            "new_revision_id": self.new_revision_id,
            "previous_policy_version": self.previous_policy_version,
            "new_policy_version": self.new_policy_version,
            "restored_tuning_pass": self.restored_tuning_pass,
            "restored_weights": self.restored_weights.to_dict(),
            "score_hi": self.restored_score_pair.hi, "score_lo": self.restored_score_pair.lo,
            "score_total": self.restored_score_pair.value,
            "rolled_back_commits": self.rolled_back_commits,
        }
