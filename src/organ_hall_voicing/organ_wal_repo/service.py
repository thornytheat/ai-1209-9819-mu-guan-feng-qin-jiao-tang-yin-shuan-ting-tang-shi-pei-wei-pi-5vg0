"""SQLite WAL ledger with BEGIN IMMEDIATE concurrency, dedupe, retraction, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time

from organ_hall_voicing.rank_pipe_reduce.contracts import CompensatedPair
from organ_hall_voicing.rank_pipe_reduce.service import merge_pairs, sub_pairs
from organ_hall_voicing.voicing_weight_acc.contracts import VoicingWeights
from .contracts import (
    CommitBatchRequest,
    CommitNotFoundError,
    CommitReceipt,
    EchoHoldRecord,
    HallSnapshot,
    IdempotencyConflictError,
    OrganRevisionRecord,
    PolicyFenceError,
    RetractionReceipt,
    RevisionConflictError,
    RevisionNotFoundError,
    RollbackReceipt,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS organ_revisions ("
    "hall_id TEXT NOT NULL, revision_id INTEGER NOT NULL, policy_version INTEGER NOT NULL, "
    "tuning_pass INTEGER NOT NULL, weights_json TEXT NOT NULL, score_hi REAL NOT NULL, "
    "score_lo REAL NOT NULL, weight_hi REAL NOT NULL, weight_lo REAL NOT NULL, "
    "active_stop_count INTEGER NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL, "
    "PRIMARY KEY (hall_id, revision_id));"
    "CREATE TABLE IF NOT EXISTS hall_commits ("
    "batch_key TEXT PRIMARY KEY, hall_id TEXT NOT NULL, zone_scope TEXT NOT NULL, "
    "revision_id INTEGER NOT NULL, policy_version INTEGER NOT NULL, expected_revision INTEGER NOT NULL, "
    "delta_score_hi REAL NOT NULL, delta_score_lo REAL NOT NULL, delta_weight_hi REAL NOT NULL, "
    "delta_weight_lo REAL NOT NULL, delta_stop_count INTEGER NOT NULL, status TEXT NOT NULL, "
    "payload_hash TEXT NOT NULL, created_at REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS echo_holds ("
    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, hall_id TEXT NOT NULL, "
    "zone_id TEXT NOT NULL, policy_version INTEGER NOT NULL, reason TEXT NOT NULL, "
    "severity_score REAL NOT NULL, created_at REAL NOT NULL);"
)

INSERT_REV_SQL = (
    "INSERT INTO organ_revisions (hall_id, revision_id, policy_version, tuning_pass, "
    "weights_json, score_hi, score_lo, weight_hi, weight_lo, active_stop_count, status, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)"
)


class OrganWalRepository:
    """Thread-safe SQLite WAL store for organ voicing revisions and shard holds."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for pragma in (
                "PRAGMA journal_mode=WAL;",
                "PRAGMA synchronous=NORMAL;",
                "PRAGMA foreign_keys=ON;",
                "PRAGMA busy_timeout=5000;",
            ):
                self._conn.execute(pragma)
            self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def _row_to_revision(self, row: sqlite3.Row) -> OrganRevisionRecord:
        return OrganRevisionRecord(
            hall_id=str(row["hall_id"]),
            revision_id=int(row["revision_id"]),
            policy_version=int(row["policy_version"]),
            tuning_pass=int(row["tuning_pass"]),
            weights=VoicingWeights.from_dict(json.loads(str(row["weights_json"]))),
            score_pair=CompensatedPair(float(row["score_hi"]), float(row["score_lo"])),
            weight_pair=CompensatedPair(float(row["weight_hi"]), float(row["weight_lo"])),
            active_stop_count=int(row["active_stop_count"]),
            status=str(row["status"]),
            created_at=float(row["created_at"]),
        )

    def _insert_revision_locked(
        self,
        hall_id: str,
        revision_id: int,
        policy_version: int,
        tuning_pass: int,
        weights: VoicingWeights,
        score_pair: CompensatedPair,
        weight_pair: CompensatedPair,
        active_stops: int,
        now: float,
    ) -> None:
        self._conn.execute(
            INSERT_REV_SQL,
            (
                hall_id, revision_id, policy_version, tuning_pass,
                json.dumps(weights.to_dict()), score_pair.hi, score_pair.lo,
                weight_pair.hi, weight_pair.lo, active_stops, now,
            ),
        )

    def _ensure_genesis_locked(
        self,
        hall_id: str,
        initial_weights: VoicingWeights | None = None,
        policy_version: int = 1,
    ) -> OrganRevisionRecord:
        row = self._conn.execute(
            "SELECT * FROM organ_revisions WHERE hall_id = ? AND status = 'ACTIVE' ORDER BY revision_id DESC LIMIT 1",
            (hall_id,),
        ).fetchone()
        if row is not None:
            return self._row_to_revision(row)
        now = time.time()
        weights = initial_weights or VoicingWeights()
        self._insert_revision_locked(hall_id, 0, policy_version, 0, weights, CompensatedPair(), CompensatedPair(), 0, now)
        return OrganRevisionRecord(hall_id, 0, policy_version, 0, weights, CompensatedPair(), CompensatedPair(), 0, "ACTIVE", now)

    def ensure_hall(
        self,
        hall_id: str,
        initial_weights: VoicingWeights | None = None,
        policy_version: int = 1,
    ) -> OrganRevisionRecord:
        """Ensure genesis revision 0 exists for a hall."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                rev = self._ensure_genesis_locked(hall_id, initial_weights, policy_version)
                self._conn.execute("COMMIT;")
                return rev
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_latest_revision(self, hall_id: str, auto_init: bool = False) -> OrganRevisionRecord:
        """Return latest ACTIVE revision for a hall."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM organ_revisions WHERE hall_id = ? AND status = 'ACTIVE' ORDER BY revision_id DESC LIMIT 1",
                (hall_id,),
            ).fetchone()
            if row is not None:
                return self._row_to_revision(row)
            if auto_init:
                return self.ensure_hall(hall_id)
            raise RevisionNotFoundError(f"No revisions found for hall '{hall_id}'")

    def list_revisions(self, hall_id: str) -> list[OrganRevisionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM organ_revisions WHERE hall_id = ? ORDER BY revision_id ASC",
                (hall_id,),
            ).fetchall()
            return [self._row_to_revision(r) for r in rows]

    def list_echo_holds(self, hall_id: str) -> list[EchoHoldRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM echo_holds WHERE hall_id = ? ORDER BY hold_id ASC",
                (hall_id,),
            ).fetchall()
            return [
                EchoHoldRecord(
                    int(r["hold_id"]), str(r["batch_key"]), str(r["hall_id"]), str(r["zone_id"]),
                    int(r["policy_version"]), str(r["reason"]), float(r["severity_score"]), float(r["created_at"]),
                )
                for r in rows
            ]

    def get_hall_snapshot(self, hall_id: str) -> HallSnapshot:
        """Read latest checkpoint, full revision ledger, and holds atomically.

        The three SELECTs run inside one explicit read transaction so SQLite
        pins a single WAL snapshot: a concurrent rollback or survey commit
        can never make the returned ``latest`` checkpoint and the revision
        history / isolation holds originate from different versions.
        """
        with self._lock:
            self._conn.execute("BEGIN;")
            try:
                latest_row = self._conn.execute(
                    "SELECT * FROM organ_revisions WHERE hall_id = ? AND status = 'ACTIVE' "
                    "ORDER BY revision_id DESC LIMIT 1",
                    (hall_id,),
                ).fetchone()
                revision_rows = self._conn.execute(
                    "SELECT * FROM organ_revisions WHERE hall_id = ? ORDER BY revision_id ASC",
                    (hall_id,),
                ).fetchall()
                hold_rows = self._conn.execute(
                    "SELECT * FROM echo_holds WHERE hall_id = ? ORDER BY hold_id ASC",
                    (hall_id,),
                ).fetchall()
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

        latest = self._row_to_revision(latest_row) if latest_row is not None else None
        revisions = [self._row_to_revision(row) for row in revision_rows]
        holds = [
            EchoHoldRecord(
                int(r["hold_id"]), str(r["batch_key"]), str(r["hall_id"]), str(r["zone_id"]),
                int(r["policy_version"]), str(r["reason"]), float(r["severity_score"]),
                float(r["created_at"]),
            )
            for r in hold_rows
        ]
        return HallSnapshot(hall_id=hall_id, latest=latest, revisions=revisions, echo_holds=holds)

    def commit_batch(self, request: CommitBatchRequest) -> CommitReceipt:
        """Atomically commit a voicing batch with idempotency and optimistic fencing."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM hall_commits WHERE batch_key = ?", (request.batch_key,)
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) != request.payload_hash:
                        raise IdempotencyConflictError(f"Batch key '{request.batch_key}' payload mismatch")
                    rev_row = self._conn.execute(
                        "SELECT * FROM organ_revisions WHERE hall_id = ? AND revision_id = ?",
                        (str(existing["hall_id"]), int(existing["revision_id"])),
                    ).fetchone()
                    self._conn.execute("COMMIT;")
                    rev = self._row_to_revision(rev_row)
                    return CommitReceipt(request.batch_key, rev.hall_id, rev.revision_id, rev.policy_version, True, rev.score_pair, rev.active_stop_count, 0)

                latest = self._ensure_genesis_locked(
                    request.hall_id,
                    policy_version=request.policy_version if request.expected_revision == 0 else 1,
                )
                if request.expected_revision != latest.revision_id:
                    raise RevisionConflictError(f"Expected rev {request.expected_revision}, latest {latest.revision_id}")
                if request.policy_version != latest.policy_version:
                    raise PolicyFenceError(f"Commit policy {request.policy_version} != active {latest.policy_version}")

                next_rev = latest.revision_id + 1
                merged_score = merge_pairs(latest.score_pair, request.delta_score_pair)
                merged_weight = merge_pairs(latest.weight_pair, request.delta_weight_pair)
                next_stops = latest.active_stop_count + request.delta_stop_count
                now = time.time()

                self._insert_revision_locked(
                    request.hall_id, next_rev, latest.policy_version, request.tuning_pass,
                    request.weights_after, merged_score, merged_weight, next_stops, now,
                )
                self._conn.execute(
                    "INSERT INTO hall_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)",
                    (
                        request.batch_key, request.hall_id, request.zone_scope, next_rev,
                        latest.policy_version, request.expected_revision, request.delta_score_pair.hi,
                        request.delta_score_pair.lo, request.delta_weight_pair.hi, request.delta_weight_pair.lo,
                        request.delta_stop_count, request.payload_hash, now,
                    ),
                )
                for verdict in request.quarantined_verdicts:
                    self._conn.execute(
                        "INSERT INTO echo_holds (batch_key, hall_id, zone_id, policy_version, reason, severity_score, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (request.batch_key, request.hall_id, verdict.zone_id, verdict.policy_version, verdict.reason, verdict.severity_score, now),
                    )
                self._conn.execute("COMMIT;")
                return CommitReceipt(
                    request.batch_key, request.hall_id, next_rev, latest.policy_version,
                    False, merged_score, next_stops, len(request.quarantined_verdicts),
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def retract_batch(self, hall_id: str, batch_key: str, reason: str = "late_zone_retraction") -> RetractionReceipt:
        """Cancel a previously committed batch via exact compensated subtraction."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT * FROM hall_commits WHERE hall_id = ? AND batch_key = ?", (hall_id, batch_key)
                ).fetchone()
                if row is None:
                    raise CommitNotFoundError(f"Batch '{batch_key}' not found in hall '{hall_id}'")
                latest = self._ensure_genesis_locked(hall_id)
                status = str(row["status"])
                if status == "RETRACTED":
                    self._conn.execute("COMMIT;")
                    return RetractionReceipt(batch_key, hall_id, latest.revision_id, latest.policy_version, True, latest.score_pair, latest.active_stop_count, reason)
                if status == "ROLLED_BACK":
                    raise RevisionConflictError(f"Batch '{batch_key}' already invalidated by rollback")

                delta_score = CompensatedPair(float(row["delta_score_hi"]), float(row["delta_score_lo"]))
                delta_weight = CompensatedPair(float(row["delta_weight_hi"]), float(row["delta_weight_lo"]))
                next_stops = max(0, latest.active_stop_count - int(row["delta_stop_count"]))
                next_score = CompensatedPair() if next_stops == 0 else sub_pairs(latest.score_pair, delta_score)
                next_weight = CompensatedPair() if next_stops == 0 else sub_pairs(latest.weight_pair, delta_weight)
                next_rev = latest.revision_id + 1
                self._conn.execute("UPDATE hall_commits SET status = 'RETRACTED' WHERE batch_key = ?", (batch_key,))
                self._insert_revision_locked(
                    hall_id, next_rev, latest.policy_version, latest.tuning_pass,
                    latest.weights, next_score, next_weight, next_stops, time.time(),
                )
                self._conn.execute("COMMIT;")
                return RetractionReceipt(batch_key, hall_id, next_rev, latest.policy_version, False, next_score, next_stops, reason)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def rollback_to_revision(self, hall_id: str, target_revision_id: int) -> RollbackReceipt:
        """Roll back to target revision and increment policy_version to fence stale workers."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                latest_row = self._conn.execute(
                    "SELECT * FROM organ_revisions WHERE hall_id = ? AND status = 'ACTIVE' ORDER BY revision_id DESC LIMIT 1",
                    (hall_id,),
                ).fetchone()
                if latest_row is None:
                    raise RevisionNotFoundError(f"Hall '{hall_id}' has no active revisions")
                latest = self._row_to_revision(latest_row)
                target_row = self._conn.execute(
                    "SELECT * FROM organ_revisions WHERE hall_id = ? AND revision_id = ?",
                    (hall_id, target_revision_id),
                ).fetchone()
                if target_row is None:
                    raise RevisionNotFoundError(f"Target revision {target_revision_id} not found")
                target = self._row_to_revision(target_row)
                if target.revision_id > latest.revision_id:
                    raise RevisionConflictError("Cannot roll back to a future revision")

                rolled = int(
                    self._conn.execute(
                        "UPDATE hall_commits SET status = 'ROLLED_BACK' WHERE hall_id = ? AND revision_id > ? AND status = 'COMMITTED'",
                        (hall_id, target.revision_id),
                    ).rowcount
                )
                self._conn.execute(
                    "UPDATE organ_revisions SET status = 'ROLLED_BACK' WHERE hall_id = ? AND revision_id > ? AND status = 'ACTIVE'",
                    (hall_id, target.revision_id),
                )
                new_rev = latest.revision_id + 1
                new_policy = latest.policy_version + 1
                self._insert_revision_locked(
                    hall_id, new_rev, new_policy, target.tuning_pass, target.weights,
                    target.score_pair, target.weight_pair, target.active_stop_count, time.time(),
                )
                self._conn.execute("COMMIT;")
                return RollbackReceipt(
                    hall_id, target.revision_id, new_rev, latest.policy_version, new_policy,
                    target.tuning_pass, target.weights, target.score_pair, rolled,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
