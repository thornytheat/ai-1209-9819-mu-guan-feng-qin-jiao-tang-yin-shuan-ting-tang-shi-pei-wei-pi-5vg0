"""Tests for organ_wal_repo WAL mode, optimistic concurrency, dedupe, retraction, rollback."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

from organ_hall_voicing.echo_outlier_gate.contracts import EchoGateVerdict
from organ_hall_voicing.organ_wal_repo import (
    CommitBatchRequest,
    IdempotencyConflictError,
    OrganWalRepository,
    PolicyFenceError,
    RevisionConflictError,
)
from organ_hall_voicing.rank_pipe_reduce.contracts import CompensatedPair
from organ_hall_voicing.voicing_weight_acc.contracts import VoicingWeights


def _req(
    batch_key: str,
    expected_revision: int,
    score: float,
    policy_version: int = 1,
    stops: int = 3,
    payload_seed: str | None = None,
    holds: tuple[EchoGateVerdict, ...] = (),
) -> CommitBatchRequest:
    digest = hashlib.sha256((payload_seed or batch_key).encode("utf-8")).hexdigest()
    return CommitBatchRequest(
        batch_key=batch_key,
        hall_id="st_aurelia",
        zone_scope="nave_west",
        expected_revision=expected_revision,
        policy_version=policy_version,
        tuning_pass=expected_revision + 1,
        weights_after=VoicingWeights(0.4 + 0.01 * expected_revision, 0.25, 0.25, 0.5),
        delta_score_pair=CompensatedPair(hi=score, lo=0.0),
        delta_weight_pair=CompensatedPair(hi=1.0, lo=0.0),
        delta_stop_count=stops,
        payload_hash=digest,
        quarantined_verdicts=holds,
    )


class TestOrganWalRepo(unittest.TestCase):
    def test_wal_journal_mode_enabled_on_file_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "organ.db")
            repo = OrganWalRepository(db_file)
            try:
                self.assertEqual(repo.journal_mode(), "wal")
                rev = repo.ensure_hall("st_aurelia")
                self.assertEqual(rev.revision_id, 0)
            finally:
                repo.close()

    def test_idempotent_batch_dedupe_and_payload_conflict(self) -> None:
        repo = OrganWalRepository(":memory:")
        try:
            first = repo.commit_batch(_req("batch_1", expected_revision=0, score=2.5))
            dup = repo.commit_batch(_req("batch_1", expected_revision=0, score=2.5))
            self.assertFalse(first.deduplicated)
            self.assertTrue(dup.deduplicated)
            self.assertEqual(dup.revision_id, first.revision_id)
            self.assertEqual(repo.get_latest_revision("st_aurelia").active_stop_count, 3)

            with self.assertRaises(IdempotencyConflictError):
                repo.commit_batch(_req("batch_1", expected_revision=0, score=9.9, payload_seed="mutated"))
        finally:
            repo.close()

    def test_optimistic_concurrency_rejects_stale_expected_revision(self) -> None:
        repo = OrganWalRepository(":memory:")
        try:
            repo.commit_batch(_req("b1", expected_revision=0, score=1.5))
            with self.assertRaises(RevisionConflictError):
                repo.commit_batch(_req("b2_stale", expected_revision=0, score=2.0))
        finally:
            repo.close()

    def test_late_zone_retraction_cancels_exact_score_and_is_idempotent(self) -> None:
        repo = OrganWalRepository(":memory:")
        try:
            r1 = repo.commit_batch(_req("b1", expected_revision=0, score=1000.125, stops=4))
            repo.commit_batch(_req("b2", expected_revision=1, score=0.375, stops=2))

            ret1 = repo.retract_batch("st_aurelia", "b2", reason="late_echo_correction")
            self.assertFalse(ret1.already_retracted)
            self.assertEqual(ret1.active_stop_count_after, 4)
            self.assertAlmostEqual(ret1.score_pair_after.value, r1.score_pair.value, places=12)

            ret2 = repo.retract_batch("st_aurelia", "b2", reason="duplicate_retry")
            self.assertTrue(ret2.already_retracted)
            self.assertEqual(ret2.new_revision_id, ret1.new_revision_id)
        finally:
            repo.close()

    def test_rollback_restores_target_and_fences_old_policy_version(self) -> None:
        repo = OrganWalRepository(":memory:")
        try:
            r1 = repo.commit_batch(_req("b1", expected_revision=0, score=4.25, stops=3))
            repo.commit_batch(_req("b2", expected_revision=1, score=7.75, stops=5))

            rb = repo.rollback_to_revision("st_aurelia", target_revision_id=1)
            self.assertEqual(rb.restored_from_revision, 1)
            self.assertEqual(rb.new_policy_version, 2)
            self.assertEqual(rb.rolled_back_commits, 1)
            self.assertAlmostEqual(rb.restored_score_pair.value, r1.score_pair.value, places=12)

            with self.assertRaises(PolicyFenceError):
                repo.commit_batch(
                    _req("b3_old_policy", expected_revision=rb.new_revision_id, score=1.0, policy_version=1)
                )

            r3 = repo.commit_batch(
                _req("b3_new_policy", expected_revision=rb.new_revision_id, score=1.0, policy_version=2)
            )
            self.assertEqual(r3.policy_version, 2)
        finally:
            repo.close()

    def test_echo_holds_persisted_on_commit(self) -> None:
        repo = OrganWalRepository(":memory:")
        try:
            hold = EchoGateVerdict(
                shard_id="zone:crypt_alcove",
                zone_id="crypt_alcove",
                policy_version=1,
                accepted=False,
                quarantined=True,
                attenuation_factor=0.0,
                severity_score=7.4,
                reason="FLUTTER_ECHO_PEAK",
            )
            receipt = repo.commit_batch(_req("b_hold", expected_revision=0, score=2.0, holds=(hold,)))
            self.assertEqual(receipt.quarantined_saved, 1)
            holds = repo.list_echo_holds("st_aurelia")
            self.assertEqual(len(holds), 1)
            self.assertEqual(holds[0].zone_id, "crypt_alcove")
            self.assertEqual(holds[0].reason, "FLUTTER_ECHO_PEAK")
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
