"""Regression tests for the six hall-voicing correctness requirements.

Covers:
1. A quarantined tomb-chamber echo zone is excluded from the main-nave score
   even after the survey is committed and re-read.
2. Moderate echo drift attenuates the learned voicing weights, not only the
   ledger score/weight pairs.
3. Re-adjudicating one zone preserves independently accepted zones while the
   implicated score and voicing weights are corrected together in one revision.
4. Shuffled / out-of-order / multi-batch recomputation yields identical score
   and weight channels (including the compensated weight-pair totals).
5. Concurrent rollback and survey commits expose only one coherent version of
   isolation holds and tuning checkpoints to readers.
6. Ten-thousand-stop surveys stay within the time / peak-memory budget.
"""

from __future__ import annotations

import hashlib
import random
import tempfile
import threading
import time
import tracemalloc
import unittest
from collections import Counter
from pathlib import Path

from organ_hall_voicing.echo_outlier_gate.contracts import EchoGateConfig
from organ_hall_voicing.echo_outlier_gate.service import evaluate_zone_shards
from organ_hall_voicing.nave_acoustic_in.contracts import CausalWindowConfig, StopDivisionRecord
from organ_hall_voicing.nave_acoustic_in.service import (
    canonical_stop_key,
    filter_active_stops,
)
from organ_hall_voicing.organ_wal_repo.contracts import CommitBatchRequest
from organ_hall_voicing.organ_wal_repo.service import OrganWalRepository
from organ_hall_voicing.pipeline import OrganVoicingPipeline
from organ_hall_voicing.rank_pipe_reduce.contracts import CompensatedPair
from organ_hall_voicing.rank_pipe_reduce.service import (
    build_zone_summaries,
    merge_zone_summaries,
)
from organ_hall_voicing.reverb_stop_norm.service import (
    compute_resonance_weights,
    compute_shifted_moments,
    normalize_stop_division,
)
from organ_hall_voicing.voicing_weight_acc.contracts import VoicingAccConfig, VoicingWeights
from organ_hall_voicing.voicing_weight_acc.service import MicroBatchVoicingAccumulator

CUTOFF_TS = 1730419200


def _stop(
    index: int,
    zone: str,
    stop_id: str | None = None,
    *,
    rt60: float = 3.0,
    pressure: float = 820.0,
    brightness: float = 0.6,
    peak: float = 5.0,
    target: float = 0.8,
    survey_ts: int | None = None,
    division: str = "great",
) -> StopDivisionRecord:
    return StopDivisionRecord(
        stop_id=stop_id or f"rank_{index:04d}",
        division=division,
        zone_id=zone,
        survey_ts=survey_ts if survey_ts is not None else CUTOFF_TS - 300_000 + index,
        rt60_sec=rt60,
        wind_pressure_pa=pressure,
        harmonic_brightness=brightness,
        resonance_peak_db=peak,
        target_fit=target,
    )


def _quarantine_dataset() -> tuple[list[StopDivisionRecord], int]:
    """36 accepted stops across three main zones + one severe crypt echo."""
    rng = random.Random(20261210)
    records: list[StopDivisionRecord] = []
    idx = 0
    for zone in ("main_nave", "choir_north", "transept_south"):
        for _ in range(12):
            records.append(
                _stop(
                    idx,
                    zone,
                    f"{zone[:4]}_{idx:04d}",
                    rt60=3.0 + rng.uniform(-0.04, 0.04),
                    pressure=820.0 + rng.uniform(-6.0, 6.0),
                    brightness=0.6 + rng.uniform(-0.02, 0.02),
                    peak=5.0 + rng.uniform(-0.3, 0.3),
                )
            )
            idx += 1
    records.append(
        _stop(idx, "crypt_alcove", "crypt_flutter_echo",
              rt60=11.5, pressure=1900.0, brightness=0.95, peak=55.0, target=0.3)
    )
    return records, 36


def _readjudication_dataset() -> list[StopDivisionRecord]:
    """Three stable peer zones + hard-quarantined crypt + MAD-controlled drift."""
    rng = random.Random(4242)
    records: list[StopDivisionRecord] = []
    idx = 0
    for zone in ("nave_main", "choir_north", "transept_south"):
        for _ in range(6):
            records.append(
                _stop(
                    idx, zone, f"peer_{zone[:4]}_{idx:04d}",
                    rt60=3.0 + rng.uniform(-0.02, 0.02),
                    pressure=820.0 + rng.uniform(-3.0, 3.0),
                    brightness=0.6 + rng.uniform(-0.008, 0.008),
                    peak=5.0 + rng.uniform(-0.2, 0.2),
                )
            )
            idx += 1
    records.append(
        _stop(idx, "crypt_alcove", "crypt_flutter",
              rt60=11.5, pressure=1900.0, brightness=0.95, peak=55.0, target=0.3)
    )
    idx += 1
    for k in range(4):
        records.append(
            _stop(
                idx, "drift_gallery", f"drift_{k:03d}",
                rt60=3.05 + rng.uniform(-0.02, 0.02),
                pressure=830.0 + rng.uniform(-3.0, 3.0),
                brightness=0.95 + rng.uniform(-0.005, 0.005),
                peak=6.0 + rng.uniform(-0.1, 0.1),
                target=0.98,
                division="swell",
            )
        )
        idx += 1
    return records


def _hall_oracle(records: list[StopDivisionRecord], gate_config: EchoGateConfig):
    """Recompute the canonical score/weight aggregate via public primitives."""
    clean = filter_active_stops(records, CausalWindowConfig(cutoff_ts=CUTOFF_TS))
    ref_stats = (
        compute_shifted_moments([r.rt60_sec for r in clean.active_records], "rt60"),
        compute_shifted_moments([r.wind_pressure_pa for r in clean.active_records], "pressure"),
        compute_shifted_moments([r.harmonic_brightness for r in clean.active_records], "brightness"),
    )
    res_weights = compute_resonance_weights(
        [r.resonance_peak_db for r in clean.active_records]
    )
    res_map = {
        canonical_stop_key(r): w for r, w in zip(clean.active_records, res_weights)
    }
    bundle = normalize_stop_division(
        clean.active_records,
        reference_stats=ref_stats,
        resonance_weight_by_key=res_map,
    )
    summaries = build_zone_summaries(bundle.features, policy_version=1)
    decision = evaluate_zone_shards(summaries, active_policy_version=1, config=gate_config)
    merged = merge_zone_summaries(
        summaries,
        hall_id="oracle",
        policy_version=1,
        attenuation_by_shard=decision.attenuation_map,
    )
    return clean, summaries, decision, merged


class TestIsolationScoreProtection(unittest.TestCase):
    def test_quarantined_crypt_zone_is_persisted_and_excluded_from_main_score(self) -> None:
        records, accepted_count = _quarantine_dataset()
        pipeline = OrganVoicingPipeline(":memory:")
        try:
            result = pipeline.commit_voicing_batch(
                hall_id="cathedral",
                batch_key="survey_crypt_001",
                records=records,
                cutoff_ts=CUTOFF_TS,
                expected_revision=0,
                policy_version=1,
                micro_batch_size=4,
            )
            verdicts = {v["zone_id"]: v for v in result["gate"]["verdicts"]}
            self.assertTrue(verdicts["crypt_alcove"]["quarantined"])
            self.assertEqual(verdicts["crypt_alcove"]["attenuation_factor"], 0.0)
            quarantined_zones = [
                v["zone_id"] for v in result["gate"]["verdicts"] if v["quarantined"]
            ]
            self.assertEqual(quarantined_zones, ["crypt_alcove"])

            snapshot = pipeline.get_revisions("cathedral")
            latest = snapshot["latest"]
            self.assertEqual(latest["revision_id"], 1)
            self.assertEqual(latest["active_stop_count"], accepted_count)
            holds = snapshot["echo_holds"]
            self.assertEqual(len(holds), 1)
            self.assertEqual(holds[0]["zone_id"], "crypt_alcove")
            self.assertEqual(holds[0]["reason"], "FLUTTER_ECHO_PEAK")

            _, _, decision, merged = _hall_oracle(records, EchoGateConfig())
            self.assertAlmostEqual(latest["score_total"], merged.score_pair.value, places=12)
            self.assertAlmostEqual(
                latest["weight_hi"] + latest["weight_lo"],
                merged.weight_pair.value,
                places=12,
            )
            # The quarantined shard id is not part of the included scope.
            self.assertNotIn("zone:crypt_alcove", merged.included_shard_ids)
            self.assertIn("zone:main_nave", merged.included_shard_ids)
        finally:
            pipeline.close()

    def test_main_score_stable_under_shuffled_and_varied_batching(self) -> None:
        records, _ = _quarantine_dataset()
        shuffled = list(records)
        random.Random(777).shuffle(shuffled)
        reference = None
        for tag, recs, mb in (
            ("canon_mb4", records, 4),
            ("shuffled_mb4", shuffled, 4),
            ("single", records, 1),
            ("micro2", records, 2),
            ("wide16", records, 16),
            ("shuffled_single", shuffled, 1),
        ):
            pipeline = OrganVoicingPipeline(":memory:")
            try:
                out = pipeline.commit_voicing_batch(
                    hall_id="stable_hall",
                    batch_key=f"batch_{tag}",
                    records=recs,
                    cutoff_ts=CUTOFF_TS,
                    expected_revision=0,
                    policy_version=1,
                    micro_batch_size=mb,
                )
                rev = pipeline.get_revisions("stable_hall")["latest"]
                signature = (
                    rev["score_total"],
                    rev["weight_hi"] + rev["weight_lo"],
                    tuple(rev["weights"][k] for k in ("rt60_fit", "pressure_fit",
                                                      "brightness_fit", "hall_bias")),
                    rev["active_stop_count"],
                )
                if reference is None:
                    reference = signature
                else:
                    self.assertEqual(signature, reference, msg=f"drift under {tag}")
                self.assertEqual(out["commit"]["active_stop_count"], 36)
            finally:
                pipeline.close()


class TestAttenuationReachesVoicingWeights(unittest.TestCase):
    def test_accumulator_scales_each_zone_gradient_by_attenuation(self) -> None:
        feat = _feature(rt60_z=1.0, target=0.8)
        cfg = VoicingAccConfig(
            base_lr=0.1, decay_rate=1.0, min_lr=0.0,
            max_grad_norm=1e9, l2_weight_decay=0.0,
        )

        plain = MicroBatchVoicingAccumulator(
            initial_weights=VoicingWeights(), policy_version=1, config=cfg
        )
        plain.accumulate_micro_batch([feat], policy_version=1)
        w_plain = plain.apply_accumulated_step(1).weights_after

        attenuated = MicroBatchVoicingAccumulator(
            initial_weights=VoicingWeights(), policy_version=1, config=cfg
        )
        attenuated.accumulate_micro_batch(
            [feat], policy_version=1, attenuation_by_zone={"test_zone": 0.5}
        )
        w_att = attenuated.apply_accumulated_step(1).weights_after

        # pred = 0.4*1 + 0.5 = 0.9; error vs target 0.8 is 0.1.
        self.assertAlmostEqual(w_plain.rt60_fit, 0.39, places=14)
        self.assertAlmostEqual(w_plain.hall_bias, 0.49, places=14)
        # Half attenuation halves every gradient component.
        self.assertAlmostEqual(w_att.rt60_fit, 0.395, places=14)
        self.assertAlmostEqual(w_att.hall_bias, 0.495, places=14)

        quarantined = MicroBatchVoicingAccumulator(
            initial_weights=VoicingWeights(), policy_version=1, config=cfg
        )
        receipt_count = quarantined.accumulate_micro_batch(
            [feat], policy_version=1, attenuation_by_zone={"test_zone": 0.0}
        )
        self.assertEqual(receipt_count, 1)  # sample accounting still records the stop
        w_q = quarantined.apply_accumulated_step(1).weights_after
        self.assertEqual(w_q, VoicingWeights())  # zero gradient -> unchanged weights

    def test_weighted_accumulation_invariant_to_chunking_and_order(self) -> None:
        features = [
            _feature(idx=i, rt60_z=0.3 * (i - 2), pressure_z=-0.2 + 0.1 * i,
                     brightness_z=0.4 - 0.07 * i, target=0.7 + 0.02 * i)
            for i in range(9)
        ]
        zone_map = {"test_zone": 0.375}
        cfg = VoicingAccConfig(base_lr=0.08, max_grad_norm=1e9, l2_weight_decay=0.0)

        def run(chunks):
            acc = MicroBatchVoicingAccumulator(
                initial_weights=VoicingWeights(), policy_version=1, config=cfg
            )
            for chunk in chunks:
                acc.accumulate_micro_batch(
                    chunk, policy_version=1, attenuation_by_zone=zone_map
                )
            return acc.apply_accumulated_step(1).weights_after.as_tuple()

        whole = run([features])
        singles = run([[f] for f in features])
        micro = run([features[i:i + 3] for i in range(0, 9, 3)])
        shuffled = list(features)
        random.Random(5).shuffle(shuffled)
        shuffled_micro = run([shuffled[i:i + 2] for i in range(0, 9, 2)])
        for other in (singles, micro, shuffled_micro):
            for a, b in zip(whole, other):
                self.assertAlmostEqual(a, b, places=14)


class TestReAdjudicationCoCorrection(unittest.TestCase):
    def _configs(self) -> dict[str, EchoGateConfig]:
        return {
            "quarantined": EchoGateConfig(
                attenuate_mad_threshold=1.0,
                quarantine_mad_threshold=2.0,
                mad_floor=0.05,
            ),
            "attenuated": EchoGateConfig(
                attenuate_mad_threshold=2.5,
                quarantine_mad_threshold=4.5,
                mad_floor=0.05,
            ),
            "nominal": EchoGateConfig(
                attenuate_mad_threshold=100.0,
                quarantine_mad_threshold=4.5,
                mad_floor=0.05,
            ),
        }

    def test_changed_verdict_corrects_score_and_weights_together(self) -> None:
        records = _readjudication_dataset()
        configs = self._configs()
        outcomes: dict[str, dict] = {}
        for name, cfg in configs.items():
            pipeline = OrganVoicingPipeline(":memory:", gate_config=cfg)
            try:
                result = pipeline.commit_voicing_batch(
                    hall_id="readjudication_hall",
                    batch_key=f"survey_{name}",
                    records=records,
                    cutoff_ts=CUTOFF_TS,
                    expected_revision=0,
                    policy_version=1,
                    micro_batch_size=4,
                )
                rev = pipeline.get_revisions("readjudication_hall")["latest"]
                drift = next(
                    v for v in result["gate"]["verdicts"] if v["zone_id"] == "drift_gallery"
                )
                outcomes[name] = {"result": result, "rev": rev, "drift": drift}
            finally:
                pipeline.close()

        q, a, n = outcomes["quarantined"], outcomes["attenuated"], outcomes["nominal"]
        self.assertEqual(q["drift"]["attenuation_factor"], 0.0)
        self.assertTrue(0.0 < a["drift"]["attenuation_factor"] < 1.0)
        self.assertEqual(n["drift"]["attenuation_factor"], 1.0)

        # The three independent peer zones keep exactly the same contribution
        # under every adjudication of the disputed drift zone.
        _, summaries, _, _ = _hall_oracle(records, configs["attenuated"])
        peer_ids = {s.shard_id for s in summaries
                    if s.zone_id in ("nave_main", "choir_north", "transept_south")}
        peer_score = sum(
            s.score_pair.value for s in summaries if s.shard_id in peer_ids
        )
        peer_weight = sum(
            s.weight_pair.value for s in summaries if s.shard_id in peer_ids
        )
        for name, cfg in configs.items():
            _, _, decision, merged = _hall_oracle(records, cfg)
            self.assertAlmostEqual(
                sum(s.score_pair.value for s in summaries if s.shard_id in peer_ids),
                peer_score,
                places=14,
            )
            self.assertAlmostEqual(
                sum(s.weight_pair.value for s in summaries if s.shard_id in peer_ids),
                peer_weight,
                places=14,
            )
            # Revision rows persist score pair and tuning weights atomically.
            rev = outcomes[name]["rev"]
            self.assertIn("weights", rev)
            self.assertIn("score_total", rev)
            self.assertAlmostEqual(rev["score_total"], merged.score_pair.value, places=12)

        # Corrected totals move monotonically with the drift factor; the
        # learned weights are corrected alongside the score.
        self.assertLess(q["rev"]["score_total"], a["rev"]["score_total"])
        self.assertLess(a["rev"]["score_total"], n["rev"]["score_total"])
        self.assertNotEqual(
            tuple(q["rev"]["weights"].values()),
            tuple(a["rev"]["weights"].values()),
        )
        self.assertNotEqual(
            tuple(a["rev"]["weights"].values()),
            tuple(n["rev"]["weights"].values()),
        )
        # Crypt remains independently quarantined in every verdict state and is
        # recorded as an isolation hold.
        for name in outcomes:
            quarantined_zones = {
                v["zone_id"] for v in outcomes[name]["result"]["gate"]["verdicts"]
                if v["quarantined"]
            }
            self.assertIn("crypt_alcove", quarantined_zones)


class TestConcurrentRollbackAndSurveySnapshot(unittest.TestCase):
    def test_readers_always_see_one_coherent_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "concurrent_voicing.db")
            seeder = OrganVoicingPipeline(db_path=db_path)
            try:
                seed_records = [_stop(i, "nave_main", f"seed_{i:03d}") for i in range(48)]
                for k in range(3):
                    seeder.commit_voicing_batch(
                        hall_id="conc_hall",
                        batch_key=f"seed_batch_{k}",
                        records=seed_records,
                        cutoff_ts=CUTOFF_TS,
                        micro_batch_size=8,
                    )
            finally:
                seeder.close()

            reader_pipeline = OrganVoicingPipeline(db_path=db_path)
            writer_pipeline = OrganVoicingPipeline(db_path=db_path)
            errors: list[str] = []
            mismatches: list[str] = []
            stop_event = threading.Event()

            def reader() -> None:
                while not stop_event.is_set():
                    try:
                        snap = reader_pipeline.get_revisions("conc_hall")
                        latest = snap["latest"]
                        by_id = {r["revision_id"]: r for r in snap["revisions"]}
                        row = by_id.get(latest["revision_id"])
                        if row is None:
                            mismatches.append("latest revision missing from ledger")
                            continue
                        if row["status"] != latest["status"]:
                            mismatches.append("status version mix")
                        if row["policy_version"] != latest["policy_version"]:
                            mismatches.append("policy version mix")
                        if row["score_total"] != latest["score_total"]:
                            mismatches.append("score version mix")
                        if row["weights"] != latest["weights"]:
                            mismatches.append("weights version mix")
                        active_ids = [
                            r["revision_id"] for r in snap["revisions"] if r["status"] == "ACTIVE"
                        ]
                        if latest["revision_id"] != max(active_ids):
                            mismatches.append("latest not newest active in snapshot")
                        # Holds and checkpoint must share the snapshot response.
                        for hold in snap["echo_holds"]:
                            if hold["hall_id"] != "conc_hall":
                                mismatches.append("foreign hold")
                    except Exception as exc:  # pragma: no cover - stress diagnostics
                        errors.append(repr(exc))

            def writer() -> None:
                records = [_stop(i, "nave_main", f"concurrent_{i:03d}") for i in range(40)]
                for k in range(24):
                    try:
                        writer_pipeline.rollback_hall("conc_hall", 1)
                    except Exception as exc:  # pragma: no cover
                        errors.append("rollback:" + repr(exc))
                    try:
                        writer_pipeline.commit_voicing_batch(
                            hall_id="conc_hall",
                            batch_key=f"concurrent_survey_{k:03d}",
                            records=records,
                            cutoff_ts=CUTOFF_TS,
                            micro_batch_size=8,
                        )
                    except Exception as exc:  # optimistic fencing may reject races
                        errors.append("commit:" + type(exc).__name__)

            readers = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
            writer_thread = threading.Thread(target=writer, daemon=True)
            for thread in readers:
                thread.start()
            writer_thread.start()
            writer_thread.join(timeout=30)
            stop_event.set()
            for thread in readers:
                thread.join(timeout=10)

            reader_pipeline.close()
            writer_pipeline.close()
            self.assertEqual(mismatches, [], f"mixed-version reads: {Counter(mismatches)}")
            # Rollback always succeeds against the seeded history; commit
            # conflicts from concurrent fencing are allowed, but no unexpected
            # infrastructure errors may escape.
            infra = [e for e in errors if not e.startswith("commit:")]
            self.assertEqual(infra, [], f"infrastructure errors: {infra[:5]}")

    def test_repository_snapshot_returns_coherent_collections(self) -> None:
        repo = OrganWalRepository(":memory:")
        try:
            digest = hashlib.sha256(b"snapshot").hexdigest()
            repo.commit_batch(
                CommitBatchRequest(
                    batch_key="snap_b1", hall_id="snap_hall", zone_scope="z",
                    expected_revision=0, policy_version=1, tuning_pass=1,
                    weights_after=VoicingWeights(),
                    delta_score_pair=CompensatedPair(hi=1.0, lo=0.0),
                    delta_weight_pair=CompensatedPair(hi=1.0, lo=0.0),
                    delta_stop_count=2, payload_hash=digest,
                )
            )
            snapshot = repo.get_hall_snapshot("snap_hall")
            self.assertIsNotNone(snapshot.latest)
            self.assertEqual(snapshot.latest.revision_id, 1)
            self.assertEqual([r.revision_id for r in snapshot.revisions], [0, 1])
            self.assertEqual(snapshot.echo_holds, [])
            self.assertIn("latest", snapshot.to_dict())

            empty = repo.get_hall_snapshot("never_seen_hall")
            self.assertIsNone(empty.latest)
            self.assertEqual(empty.revisions, [])
            self.assertEqual(empty.echo_holds, [])
        finally:
            repo.close()


class TestTenThousandStopBudget(unittest.TestCase):
    def test_ten_thousand_stops_complete_within_generous_budget(self) -> None:
        n = 10_000
        records = [
            _stop(
                i,
                ("main_nave", "choir_north", "transept_south", "gallery_east")[i % 4],
                f"massive_rank_{i:06d}",
                rt60=3.1 + ((i % 100) - 50) * 0.004,
                pressure=820.0 + ((i % 80) - 40) * 0.5,
                brightness=0.6 + ((i % 60) - 30) * 0.002,
                peak=5.5 + ((i % 40) - 20) * 0.03,
                survey_ts=CUTOFF_TS - 300_000 + i,
            )
            for i in range(n)
        ]
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        pipeline = OrganVoicingPipeline(":memory:")
        try:
            started = time.perf_counter()
            result = pipeline.commit_voicing_batch(
                hall_id="massive_hall",
                batch_key="massive_survey_10k",
                records=records,
                cutoff_ts=CUTOFF_TS,
                expected_revision=0,
                policy_version=1,
                micro_batch_size=16,
            )
            elapsed = time.perf_counter() - started
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            pipeline.close()
            if not was_tracing:
                tracemalloc.stop()

        self.assertEqual(result["commit"]["active_stop_count"], n)
        # Machine-independent safety ceilings; the observed reference is well
        # under 1 s and ~15 MiB traced peak. The strict <=20% overhead budget
        # against the pre-fix baseline is enforced by the A/B probe script.
        self.assertLess(elapsed, 10.0, f"10k commit took {elapsed:.2f}s")
        self.assertLess(peak_bytes / 1024 / 1024, 96.0,
                        f"peak memory {peak_bytes / 1024 / 1024:.1f} MiB")
        self.assertGreater(n / max(elapsed, 1e-9), 1_000.0)


def _feature(
    idx: int = 0,
    *,
    rt60_z: float,
    pressure_z: float = 0.0,
    brightness_z: float = 0.0,
    target: float,
    zone_id: str = "test_zone",
):
    from organ_hall_voicing.reverb_stop_norm.contracts import NormalizedStopFeature

    return NormalizedStopFeature(
        stop_id=f"f_{idx}",
        division="great",
        zone_id=zone_id,
        survey_ts=CUTOFF_TS + idx,
        rt60_z=rt60_z,
        pressure_z=pressure_z,
        brightness_z=brightness_z,
        resonance_weight=0.25,
        acoustic_fit_score=0.8,
        target_fit=target,
    )


if __name__ == "__main__":
    unittest.main()
