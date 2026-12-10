"""Execution parity verifier, fault-replay harness, and tracemalloc scaling probe."""

from __future__ import annotations

import hashlib
import math
import random
import tracemalloc
from typing import Mapping, Sequence

from organ_hall_voicing.echo_outlier_gate.service import evaluate_zone_shards
from organ_hall_voicing.nave_acoustic_in.contracts import CausalWindowConfig, StopDivisionRecord
from organ_hall_voicing.nave_acoustic_in.service import (
    canonical_stop_key,
    filter_active_stops,
    partition_by_zone,
    slice_micro_batches,
)
from organ_hall_voicing.organ_wal_repo.contracts import CommitBatchRequest, PolicyFenceError
from organ_hall_voicing.organ_wal_repo.service import OrganWalRepository
from organ_hall_voicing.rank_pipe_reduce.service import (
    build_zone_summaries,
    merge_zone_summaries,
    reduce_stop_features,
)
from organ_hall_voicing.reverb_stop_norm.contracts import AcousticMomentStats, NormalizedStopFeature
from organ_hall_voicing.reverb_stop_norm.service import (
    compute_resonance_weights,
    compute_shifted_moments,
    normalize_stop_division,
)
from organ_hall_voicing.voicing_weight_acc.contracts import StalePolicyFenceError, VoicingWeights
from organ_hall_voicing.voicing_weight_acc.service import MicroBatchVoicingAccumulator
from .contracts import (
    FaultReplayReport,
    MemoryProbeReport,
    ModeEvaluationSnapshot,
    ParityProbeReport,
)


def generate_synthetic_cathedral_stops(
    count: int = 24,
    cutoff_ts: int = 1730419200,
    seed: int = 9819,
) -> tuple[StopDivisionRecord, ...]:
    """Generate deterministic organ stop measurements across four cathedral zones."""
    rng = random.Random(seed)
    zones = ("nave_west", "choir_north", "transept_south", "gallery_east")
    divisions = ("great", "swell", "choir", "pedal")
    records: list[StopDivisionRecord] = []
    for idx in range(count):
        division = divisions[(idx // 2) % len(divisions)]
        records.append(
            StopDivisionRecord(
                stop_id=f"rank_{idx:03d}_{division}",
                division=division,
                zone_id=zones[idx % len(zones)],
                survey_ts=cutoff_ts - 3600 + idx * 15,
                rt60_sec=3.1 + rng.uniform(-0.35, 0.35),
                wind_pressure_pa=820.0 + rng.uniform(-45.0, 45.0),
                harmonic_brightness=0.55 + rng.uniform(-0.22, 0.22),
                resonance_peak_db=5.5 + rng.uniform(-1.5, 1.5),
                target_fit=0.78 + rng.uniform(-0.08, 0.08),
            )
        )
    return tuple(records)


def _reference_hall_stats(
    active: Sequence[StopDivisionRecord],
) -> tuple[AcousticMomentStats, AcousticMomentStats, AcousticMomentStats]:
    return (
        compute_shifted_moments([r.rt60_sec for r in active], "rt60_sec"),
        compute_shifted_moments([r.wind_pressure_pa for r in active], "wind_pressure_pa"),
        compute_shifted_moments([r.harmonic_brightness for r in active], "harmonic_brightness"),
    )


def _evaluate_chunks(
    mode_name: str,
    chunks: Sequence[Sequence[StopDivisionRecord]],
    ref_stats: tuple[AcousticMomentStats, AcousticMomentStats, AcousticMomentStats],
    hall_id: str,
    policy_version: int,
    resonance_weight_by_key: Mapping[tuple[str, str, str, int], float] | None = None,
) -> ModeEvaluationSnapshot:
    acc = MicroBatchVoicingAccumulator(VoicingWeights(), policy_version=policy_version)
    all_features: list[NormalizedStopFeature] = []
    chunk_features: list[tuple[NormalizedStopFeature, ...]] = []
    for chunk in chunks:
        norm = normalize_stop_division(
            chunk,
            reference_stats=ref_stats,
            resonance_weight_by_key=resonance_weight_by_key,
        )
        if norm.features:
            all_features.extend(norm.features)
            chunk_features.append(norm.features)

    zone_summaries = build_zone_summaries(all_features, policy_version=policy_version)
    gate = evaluate_zone_shards(
        zone_summaries,
        active_policy_version=policy_version,
    )
    attenuation_by_zone = {
        verdict.zone_id: verdict.attenuation_factor for verdict in gate.verdicts
    }
    # Replay the original chunk grouping so accumulation fold order mirrors
    # the execution mode under test; attenuation scales every zone gradient.
    for features in chunk_features:
        acc.accumulate_micro_batch(
            features,
            policy_version=policy_version,
            attenuation_by_zone=attenuation_by_zone,
        )
    step = acc.apply_accumulated_step(policy_version=policy_version)
    merged = merge_zone_summaries(
        zone_summaries,
        hall_id=hall_id,
        policy_version=policy_version,
        attenuation_by_shard=gate.attenuation_map,
    )
    return ModeEvaluationSnapshot(
        mode_name=mode_name,
        active_stops=merged.active_stop_count,
        score_total=merged.score_pair.value,
        hall_mean_score=merged.hall_mean_score,
        weights_tuple=step.weights_after.as_tuple(),
        softmax_checksum=math.fsum(gate.softmax_weights.values()),
        weight_total=merged.weight_pair.value,
    )


def run_parity_probe(
    records: Sequence[StopDivisionRecord] | None = None,
    cutoff_ts: int = 1730419200,
    hall_id: str = "cathedral_parity_probe",
    policy_version: int = 1,
    tolerance: float = 1e-12,
) -> ParityProbeReport:
    """Verify invariance across single, micro, full, shuffled, multi-zone, and padded runs."""
    base = tuple(records) if records is not None else generate_synthetic_cathedral_stops(24, cutoff_ts)
    cfg = CausalWindowConfig(cutoff_ts=cutoff_ts)
    clean = filter_active_stops(base, cfg, hall_id=hall_id)
    ref = _reference_hall_stats(clean.active_records)
    hall_resonance_weights = compute_resonance_weights(
        [r.resonance_peak_db for r in clean.active_records]
    )
    resonance_weight_by_key = {
        canonical_stop_key(record): weight
        for record, weight in zip(clean.active_records, hall_resonance_weights)
    }

    single_s, _ = slice_micro_batches(base, cfg, 1, hall_id)
    micro_s, _ = slice_micro_batches(base, cfg, 3, hall_id)
    shuffled = list(base)
    random.Random(2026).shuffle(shuffled)
    shuffled_s, _ = slice_micro_batches(shuffled, cfg, 4, hall_id)
    zmap, _ = partition_by_zone(base, cfg, hall_id)
    zone_chunks = [zmap[z] for z in reversed(sorted(zmap.keys()))]
    padded = list(base) + [
        StopDivisionRecord("__PAD_1__", "none", "nave_west", cutoff_ts - 10, -5.0, -10.0, -1.0, -999.0, is_padding=True),
        StopDivisionRecord("muted_reed", "swell", "choir_north", cutoff_ts - 10, 19.0, 2100.0, 0.99, 80.0, muted=True),
        StopDivisionRecord("future_bombarde", "pedal", "transept_south", cutoff_ts + 7200, 8.5, 1500.0, 0.95, 30.0),
    ]
    padded_s, _ = slice_micro_batches(padded, cfg, 5, hall_id)

    snapshots = (
        _evaluate_chunks("full_batch", [clean.active_records], ref, hall_id, policy_version, resonance_weight_by_key),
        _evaluate_chunks("single_item", [s.records for s in single_s], ref, hall_id, policy_version, resonance_weight_by_key),
        _evaluate_chunks("micro_batch_3", [s.records for s in micro_s], ref, hall_id, policy_version, resonance_weight_by_key),
        _evaluate_chunks("shuffled_micro_4", [s.records for s in shuffled_s], ref, hall_id, policy_version, resonance_weight_by_key),
        _evaluate_chunks("multi_zone_rev", zone_chunks, ref, hall_id, policy_version, resonance_weight_by_key),
        _evaluate_chunks("padded_masked_future", [s.records for s in padded_s], ref, hall_id, policy_version, resonance_weight_by_key),
    )
    base_snap = snapshots[0]
    max_s = max(abs(s.score_total - base_snap.score_total) for s in snapshots[1:])
    max_w = max(abs(bw - sw) for s in snapshots[1:] for bw, sw in zip(base_snap.weights_tuple, s.weights_tuple))
    max_wp = max(abs(s.weight_total - base_snap.weight_total) for s in snapshots[1:])
    passed = (
        max_s <= tolerance
        and max_w <= tolerance
        and max_wp <= tolerance
        and all(s.active_stops == base_snap.active_stops for s in snapshots)
    )
    return ParityProbeReport(
        passed, tolerance, max_s, max_w, base_snap.mode_name, snapshots, max_wp
    )


def run_fault_replay_probe(cutoff_ts: int = 1730419200) -> FaultReplayReport:
    """Replay late-zone retraction and rollback policy fencing across four modules."""
    records = generate_synthetic_cathedral_stops(16, cutoff_ts=cutoff_ts)
    zmap, _ = partition_by_zone(records, CausalWindowConfig(cutoff_ts=cutoff_ts), "fault_replay_hall")
    ref = _reference_hall_stats([r for recs in zmap.values() for r in recs])
    repo = OrganWalRepository(":memory:")
    try:
        repo.ensure_hall("fault_replay_hall", policy_version=1)
        acc = MicroBatchVoicingAccumulator(policy_version=1)
        z0, z1 = sorted(zmap.keys())[:2]
        n0 = normalize_stop_division(zmap[z0], reference_stats=ref)
        s0 = reduce_stop_features(n0.features, f"zone:{z0}", z0, 1)
        acc.accumulate_micro_batch(n0.features, 1)
        st0 = acc.apply_accumulated_step(1)
        rev1 = repo.commit_batch(CommitBatchRequest("b0", "fault_replay_hall", z0, 0, 1, st0.tuning_pass_after, st0.weights_after, s0.score_pair, s0.weight_pair, s0.stop_count, hashlib.sha256(b"b0").hexdigest()))

        n1 = normalize_stop_division(zmap[z1], reference_stats=ref)
        s1 = reduce_stop_features(n1.features, f"zone:{z1}", z1, 1)
        acc.accumulate_micro_batch(n1.features, 1)
        st1 = acc.apply_accumulated_step(1)
        repo.commit_batch(CommitBatchRequest("b1", "fault_replay_hall", z1, rev1.revision_id, 1, st1.tuning_pass_after, st1.weights_after, s1.score_pair, s1.weight_pair, s1.stop_count, hashlib.sha256(b"b1").hexdigest()))

        ret = repo.retract_batch("fault_replay_hall", "b1")
        drift = abs(ret.score_pair_after.value - rev1.score_pair.value)
        exact = drift <= 1e-12 and ret.active_stop_count_after == rev1.active_stop_count

        rb = repo.rollback_to_revision("fault_replay_hall", rev1.revision_id)
        acc.reset_from_checkpoint(rb.restored_weights, rb.new_policy_version, rb.restored_tuning_pass)

        stale_acc = False
        try:
            acc.accumulate_micro_batch(n1.features, rb.previous_policy_version)
        except StalePolicyFenceError:
            stale_acc = True

        stale_gate = evaluate_zone_shards([s1], active_policy_version=rb.new_policy_version).stale_policy_rejected == 1

        stale_wal = False
        try:
            repo.commit_batch(CommitBatchRequest("stale", "fault_replay_hall", z1, rb.new_revision_id, rb.previous_policy_version, st1.tuning_pass_after, st1.weights_after, s1.score_pair, s1.weight_pair, s1.stop_count, hashlib.sha256(b"stale").hexdigest()))
        except PolicyFenceError:
            stale_wal = True

        return FaultReplayReport(exact, drift, stale_acc, stale_gate, stale_wal, rb.previous_policy_version, rb.new_policy_version)
    finally:
        repo.close()


def _measure_pipeline_peak_kb(n_items: int) -> float:
    records = generate_synthetic_cathedral_stops(count=n_items)
    cfg = CausalWindowConfig(cutoff_ts=1730419200)
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    slices, _ = slice_micro_batches(records, cfg, 32)
    acc = MicroBatchVoicingAccumulator(policy_version=1)
    summaries = []
    for idx, sl in enumerate(slices):
        norm = normalize_stop_division(sl.records)
        if norm.features:
            acc.accumulate_micro_batch(norm.features, 1)
            summaries.append(reduce_stop_features(norm.features, f"m:{idx}", norm.features[0].zone_id, 1))
    acc.apply_accumulated_step(1)
    evaluate_zone_shards(summaries, active_policy_version=1)
    merge_zone_summaries(summaries, hall_id="mem_probe", policy_version=1)
    _, peak_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    return peak_bytes / 1024.0


def probe_linear_memory(small_n: int = 120, large_n: int = 600) -> MemoryProbeReport:
    """Verify peak traced heap scales linearly rather than quadratically with N."""
    if small_n <= 0 or large_n <= small_n:
        raise ValueError("Require 0 < small_n < large_n")
    small_kb = _measure_pipeline_peak_kb(small_n)
    large_kb = _measure_pipeline_peak_kb(large_n)
    scale = float(large_n) / float(small_n)
    ratio = large_kb / max(small_kb, 1.0)
    return MemoryProbeReport(small_n, large_n, small_kb, large_kb, scale, ratio, ratio <= scale * 2.2)
