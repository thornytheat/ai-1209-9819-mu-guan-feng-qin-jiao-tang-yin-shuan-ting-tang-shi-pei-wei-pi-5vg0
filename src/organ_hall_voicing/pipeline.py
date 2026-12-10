"""End-to-end orchestration pipeline combining all seven voicing subpackages."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any, Sequence

from organ_hall_voicing.echo_outlier_gate.contracts import EchoGateConfig
from organ_hall_voicing.echo_outlier_gate.service import evaluate_zone_shards
from organ_hall_voicing.nave_acoustic_in.contracts import (
    CausalWindowConfig,
    StopDivisionRecord,
)
from organ_hall_voicing.nave_acoustic_in.service import (
    canonical_stop_key,
    filter_active_stops,
    slice_micro_batches,
)
from organ_hall_voicing.organ_wal_repo.contracts import CommitBatchRequest
from organ_hall_voicing.organ_wal_repo.service import OrganWalRepository
from organ_hall_voicing.rank_pipe_reduce.service import (
    build_zone_summaries,
    merge_zone_summaries,
)
from organ_hall_voicing.reverb_stop_norm.contracts import ResonanceScaleConfig
from organ_hall_voicing.reverb_stop_norm.service import (
    compute_resonance_weights,
    compute_shifted_moments,
    normalize_stop_division,
)
from organ_hall_voicing.voicing_weight_acc.contracts import (
    StalePolicyFenceError,
    VoicingAccConfig,
)
from organ_hall_voicing.voicing_weight_acc.service import MicroBatchVoicingAccumulator


def _compute_payload_hash(
    hall_id: str,
    cutoff_ts: int,
    records: Sequence[StopDivisionRecord],
) -> str:
    canonical = [
        r.to_dict()
        for r in sorted(
            records,
            key=lambda x: (x.zone_id, x.division, x.stop_id, x.survey_ts),
        )
    ]
    blob = json.dumps(
        {"hall_id": hall_id, "cutoff_ts": cutoff_ts, "records": canonical},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class OrganVoicingPipeline:
    """Thread-safe service coordinating ingestion, alignment, gating, and WAL commits."""

    def __init__(
        self,
        db_path: str = ":memory:",
        scale_config: ResonanceScaleConfig | None = None,
        gate_config: EchoGateConfig | None = None,
        acc_config: VoicingAccConfig | None = None,
    ) -> None:
        self._repo = OrganWalRepository(db_path=db_path)
        self._scale_config = scale_config or ResonanceScaleConfig()
        self._gate_config = gate_config or EchoGateConfig()
        self._acc_config = acc_config or VoicingAccConfig()
        self._lock = threading.RLock()
        self._accumulators: dict[str, MicroBatchVoicingAccumulator] = {}

    @property
    def repository(self) -> OrganWalRepository:
        return self._repo

    def close(self) -> None:
        with self._lock:
            self._repo.close()

    def _get_synced_accumulator(self, hall_id: str) -> MicroBatchVoicingAccumulator:
        latest = self._repo.get_latest_revision(hall_id, auto_init=True)
        acc = self._accumulators.get(hall_id)
        if acc is None:
            acc = MicroBatchVoicingAccumulator(
                initial_weights=latest.weights,
                policy_version=latest.policy_version,
                tuning_pass=latest.tuning_pass,
                config=self._acc_config,
            )
            self._accumulators[hall_id] = acc
            return acc
        if (
            acc.policy_version != latest.policy_version
            or acc.tuning_pass != latest.tuning_pass
        ):
            acc.reset_from_checkpoint(
                weights=latest.weights,
                policy_version=latest.policy_version,
                tuning_pass=latest.tuning_pass,
            )
        return acc

    def commit_voicing_batch(
        self,
        hall_id: str,
        batch_key: str,
        records: Sequence[StopDivisionRecord],
        cutoff_ts: int,
        expected_revision: int | None = None,
        policy_version: int | None = None,
        micro_batch_size: int = 4,
    ) -> dict[str, Any]:
        """Run full causal filter -> norm -> reduce -> gate -> weight step -> WAL commit."""
        with self._lock:
            latest = self._repo.get_latest_revision(hall_id, auto_init=True)
            exp_rev = latest.revision_id if expected_revision is None else int(expected_revision)
            pol_ver = latest.policy_version if policy_version is None else int(policy_version)
            acc = self._get_synced_accumulator(hall_id)

            if pol_ver != acc.policy_version:
                raise StalePolicyFenceError(acc.policy_version, pol_ver)

            win_cfg = CausalWindowConfig(cutoff_ts=cutoff_ts)
            clean = filter_active_stops(records, win_cfg, hall_id=hall_id)
            slices, _ = slice_micro_batches(
                records,
                win_cfg,
                micro_batch_size=max(1, int(micro_batch_size)),
                hall_id=hall_id,
            )
            ref_stats = (
                compute_shifted_moments([r.rt60_sec for r in clean.active_records], "rt60_sec"),
                compute_shifted_moments([r.wind_pressure_pa for r in clean.active_records], "wind_pressure_pa"),
                compute_shifted_moments([r.harmonic_brightness for r in clean.active_records], "harmonic_brightness"),
            )
            # Hall-global resonance weights computed once over the causally
            # valid stops so every micro-batch sees the same per-stop weight
            # regardless of slicing, shuffle order, or batch size.
            hall_resonance_weights = compute_resonance_weights(
                [r.resonance_peak_db for r in clean.active_records],
                temperature=self._scale_config.resonance_temperature,
            )
            resonance_weight_by_key = {
                canonical_stop_key(record): weight
                for record, weight in zip(clean.active_records, hall_resonance_weights)
            }

            all_features = []
            for sl in slices:
                bundle = normalize_stop_division(
                    sl.records,
                    config=self._scale_config,
                    reference_stats=ref_stats,
                    resonance_weight_by_key=resonance_weight_by_key,
                )
                all_features.extend(bundle.features)

            zone_summaries = build_zone_summaries(all_features, policy_version=pol_ver)
            gate_decision = evaluate_zone_shards(
                zone_summaries,
                active_policy_version=latest.policy_version,
                config=self._gate_config,
            )

            surviving_zones = {
                v.zone_id for v in gate_decision.verdicts if v.accepted and not v.quarantined
            }
            surviving_features = [f for f in all_features if f.zone_id in surviving_zones]
            merged = merge_zone_summaries(
                zone_summaries,
                hall_id=hall_id,
                policy_version=pol_ver,
                attenuation_by_shard=gate_decision.attenuation_map,
            )
            # Per-zone decay factors must shape the learned voicing weights as
            # well as the ledger score/weight pairs; a quarantined zone has
            # factor 0 and its features are already excluded above.
            attenuation_by_zone = {
                verdict.zone_id: verdict.attenuation_factor
                for verdict in gate_decision.verdicts
            }

            # Accumulate surviving features in canonical micro-batches before stepping.
            chunk_size = max(1, int(micro_batch_size))
            for start in range(0, len(surviving_features), chunk_size):
                chunk = surviving_features[start : start + chunk_size]
                acc.accumulate_micro_batch(
                    chunk,
                    policy_version=pol_ver,
                    attenuation_by_zone=attenuation_by_zone,
                )
            step_receipt = acc.apply_accumulated_step(policy_version=pol_ver)

            zone_scope = ",".join(sorted(surviving_zones)) if surviving_zones else "none"
            payload_hash = _compute_payload_hash(hall_id, cutoff_ts, records)

            try:
                commit_receipt = self._repo.commit_batch(
                    CommitBatchRequest(
                        batch_key=batch_key,
                        hall_id=hall_id,
                        zone_scope=zone_scope,
                        expected_revision=exp_rev,
                        policy_version=pol_ver,
                        tuning_pass=step_receipt.tuning_pass_after,
                        weights_after=step_receipt.weights_after,
                        delta_score_pair=merged.score_pair,
                        delta_weight_pair=merged.weight_pair,
                        delta_stop_count=merged.active_stop_count,
                        payload_hash=payload_hash,
                        quarantined_verdicts=gate_decision.quarantined_shards,
                    )
                )
            except Exception:
                # Re-sync accumulator with committed WAL checkpoint on failure.
                fresh = self._repo.get_latest_revision(hall_id, auto_init=True)
                acc.reset_from_checkpoint(
                    weights=fresh.weights,
                    policy_version=fresh.policy_version,
                    tuning_pass=fresh.tuning_pass,
                )
                raise

            if commit_receipt.deduplicated:
                fresh = self._repo.get_latest_revision(hall_id, auto_init=True)
                acc.reset_from_checkpoint(
                    weights=fresh.weights,
                    policy_version=fresh.policy_version,
                    tuning_pass=fresh.tuning_pass,
                )

            return {
                "commit": commit_receipt.to_dict(),
                "ingestion": {
                    "total_input": clean.total_input,
                    "active_stops": len(clean.active_records),
                    "excluded_future": clean.excluded_future,
                    "excluded_muted": clean.excluded_muted,
                    "excluded_padding": clean.excluded_padding,
                },
                "gate": gate_decision.to_dict(),
                "step": step_receipt.to_dict(),
            }

    def get_revisions(self, hall_id: str) -> dict[str, Any]:
        """Return active checkpoint, revision ledger, and echo holds for a hall.

        All collections are served from one repository snapshot transaction so
        a concurrent rollback or new survey cannot expose isolation conclusions
        and tuning results from different versions.
        """
        with self._lock:
            snapshot = self._repo.get_hall_snapshot(hall_id)
            if snapshot.latest is None:
                self._repo.ensure_hall(hall_id)
                snapshot = self._repo.get_hall_snapshot(hall_id)
            assert snapshot.latest is not None
            return {
                "hall_id": hall_id,
                "latest": snapshot.latest.to_dict(),
                "revisions": [r.to_dict() for r in snapshot.revisions],
                "echo_holds": [h.to_dict() for h in snapshot.echo_holds],
            }

    def rollback_hall(self, hall_id: str, target_revision_id: int) -> dict[str, Any]:
        """Roll back hall state and advance policy fencing to isolate stale accumulators."""
        with self._lock:
            receipt = self._repo.rollback_to_revision(hall_id, target_revision_id)
            acc = self._accumulators.get(hall_id)
            if acc is None:
                acc = MicroBatchVoicingAccumulator(config=self._acc_config)
                self._accumulators[hall_id] = acc
            acc.reset_from_checkpoint(
                weights=receipt.restored_weights,
                policy_version=receipt.new_policy_version,
                tuning_pass=receipt.restored_tuning_pass,
            )
            return {"rollback": receipt.to_dict()}

    def retract_hall_batch(
        self,
        hall_id: str,
        batch_key: str,
        reason: str = "late_zone_retraction",
    ) -> dict[str, Any]:
        """Cancel a committed batch's acoustic contribution using exact subtraction."""
        with self._lock:
            receipt = self._repo.retract_batch(hall_id, batch_key, reason=reason)
            return {"retraction": receipt.to_dict()}
