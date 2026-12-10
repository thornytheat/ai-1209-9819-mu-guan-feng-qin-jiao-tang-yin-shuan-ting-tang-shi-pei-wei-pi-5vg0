"""Services for causal cutoff filtering, mask exclusion, and canonical slicing."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Iterable, Sequence

from .contracts import (
    BatchSlice,
    CausalWindowConfig,
    IngestionReport,
    StopDivisionRecord,
)


def canonical_stop_key(record: StopDivisionRecord) -> tuple[str, str, str, int]:
    """Build deterministic ordering key independent of arrival sequence."""
    return (
        record.zone_id,
        record.division,
        record.stop_id,
        record.survey_ts,
    )


def _passes_causal_cutoff(record: StopDivisionRecord, config: CausalWindowConfig) -> str:
    """Classify record against causal timestamp boundaries."""
    if config.allow_equal_cutoff:
        if record.survey_ts > config.cutoff_ts:
            return "future"
    else:
        if record.survey_ts >= config.cutoff_ts:
            return "future"
    if record.survey_ts < config.min_survey_ts:
        return "stale_floor"
    return "ok"


def _passes_mask_and_domain_guards(
    record: StopDivisionRecord,
    config: CausalWindowConfig,
) -> str:
    """Classify muted ranks, sentinel padding rows, and malformed physics values."""
    if record.is_sentinel_slot():
        return "padding"
    if record.muted:
        return "muted"
    if not record.is_finite_measurement():
        return "invalid"
    if config.drop_non_positive_rt60 and record.rt60_sec <= 0.0:
        return "invalid"
    if record.wind_pressure_pa < 0.0:
        return "invalid"
    return "ok"


def filter_active_stops(
    records: Iterable[StopDivisionRecord],
    config: CausalWindowConfig,
    hall_id: str = "default_hall",
    canonical_sort: bool = True,
) -> IngestionReport:
    """Filter out future timestamps, muted ranks, and padding sentinels.

    The returned active_records tuple is strictly isolated from masked or
    post-cutoff rows and ordered canonically when canonical_sort is True.
    """
    active: list[StopDivisionRecord] = []
    total_input = 0
    excluded_future = 0
    excluded_stale_floor = 0
    excluded_muted = 0
    excluded_padding = 0
    excluded_invalid = 0

    for record in records:
        total_input += 1
        mask_status = _passes_mask_and_domain_guards(record, config)
        if mask_status == "padding":
            excluded_padding += 1
            continue
        if mask_status == "muted":
            excluded_muted += 1
            continue
        if mask_status == "invalid":
            excluded_invalid += 1
            continue

        causal_status = _passes_causal_cutoff(record, config)
        if causal_status == "future":
            excluded_future += 1
            continue
        if causal_status == "stale_floor":
            excluded_stale_floor += 1
            continue

        active.append(record)

    if canonical_sort:
        active.sort(key=canonical_stop_key)

    return IngestionReport(
        hall_id=hall_id,
        total_input=total_input,
        active_records=tuple(active),
        excluded_future=excluded_future,
        excluded_stale_floor=excluded_stale_floor,
        excluded_muted=excluded_muted,
        excluded_padding=excluded_padding,
        excluded_invalid=excluded_invalid,
    )


def slice_micro_batches(
    records: Sequence[StopDivisionRecord],
    config: CausalWindowConfig,
    micro_batch_size: int,
    hall_id: str = "default_hall",
) -> tuple[list[BatchSlice], IngestionReport]:
    """Filter records and partition active stops into deterministic micro-batches.

    Empty micro-batches are never emitted; when all rows are excluded, an empty
    slice list is returned alongside full exclusion diagnostics.
    """
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be a positive integer")

    report = filter_active_stops(
        records=records,
        config=config,
        hall_id=hall_id,
        canonical_sort=True,
    )
    active = report.active_records
    if not active:
        return [], report

    slices: list[BatchSlice] = []
    total_active = len(active)
    for idx, start in enumerate(range(0, total_active, micro_batch_size)):
        chunk = active[start : start + micro_batch_size]
        zones = sorted({item.zone_id for item in chunk})
        zone_scope = zones[0] if len(zones) == 1 else ",".join(zones)
        slices.append(
            BatchSlice(
                slice_index=idx,
                zone_scope=zone_scope,
                records=chunk,
                active_count=len(chunk),
                excluded_count=report.excluded_total if idx == 0 else 0,
            )
        )
    return slices, report


def partition_by_zone(
    records: Sequence[StopDivisionRecord],
    config: CausalWindowConfig,
    hall_id: str = "default_hall",
) -> tuple[dict[str, tuple[StopDivisionRecord, ...]], IngestionReport]:
    """Group causally valid, unmasked stop records by acoustic zone in sorted order."""
    report = filter_active_stops(
        records=records,
        config=config,
        hall_id=hall_id,
        canonical_sort=True,
    )
    grouped: dict[str, list[StopDivisionRecord]] = defaultdict(list)
    for rec in report.active_records:
        grouped[rec.zone_id].append(rec)

    ordered: dict[str, tuple[StopDivisionRecord, ...]] = {}
    for zone_id in sorted(grouped.keys()):
        zone_items = sorted(grouped[zone_id], key=canonical_stop_key)
        ordered[zone_id] = tuple(zone_items)
    return ordered, report


def load_hall_records(path: str | Path) -> tuple[str, int, int, tuple[StopDivisionRecord, ...]]:
    """Load a hall acoustic survey JSON file into typed records."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    hall_id = str(raw.get("hall_id", "unknown_hall"))
    cutoff_ts = int(raw.get("cutoff_ts", 0))
    policy_version = int(raw.get("policy_version", 1))
    items = tuple(StopDivisionRecord.from_dict(item) for item in raw.get("records", ()))
    return hall_id, cutoff_ts, policy_version, items
