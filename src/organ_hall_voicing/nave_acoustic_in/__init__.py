"""Nave acoustic input ingestion, causal filtering, and micro-batch slicing."""

from .contracts import (
    BatchSlice,
    CausalWindowConfig,
    IngestionReport,
    StopDivisionRecord,
)
from .service import (
    canonical_stop_key,
    filter_active_stops,
    load_hall_records,
    partition_by_zone,
    slice_micro_batches,
)

__all__ = [
    "BatchSlice",
    "CausalWindowConfig",
    "IngestionReport",
    "StopDivisionRecord",
    "canonical_stop_key",
    "filter_active_stops",
    "load_hall_records",
    "partition_by_zone",
    "slice_micro_batches",
]
