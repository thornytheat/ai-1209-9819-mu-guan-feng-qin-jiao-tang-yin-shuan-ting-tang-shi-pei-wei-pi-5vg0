"""Compensated (hi, lo) pair and canonical sorted stop-rank shard reducer."""

from .contracts import (
    CompensatedPair,
    HallAggregateState,
    ZoneShardSummary,
)
from .service import (
    add_scalar,
    build_zone_summaries,
    merge_pairs,
    merge_zone_summaries,
    reduce_stop_features,
    retract_zone_summary,
    sub_pairs,
    two_sum,
)

__all__ = [
    "CompensatedPair",
    "HallAggregateState",
    "ZoneShardSummary",
    "add_scalar",
    "build_zone_summaries",
    "merge_pairs",
    "merge_zone_summaries",
    "reduce_stop_features",
    "retract_zone_summary",
    "sub_pairs",
    "two_sum",
]
