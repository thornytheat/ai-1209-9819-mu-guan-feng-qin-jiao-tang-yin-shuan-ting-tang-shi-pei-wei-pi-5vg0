"""Micro-batch ranking weight accumulator with L2 cap, decay, and policy fencing."""

from .contracts import (
    StalePolicyFenceError,
    VoicingAccConfig,
    VoicingWeights,
    WeightStepReceipt,
)
from .service import (
    MicroBatchVoicingAccumulator,
    clip_gradient_l2,
    effective_tuning_rate,
    score_stop_with_weights,
)

__all__ = [
    "MicroBatchVoicingAccumulator",
    "StalePolicyFenceError",
    "VoicingAccConfig",
    "VoicingWeights",
    "WeightStepReceipt",
    "clip_gradient_l2",
    "effective_tuning_rate",
    "score_stop_with_weights",
]
