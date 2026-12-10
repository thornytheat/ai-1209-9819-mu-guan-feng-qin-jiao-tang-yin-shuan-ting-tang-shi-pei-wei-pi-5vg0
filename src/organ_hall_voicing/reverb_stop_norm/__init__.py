"""Shifted centered acoustic moment alignment and resonance-safe feature scaling."""

from .contracts import (
    AcousticMomentStats,
    DivisionNormBundle,
    NormalizedStopFeature,
    ResonanceScaleConfig,
)
from .service import (
    compute_resonance_weights,
    compute_shifted_moments,
    normalize_stop_division,
    safe_z_score,
)

__all__ = [
    "AcousticMomentStats",
    "DivisionNormBundle",
    "NormalizedStopFeature",
    "ResonanceScaleConfig",
    "compute_resonance_weights",
    "compute_shifted_moments",
    "normalize_stop_division",
    "safe_z_score",
]
