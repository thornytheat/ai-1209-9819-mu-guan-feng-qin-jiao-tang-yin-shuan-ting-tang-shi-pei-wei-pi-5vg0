"""Data contracts for shifted acoustic moment statistics and normalized stops."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResonanceScaleConfig:
    """Numerical thresholds for zero-variance guards and resonance weighting."""

    variance_eps: float = 1e-12
    resonance_temperature: float = 4.0
    max_z_clip: float = 8.0
    rt60_weight: float = 0.45
    pressure_weight: float = 0.25
    brightness_weight: float = 0.30


@dataclass(frozen=True)
class AcousticMomentStats:
    """Shifted centered first and second moments for one acoustic band."""

    feature_name: str
    count: int
    anchor: float
    mean: float
    variance: float
    stddev: float
    zero_variance_guarded: bool
    is_empty: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "anchor": self.anchor,
            "mean": self.mean,
            "variance": self.variance,
            "stddev": self.stddev,
            "zero_variance_guarded": self.zero_variance_guarded,
            "is_empty": self.is_empty,
        }


@dataclass(frozen=True)
class NormalizedStopFeature:
    """Aligned and bounded feature vector for a single active organ stop."""

    stop_id: str
    division: str
    zone_id: str
    survey_ts: int
    rt60_z: float
    pressure_z: float
    brightness_z: float
    resonance_weight: float
    acoustic_fit_score: float
    target_fit: float

    def canonical_key(self) -> tuple[str, str, str, int]:
        return (self.zone_id, self.division, self.stop_id, self.survey_ts)

    def to_dict(self) -> dict[str, object]:
        return {
            "stop_id": self.stop_id,
            "division": self.division,
            "zone_id": self.zone_id,
            "survey_ts": self.survey_ts,
            "rt60_z": self.rt60_z,
            "pressure_z": self.pressure_z,
            "brightness_z": self.brightness_z,
            "resonance_weight": self.resonance_weight,
            "acoustic_fit_score": self.acoustic_fit_score,
            "target_fit": self.target_fit,
        }


@dataclass(frozen=True)
class DivisionNormBundle:
    """Normalized stop features paired with exact band moment diagnostics."""

    rt60_stats: AcousticMomentStats
    pressure_stats: AcousticMomentStats
    brightness_stats: AcousticMomentStats
    features: tuple[NormalizedStopFeature, ...]
    active_count: int
    masked_skipped: int
