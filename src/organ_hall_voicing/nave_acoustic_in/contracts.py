"""Data contracts for pipe-organ stop division ingestion and slicing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


SENTINEL_STOP_PREFIXES = ("__PAD", "PAD_", "SENTINEL_")


@dataclass(frozen=True)
class StopDivisionRecord:
    """Single acoustic survey observation for one organ stop in a nave zone."""

    stop_id: str
    division: str
    zone_id: str
    survey_ts: int
    rt60_sec: float
    wind_pressure_pa: float
    harmonic_brightness: float
    resonance_peak_db: float
    muted: bool = False
    is_padding: bool = False
    target_fit: float = 0.5

    def is_finite_measurement(self) -> bool:
        """Return True when all numeric acoustic measurements are finite."""
        return (
            math.isfinite(self.rt60_sec)
            and math.isfinite(self.wind_pressure_pa)
            and math.isfinite(self.harmonic_brightness)
            and math.isfinite(self.resonance_peak_db)
            and math.isfinite(self.target_fit)
        )

    def is_sentinel_slot(self) -> bool:
        """Identify padding or sentinel placeholder rows."""
        if self.is_padding:
            return True
        if not self.stop_id or not self.zone_id:
            return True
        upper_id = self.stop_id.upper()
        return any(upper_id.startswith(prefix) for prefix in SENTINEL_STOP_PREFIXES)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StopDivisionRecord":
        """Construct a typed record from a raw JSON dictionary."""
        return cls(
            stop_id=str(payload.get("stop_id", "")),
            division=str(payload.get("division", "great")),
            zone_id=str(payload.get("zone_id", "")),
            survey_ts=int(payload.get("survey_ts", 0)),
            rt60_sec=float(payload.get("rt60_sec", 0.0)),
            wind_pressure_pa=float(payload.get("wind_pressure_pa", 0.0)),
            harmonic_brightness=float(payload.get("harmonic_brightness", 0.0)),
            resonance_peak_db=float(payload.get("resonance_peak_db", 0.0)),
            muted=bool(payload.get("muted", False)),
            is_padding=bool(payload.get("is_padding", False)),
            target_fit=float(payload.get("target_fit", 0.5)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible dictionary."""
        return {
            "stop_id": self.stop_id,
            "division": self.division,
            "zone_id": self.zone_id,
            "survey_ts": self.survey_ts,
            "rt60_sec": self.rt60_sec,
            "wind_pressure_pa": self.wind_pressure_pa,
            "harmonic_brightness": self.harmonic_brightness,
            "resonance_peak_db": self.resonance_peak_db,
            "muted": self.muted,
            "is_padding": self.is_padding,
            "target_fit": self.target_fit,
        }


@dataclass(frozen=True)
class CausalWindowConfig:
    """Window cutoff and mask exclusion rules for hall acoustic ingestion."""

    cutoff_ts: int
    min_survey_ts: int = 0
    allow_equal_cutoff: bool = True
    drop_non_positive_rt60: bool = True


@dataclass(frozen=True)
class BatchSlice:
    """Canonical micro-batch slice ready for normalization and reduction."""

    slice_index: int
    zone_scope: str
    records: tuple[StopDivisionRecord, ...]
    active_count: int
    excluded_count: int


@dataclass(frozen=True)
class IngestionReport:
    """Summary of causal cutoff and mask filtering over an acoustic batch."""

    hall_id: str
    total_input: int
    active_records: tuple[StopDivisionRecord, ...]
    excluded_future: int
    excluded_stale_floor: int
    excluded_muted: int
    excluded_padding: int
    excluded_invalid: int

    @property
    def excluded_total(self) -> int:
        return (
            self.excluded_future
            + self.excluded_stale_floor
            + self.excluded_muted
            + self.excluded_padding
            + self.excluded_invalid
        )
