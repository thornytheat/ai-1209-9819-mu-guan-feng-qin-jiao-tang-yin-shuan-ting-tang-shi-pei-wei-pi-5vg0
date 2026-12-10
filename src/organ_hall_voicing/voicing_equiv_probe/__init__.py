"""Batch-invariance verifier, fault-replay harness, and tracemalloc memory probe."""

from .contracts import (
    FaultReplayReport,
    MemoryProbeReport,
    ModeEvaluationSnapshot,
    ParityProbeReport,
)
from .service import (
    generate_synthetic_cathedral_stops,
    probe_linear_memory,
    run_fault_replay_probe,
    run_parity_probe,
)

__all__ = [
    "FaultReplayReport",
    "MemoryProbeReport",
    "ModeEvaluationSnapshot",
    "ParityProbeReport",
    "generate_synthetic_cathedral_stops",
    "probe_linear_memory",
    "run_fault_replay_probe",
    "run_parity_probe",
]
