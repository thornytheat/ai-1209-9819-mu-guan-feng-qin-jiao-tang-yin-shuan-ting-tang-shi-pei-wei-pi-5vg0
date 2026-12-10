> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Organ Hall Voicing (`organ_hall_voicing`)

Pipe-organ stop division alignment and cathedral nave reverberation shard aggregation engine built exclusively on the Python 3.11 standard library.

It scores and ranks organ stop configurations across partitioned acoustic zones while preserving strict numerical invariance across single-item, micro-batch, full-batch, shuffled, multi-zone, and padded executions.

## Quickstart

Run the full unit test suite and local CLI probes directly with Python 3.11 (no third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

Run built-in diagnostic, benchmark, and fault-replay probes:

```bash
PYTHONPATH=src python3 -m organ_hall_voicing.cli demo
PYTHONPATH=src python3 -m organ_hall_voicing.cli bench --items 120 --batches 8
PYTHONPATH=src python3 -m organ_hall_voicing.cli fault-replay
```

Launch the standard-library HTTP API locally:

```bash
PYTHONPATH=src python3 -m organ_hall_voicing.cli serve --host 127.0.0.1 --port 8080 --db /tmp/organ_voicing.db
```

## Architecture & Subpackages

The codebase is organized as a strict acyclic dependency graph of seven domain subpackages under `src/organ_hall_voicing/`, plus a thin orchestration pipeline, HTTP router, and CLI entrypoint:

- `nave_acoustic_in`: Ingests organ stop survey records, enforces causal survey-date cutoffs, excludes muted ranks and padding sentinels, and emits canonically ordered micro-batches and zone partitions.
- `reverb_stop_norm`: Computes anchor-shifted centered moments for RT60 reverberation bands, wind-chest pressure, and flue harmonic brightness with zero-variance and empty-division guards, plus max-shifted resonance-peak weighting.
- `rank_pipe_reduce`: Performs error-free compensated `(hi, lo)` pair arithmetic and canonical stop-rank reduction across acoustic zone shards, preserving exact invariance across partitioning strategies and exact cancellation under late-zone retraction.
- `echo_outlier_gate`: Identifies flutter-echo peaks and dead-zone acoustic collapses via robust median deviation scoring, enforces voicing-policy version rejection, and computes overflow/underflow-safe softmax weights over surviving zones.
- `voicing_weight_acc`: Accumulates micro-batch acoustic-fit ranking gradients in compensated pairs with L2 norm capping, tuning-pass decay scheduling, and voicing-policy version fencing.
- `organ_wal_repo`: Persists hall revisions (`organ_revisions`), idempotent commits (`hall_commits`), and quarantined zone holds (`echo_holds`) in SQLite WAL mode with `BEGIN IMMEDIATE` optimistic concurrency, late-zone retraction, and policy-fenced rollback.
- `voicing_equiv_probe`: Runs six-mode execution parity checks (full, single-item, micro-batch, shuffled, reversed multi-zone, and padded/future-injected), cross-module fault replay, and `tracemalloc` linear memory bounds verification.

## HTTP API & Sample Datasets

Available JSON endpoints served by `ThreadingHTTPServer`:

- `GET /healthz`: Liveness and active SQLite journal mode status.
- `GET /routes`: Machine-readable manifest of registered endpoints.
- `POST /api/v1/voicing/commit`: Execute causal filtering, moment alignment, echo gating, gradient update, and atomic WAL commit.
- `GET /api/v1/voicing/revisions?hall_id=<id>`: Inspect latest active checkpoint, revision history, and quarantined echo holds.
- `POST /api/v1/voicing/retract`: Subtract a committed batch's exact acoustic delta from the active ledger.
- `POST /api/v1/voicing/rollback`: Restore an earlier revision and increment the monotonic voicing policy version to fence stale accumulators.

Sample cathedral and chapel acoustic surveys are included under `sample_data/cathedral_nave_a.json` and `sample_data/abbey_chapel_b.json`. Detailed design notes and API schemas live in [docs/DESIGN.md](docs/DESIGN.md) and [docs/SPEC.md](docs/SPEC.md).

## Phase-2 Extension Roadmap

Natural follow-on capabilities left open for future milestones:

1. **Multi-band octave RT60 tensor alignment**: Extend scalar RT60 alignment into 6-band octave-center arrays (125 Hz through 4 kHz) with per-band acoustic decay weights.
2. **Temperature & humidity compensation curves**: Incorporate sanctuary hygrometer readings into wind-chest pressure baseline drift models across seasonal tuning passes.
3. **Incremental WAL snapshot compaction**: Add periodic archival compaction of superseded `ROLLED_BACK` revision rows while preserving idempotent `batch_key` audit digests.

## Optional Docker Deployment

Container deployment on host port `18438` (mapped to container port `8080`):

```bash
docker compose up -d --build
```

Stop and remove the service:

```bash
docker compose down
```
