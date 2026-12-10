"""Command-line interface providing demo, bench, fault-replay, and serve commands."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Sequence

from organ_hall_voicing.http_api import create_http_server
from organ_hall_voicing.nave_acoustic_in.service import load_hall_records
from organ_hall_voicing.pipeline import OrganVoicingPipeline
from organ_hall_voicing.voicing_equiv_probe.service import (
    generate_synthetic_cathedral_stops,
    probe_linear_memory,
    run_fault_replay_probe,
    run_parity_probe,
)


def _default_sample_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "sample_data" / "cathedral_nave_a.json"
    return candidate if candidate.exists() else None


def run_demo_command(sample_path: str | None = None) -> dict[str, Any]:
    """Run an end-to-end voicing commit, parity check, and diagnostics summary."""
    pipeline = OrganVoicingPipeline(db_path=":memory:")
    try:
        resolved = Path(sample_path) if sample_path else _default_sample_path()
        if resolved is not None and resolved.exists():
            hall_id, cutoff_ts, policy_ver, records = load_hall_records(resolved)
        else:
            hall_id = "st_aurelia_cathedral"
            cutoff_ts = 1730419200
            policy_ver = 1
            records = generate_synthetic_cathedral_stops(count=18, cutoff_ts=cutoff_ts)

        commit_out = pipeline.commit_voicing_batch(
            hall_id=hall_id,
            batch_key="demo_commit_001",
            records=records,
            cutoff_ts=cutoff_ts,
            expected_revision=0,
            policy_version=policy_ver,
            micro_batch_size=3,
        )
        parity = run_parity_probe(records=records, cutoff_ts=cutoff_ts, hall_id=hall_id)
        revisions = pipeline.get_revisions(hall_id)
        return {
            "command": "demo",
            "hall_id": hall_id,
            "commit_result": commit_out,
            "parity_passed": parity.passed,
            "max_score_drift": parity.max_score_drift,
            "max_weight_drift": parity.max_weight_drift,
            "revision_count": len(revisions["revisions"]),
        }
    finally:
        pipeline.close()


def run_bench_command(items: int = 120, batches: int = 8) -> dict[str, Any]:
    """Benchmark micro-batch voicing throughput, p95 latency, and peak traced memory."""
    if items <= 0 or batches <= 0:
        raise ValueError("--items and --batches must be positive integers")

    pipeline = OrganVoicingPipeline(db_path=":memory:")
    latencies_ms: list[float] = []
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    try:
        t_start = time.perf_counter()
        cutoff_ts = 1730419200
        for batch_idx in range(batches):
            records = generate_synthetic_cathedral_stops(
                count=items,
                cutoff_ts=cutoff_ts,
                seed=9819 + batch_idx,
            )
            t0 = time.perf_counter()
            pipeline.commit_voicing_batch(
                hall_id="bench_cathedral",
                batch_key=f"bench_batch_{batch_idx:04d}",
                records=records,
                cutoff_ts=cutoff_ts,
                micro_batch_size=16,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        elapsed_sec = max(time.perf_counter() - t_start, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
        total_items = items * batches
        return {
            "command": "bench",
            "items_per_batch": items,
            "batches": batches,
            "total_items": total_items,
            "elapsed_sec": round(elapsed_sec, 4),
            "throughput_items_per_sec": round(total_items / elapsed_sec, 2),
            "p95_ms": round(sorted_lat[p95_idx], 3),
            "peak_memory_kb": round(peak_bytes / 1024.0, 3),
        }
    finally:
        if not was_tracing:
            tracemalloc.stop()
        pipeline.close()


def run_fault_replay_command(cutoff_ts: int = 1730419200) -> dict[str, Any]:
    """Execute parity invariance, retraction/rollback fault replay, and memory probe."""
    parity = run_parity_probe(cutoff_ts=cutoff_ts)
    fault = run_fault_replay_probe(cutoff_ts=cutoff_ts)
    memory = probe_linear_memory(small_n=120, large_n=480)
    return {
        "command": "fault-replay",
        "all_ok": parity.passed and fault.all_passed and memory.linear_bounded,
        "parity": parity.to_dict(),
        "fault_replay": fault.to_dict(),
        "memory_probe": memory.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="organ-hall-voicing",
        description="Pipe-organ stop voicing and cathedral hall acoustic shard alignment CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run structured voicing pipeline diagnostics.")
    demo_p.add_argument("--sample", type=str, default=None, help="Optional JSON survey file.")

    bench_p = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and memory.")
    bench_p.add_argument("--items", type=int, default=120, help="Stop records per batch.")
    bench_p.add_argument("--batches", type=int, default=8, help="Number of sequential batches.")

    sub.add_parser("fault-replay", help="Run parity, retraction, rollback, and memory probes.")

    serve_p = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer API.")
    serve_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address.")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind TCP port.")
    serve_p.add_argument(
        "--db",
        type=str,
        default=os.environ.get("ORGAN_VOICING_DB", ":memory:"),
        help="SQLite WAL file path or :memory:.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo_command(args.sample), indent=2, ensure_ascii=False))
        return 0

    if args.command == "bench":
        print(json.dumps(run_bench_command(args.items, args.batches), indent=2, ensure_ascii=False))
        return 0

    if args.command == "fault-replay":
        report = run_fault_replay_command()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["all_ok"] else 1

    if args.command == "serve":
        server, pipeline = create_http_server(args.host, args.port, args.db)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": args.port,
                        "db": args.db,
                    }
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
