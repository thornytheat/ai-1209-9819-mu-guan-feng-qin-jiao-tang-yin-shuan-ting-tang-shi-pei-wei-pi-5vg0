"""Tests for HTTP routing, ephemeral localhost smoke endpoint, and CLI commands."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from organ_hall_voicing.cli import (
    main as cli_main,
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from organ_hall_voicing.http_api import VoicingRouter, create_http_server
from organ_hall_voicing.pipeline import OrganVoicingPipeline


SAMPLE_RECORDS = [
    {
        "stop_id": "principal_8",
        "division": "great",
        "zone_id": "nave_west",
        "survey_ts": 1730416000,
        "rt60_sec": 3.4,
        "wind_pressure_pa": 840.0,
        "harmonic_brightness": 0.72,
        "resonance_peak_db": 5.8,
        "target_fit": 0.85,
    },
    {
        "stop_id": "bourdon_16",
        "division": "pedal",
        "zone_id": "choir_north",
        "survey_ts": 1730416100,
        "rt60_sec": 3.6,
        "wind_pressure_pa": 890.0,
        "harmonic_brightness": 0.44,
        "resonance_peak_db": 4.9,
        "target_fit": 0.80,
    },
]


class TestApiAndCli(unittest.TestCase):
    def test_router_healthz_and_routes_manifest(self) -> None:
        pipeline = OrganVoicingPipeline(":memory:")
        try:
            router = VoicingRouter(pipeline)
            status_h, body_h = router.dispatch("GET", "/healthz")
            self.assertEqual(status_h, 200)
            self.assertEqual(body_h["status"], "ok")

            status_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            paths = {r["path"] for r in body_r["routes"]}
            self.assertIn("/api/v1/voicing/commit", paths)
            self.assertIn("/api/v1/voicing/rollback", paths)
            self.assertIn("/api/v1/voicing/retract", paths)
        finally:
            pipeline.close()

    def test_router_commit_revisions_retract_and_rollback_flow(self) -> None:
        pipeline = OrganVoicingPipeline(":memory:")
        try:
            router = VoicingRouter(pipeline)
            commit_payload = json.dumps(
                {
                    "hall_id": "abbey_main",
                    "batch_key": "http_batch_1",
                    "cutoff_ts": 1730419200,
                    "expected_revision": 0,
                    "policy_version": 1,
                    "records": SAMPLE_RECORDS,
                }
            ).encode("utf-8")
            st1, res1 = router.dispatch("POST", "/api/v1/voicing/commit", commit_payload)
            self.assertEqual(st1, 200)
            self.assertEqual(res1["commit"]["revision_id"], 1)

            st_rev, res_rev = router.dispatch("GET", "/api/v1/voicing/revisions?hall_id=abbey_main")
            self.assertEqual(st_rev, 200)
            self.assertEqual(res_rev["latest"]["revision_id"], 1)

            retract_body = json.dumps({"hall_id": "abbey_main", "batch_key": "http_batch_1"}).encode("utf-8")
            st_ret, res_ret = router.dispatch("POST", "/api/v1/voicing/retract", retract_body)
            self.assertEqual(st_ret, 200)
            self.assertEqual(res_ret["retraction"]["active_stop_count_after"], 0)

            rb_body = json.dumps({"hall_id": "abbey_main", "target_revision_id": 0}).encode("utf-8")
            st_rb, res_rb = router.dispatch("POST", "/api/v1/voicing/rollback", rb_body)
            self.assertEqual(st_rb, 200)
            self.assertEqual(res_rb["rollback"]["new_policy_version"], 2)

            stale_payload = json.dumps(
                {
                    "hall_id": "abbey_main",
                    "batch_key": "http_batch_stale",
                    "cutoff_ts": 1730419200,
                    "policy_version": 1,
                    "records": SAMPLE_RECORDS,
                }
            ).encode("utf-8")
            st_stale, _ = router.dispatch("POST", "/api/v1/voicing/commit", stale_payload)
            self.assertEqual(st_stale, 409)
        finally:
            pipeline.close()

    def test_router_error_status_codes(self) -> None:
        pipeline = OrganVoicingPipeline(":memory:")
        try:
            router = VoicingRouter(pipeline)
            st404, _ = router.dispatch("GET", "/unknown/endpoint")
            self.assertEqual(st404, 404)
            st400, _ = router.dispatch("POST", "/api/v1/voicing/commit", b"{bad json")
            self.assertEqual(st400, 400)
        finally:
            pipeline.close()

    def test_ephemeral_localhost_http_smoke(self) -> None:
        server, pipeline = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = int(server.server_address[1])
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipeline.close()

    def test_cli_demo_bench_and_fault_replay_commands(self) -> None:
        demo_out = run_demo_command()
        self.assertTrue(demo_out["parity_passed"])
        self.assertGreaterEqual(demo_out["revision_count"], 2)

        bench_out = run_bench_command(items=40, batches=4)
        self.assertEqual(bench_out["total_items"], 160)
        self.assertGreater(bench_out["throughput_items_per_sec"], 0.0)
        self.assertGreater(bench_out["peak_memory_kb"], 0.0)

        fault_out = run_fault_replay_command()
        self.assertTrue(fault_out["all_ok"])

    def test_cli_main_stdout_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "demo")


if __name__ == "__main__":
    unittest.main()
