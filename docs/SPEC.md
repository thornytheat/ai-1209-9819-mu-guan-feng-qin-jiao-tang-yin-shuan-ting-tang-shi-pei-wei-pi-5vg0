# Technical Specification & Contracts

## 1. Input Record Schema (`StopDivisionRecord`)

| Field | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `stop_id` | `string` | Non-empty, non-sentinel | Organ stop identifier (e.g. `principal_8_great`) |
| `division` | `string` | Non-empty | Organ division (`great`, `swell`, `choir`, `positiv`, `pedal`) |
| `zone_id` | `string` | Non-empty | Cathedral acoustic survey zone |
| `survey_ts` | `int` | `<= cutoff_ts` (inclusive by default) | Unix epoch timestamp of acoustic measurement |
| `rt60_sec` | `float` | Finite, `> 0.0` | Measured reverberation decay time in seconds |
| `wind_pressure_pa` | `float` | Finite, `>= 0.0` | Wind-chest static pressure in Pascals |
| `harmonic_brightness` | `float` | Finite | Flue/reed harmonic brightness index |
| `resonance_peak_db` | `float` | Finite | Peak cavity resonance amplitude in decibels |
| `muted` | `bool` | Default `false` | When `true`, excluded with zero contribution |
| `is_padding` | `bool` | Default `false` | When `true`, excluded with zero contribution |
| `target_fit` | `float` | Finite, default `0.5` | Supervised acoustic-fit target score |

## 2. SQLite WAL Schema (`organ_wal_repo`)

- `organ_revisions(hall_id, revision_id, policy_version, tuning_pass, weights_json, score_hi, score_lo, weight_hi, weight_lo, active_stop_count, status, created_at)` — Primary key `(hall_id, revision_id)`. Status is `ACTIVE` or `ROLLED_BACK`.
- `hall_commits(batch_key, hall_id, zone_scope, revision_id, policy_version, expected_revision, delta_score_hi, delta_score_lo, delta_weight_hi, delta_weight_lo, delta_stop_count, status, payload_hash, created_at)` — Primary key `batch_key`. Status is `COMMITTED`, `RETRACTED`, or `ROLLED_BACK`.
- `echo_holds(hold_id, batch_key, hall_id, zone_id, policy_version, reason, severity_score, created_at)` — Autoincrement audit log of quarantined outlier or stale-policy shards.

## 3. HTTP API Endpoints

### `GET /healthz`
Returns `200 OK` with service status and active SQLite `journal_mode`.

### `GET /routes`
Returns `200 OK` listing all registered HTTP methods, paths, and summaries.

### `POST /api/v1/voicing/commit`
Request JSON:
```json
{
  "hall_id": "st_aurelia_cathedral",
  "batch_key": "survey_2026_w01",
  "cutoff_ts": 1730419200,
  "expected_revision": 0,
  "policy_version": 1,
  "micro_batch_size": 4,
  "records": []
}
```
Responses:
- `200 OK`: Commit receipt (`deduplicated` indicates idempotent replay), ingestion exclusion summary, echo gate verdicts/softmax weights, and weight step receipt.
- `400 Bad Request`: Malformed JSON or missing required fields.
- `409 Conflict`: Optimistic concurrency revision mismatch, stale `policy_version`, or `batch_key` payload digest collision.

### `GET /api/v1/voicing/revisions?hall_id=<hall_id>`
Returns `200 OK` with `latest`, `revisions`, and `echo_holds`. All three collections are read from one SQLite snapshot transaction, so a concurrent rollback or commit cannot mix the active tuning checkpoint (`weights_json` plus score/weight pairs) with a different revision ledger or isolation holds.

### `POST /api/v1/voicing/retract`
Request JSON: `{"hall_id": "...", "batch_key": "...", "reason": "late_zone_retraction"}`.
Returns `200 OK` with exact compensated post-retraction score pair and stop count, or `404`/`409` on missing/rolled-back commits.

### `POST /api/v1/voicing/rollback`
Request JSON: `{"hall_id": "...", "target_revision_id": 1}`.
Returns `200 OK` with restored checkpoint state and incremented `new_policy_version`.

## 4. CLI Subcommands

- `python3 -m organ_hall_voicing.cli demo [--sample <path>]`: Runs sample survey commit and six-mode parity check, emitting structured JSON.
- `python3 -m organ_hall_voicing.cli bench [--items N] [--batches B]`: Measures items/sec throughput, p95 latency in milliseconds, and `tracemalloc` peak memory in KiB.
- `python3 -m organ_hall_voicing.cli fault-replay`: Verifies six-mode parity invariance, late-zone retraction restoration, rollback policy fencing across modules, and linear heap scaling.
- `python3 -m organ_hall_voicing.cli serve [--host 0.0.0.0] [--port 8080] [--db :memory:]`: Starts the HTTP server.

## 5. Phase-2 Specification Extensions

- Support authenticated HMAC batch signatures alongside `payload_hash` for remote organ-builder survey uploads.
- Add optional read-only pagination (`limit`, `after_revision`) to `GET /api/v1/voicing/revisions` for long-lived cathedral installations.
