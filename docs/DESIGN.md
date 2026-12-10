# Architecture & Numerical Design

## 1. Domain Problem

When voicing a pipe organ inside a vaulted cathedral nave or abbey chapel, acoustic engineers survey stop divisions (Great, Swell, Choir, Positiv, Pedal) across multiple reverberation zones. Surveys arrive in uneven micro-batches, out-of-order zone shards, or padded diagnostic frames containing muted ciphering ranks and post-cutoff maintenance readings.

A naive ranking pipeline suffers from four silent numerical failure modes:
- Future survey readings or muted/padded placeholder stops leak into baseline statistics.
- High-offset measurements (such as wind-chest pressure or scaled acoustic baselines) suffer catastrophic precision loss during variance calculation.
- Floating-point rounding drift causes single-item, micro-batch, shuffled, and multi-zone reductions to diverge.
- Late-zone retractions or revision rollbacks leave stale downstream gradient accumulators corrupting subsequent tuning passes.

`organ_hall_voicing` eliminates these failure modes using pure Python 3.11 standard library primitives.

## 2. Acyclic Module Dependency Graph

Dependencies flow strictly downward through public package facades (`__init__.py`, `contracts.py`, `service.py`):

```text
Layer 0: nave_acoustic_in
Layer 1: reverb_stop_norm          (depends on nave_acoustic_in)
Layer 2: rank_pipe_reduce          (depends on reverb_stop_norm)
Layer 3: echo_outlier_gate         (depends on rank_pipe_reduce)
         voicing_weight_acc        (depends on reverb_stop_norm, rank_pipe_reduce)
Layer 4: organ_wal_repo            (depends on rank_pipe_reduce, echo_outlier_gate, voicing_weight_acc)
Layer 5: voicing_equiv_probe       (depends on all 6 lower subpackages)
Top:     pipeline -> http_api / cli
```

## 3. Core Numerical & Concurrency Guarantees

### Causal Cutoff & Mask Isolation (`nave_acoustic_in`)
Every incoming record is checked against padding flags, sentinel prefixes (`__PAD`, `PAD_`, `SENTINEL_`), muted flags, finiteness guards, and the survey timestamp boundary (`survey_ts <= cutoff_ts`). Excluded rows contribute zero count and zero weight before canonical sorting by `(zone_id, division, stop_id, survey_ts)`.

### Shifted Centered Moments & Bounded Scaling (`reverb_stop_norm`)
First and second moments are computed by anchoring every band to its exact minimum value before summing shifted residuals with full-precision floating-point summation. Constant, single-element, and empty divisions trigger explicit zero-variance guards returning safe `0.0` z-scores. Resonance-peak weights shift scaled decibel peaks by their maximum prior to exponentiation, preventing overflow and underflow across extreme dynamic ranges.

### Compensated `(hi, lo)` Pair & Canonical Shard Reduction (`rank_pipe_reduce`)
Each shard summary stores score, weight, and RT60 deviation totals as `(hi, lo)` error-free sum pairs using exact two-component addition and merging. Merging shards in canonical `(zone_id, shard_id)` order preserves extended significand precision across arbitrary batch partitions, and subtracting a retracted shard's `(hi, lo)` pair cancels back to the exact prior aggregate.

### Outlier Gating & Stale Policy Rejection (`echo_outlier_gate`)
Zone shards are audited against the active `policy_version`, dead-zone score floors, RT60 peak ceilings, and robust median absolute deviation across fresh peer shards. Severe flutter-echo or dead-zone anomalies are quarantined with zero weight; moderate drift is smoothly attenuated. Surviving zone logits pass through max-shifted softmax normalization. The per-shard attenuation factor is the single decay signal shared by the ledger merge (score and resonance-weight pairs) and by the gradient accumulator, so a moderate decay corrects the persisted voicing weights (`weights_json`) in the same atomic revision as the score totals; quarantined zones contribute neither.

### Partition-Invariant Resonance Weight Reference (`reverb_stop_norm` + pipeline)
Resonance-peak softmax weights are computed once over the full causally valid hall population and handed to every micro-batch through a canonical-key reference map (in addition to the shared shifted moments). Consequently each stop's `resonance_weight`, and therefore the merged `weight_pair` ledger total, is identical across single-item, micro-batch, full-batch, shuffled, reversed-zone, and padded executions rather than re-normalized inside each slice.

### Micro-Batch Gradient Accumulation & Fencing (`voicing_weight_acc`)
Per-stop gradients are folded into compensated `(hi, lo)` pairs without mutating ranking weights until an explicit step commits. Each gradient is multiplied by its zone's gate attenuation factor (quarantined factors are zero and those features are excluded upstream). Step updates apply L2 norm capping and exponential tuning-pass decay. Every accumulation and step call validates `policy_version`, rejecting stale callers immediately. Canonical fold order plus compensated pairs keep the committed weight vector exact across arbitrary batch splits and shuffled arrival order.

### WAL Revision Ledger & Rollback Isolation (`organ_wal_repo`)
SQLite runs in `WAL` journal mode with `isolation_level=None` and explicit `BEGIN IMMEDIATE` transactions. Duplicate `batch_key` retries with identical payload digests return deduplicated receipts; mutated payloads raise conflict errors. Rollback restores target checkpoint weights and aggregates while incrementing `policy_version`, fencing out any stale accumulators, shard gates, or delayed commits. The revisions read path (`get_hall_snapshot`) pins `latest`, the full revision ledger, and `echo_holds` inside one read transaction so concurrent rollback and new-survey writers can never make a reader observe isolation conclusions and tuning results from different versions.

## 4. Phase-2 Extension Opportunities

- **Cross-hall transfer priors**: Share annealed acoustic-fit weight priors across cathedrals with similar vault volume-to-RT60 ratios.
- **Per-division wind-chest coupling**: Model pressure sag when full-organ reed and mixture ranks draw simultaneously from a shared bellows reservoir.
- **Streaming WAL replication hook**: Emit append-only revision digests to an external observer queue after each `COMMIT`.
