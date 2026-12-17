# Frozen-query SSD replay diagnostic

This is **not end-to-end actual-query ranked model attention**. The model still
attends to the existing sink/recent selection. Replay uses real prepared Q
captured from that run, after GPU completion, to measure a hypothetical ranked
loader against exactly the same frozen queries and committed archive.

## Why the existing decoder cannot simply switch to actual-Q staging

`native_model_checkpoint_encode` and `native_model_metal_encode` promise encoding
only, without submitting or waiting on the caller-owned command buffer.
`native_decoder_layer_encode` prepares Q and encodes attention in that same
command buffer. `NativeSSDBridge.prepareSlot:queries:...` and
`native_ssd_stage_run` need CPU-readable Q **before** attention is encoded.
Reading the shared capture before command completion would be a race; using a
previous command's capture would be stale-query prediction, not actual Q.

A correct diagnostic decoder would need a separate split-command contract:
encode through preparation, end every active/shared/profiling encoder, submit
and wait, stage the actual Q-selected pages, then continue attention and later
visits on a new command buffer. Its transaction/error/cancellation lifetime must
span those submissions. This must happen per visit, including recurrent and
rowwise spans. Later Q depends on earlier attention output, so one unchanged
sink/recent pass followed by a ranked pass with its Q is **not** equivalent.
Production qualification would additionally require removing those per-visit
CPU/GPU waits. None of those contracts are changed here.

## API and measurement

After `native_model_checkpoint_ssd_feature_enable`, while idle, optionally call
`native_model_checkpoint_ssd_feature_replay_enable`. The extra three bounded CPU
stages allocate once; no replay-job allocations occur. Memory-fit owners succeed
without allocation. Query/feature training remains accepted-row-only.

During finish, before archive append, each captured accepted visit is replayed:

1. Invalidate the application's payload cache; rank/read the actual captured Q.
2. Invalidate that same cache; rank/read the predicted Q, if prediction covered
   this verification window.
3. Rank/read the **identical actual captured Q**, with identical visibility,
   sink/top-page policy and cache capacity.
4. Compare required-page descriptors, selection ordering, and payload bytes
   exactly between steps 1 and 3; clear the application cache afterward.

Fallback skips step 2 and therefore compares two cold actual-Q demands.
`native_model_checkpoint_ssd_feature_replay_stats` exposes cumulative visits,
failures, parity failures, per-arm read bytes, times, cache hits and cache misses.
`baseline_*` measures step 1; `preload_*` measures step 2; `demand_*` measures
step 3. **Demand hits/misses do not include predictor-side lookups, preloads, or
the production sink/recent loader.** Misses count successful whole-page preads;
exclude failed runs from hit-rate claims. Byte counters still include partial
reads on failures. Hits/misses count deduplicated physical stage-page requests,
not repeated row-wise membership in those pages. Baseline and advisory total I/O should be compared as
`baseline_read_bytes` versus `preload_read_bytes + demand_read_bytes`, not just
the reduced demand bytes.

Replay deliberately perturbs the live application cache, adds CPU reads, and
clears it afterward. It is diagnostic-only and must not be mixed into production
end-to-end timings. It does not flush OS/device caches; results do not establish
physical SSD latency or asynchronous overlap. Replay preload is synchronous;
the separately existing advisory worker is asynchronous. The benchmark must
label this `frozen-query-replay`, not `actual-query-e2e`, and must retain the
actual drafter feature-source/domain-shift labels.

## CPU-only verification

`python3 -m unittest tests.ssd.test_native_ssd_feature_predictor tests.inkling.test_native_model_checkpoint`
tests replay with correct, wrong and missing predictions, per-arm demand
hits/misses, exact selection/payload parity, bounded repeated runs, capacity
failure, GQA heads 8/16/24, query dimensions 64/128, multirow input, partial
committed pages, and sink/top-page policy. It also builds the checkpoint library
and validates exported replay APIs and null argument rejection. These tests
do not create a Metal device or execute GPU commands.

## Integrated checkpoint benchmark (2026-12-11)

`tools/benchmarks/bench_native_target_checkpoint.py --ssd-feature-prefetch --ssd-feature-replay`
enables this diagnostic after feature setup. It requires `--ssd-dir` and a
DSpark/DFlash2 drafter. Reports carry `benchmark_kind=frozen-query-replay`
and `production_throughput_valid=false`. The production comparison tool
rejects replay reports, including reports serialized with numeric false.
`tools/checks/check_ssd_frozen_query_replay.py REPORT` validates exercised nonresident
demand, prediction activity, all arm counters, zero failures and exact parity.
It reports total preload-plus-demand traffic and demand-only hits.

Actual checkpoint short diagnostic, capacity 192, 128 outputs, shared-loop,
width 8, sink 32, recent 8 pages, four readers, feature top-4 and capacity-16
bank, `ssd-prefetch-ordered-spec-config.json`:

| Drafter | Visits | Index-only bytes | Preload bytes | Demand bytes | Total / baseline | Demand hits / requests |
|---|---:|---:|---:|---:|---:|---:|
| DFlash2 native Q4 | 152 | 33,951,744 | 33,619,968 | 21,041,152 | 1.609965 | 3,152 / 8,289 (38.0263%) |
| DSpark | 160 | 37,060,608 | 35,725,312 | 23,625,728 | 1.601459 | 3,280 / 9,048 (36.2511%) |

Both arms used the same committed archive, frozen actual Q, sink/top-page
policy and application-cache capacity inside each replay. Both reports had
zero replay failures and zero descriptor/order/payload parity failures.
All 128 output IDs, prefill picks and verification windows per drafter also
matched the prior feature-observation controls. DSpark still uses the
domain-shifted backbone proxy, not a learned target-query predictor.

Baseline CPU replay times were 0.024138 / 0.028543 seconds; synchronous
preload-plus-demand times were 0.040914 / 0.050713 seconds, respectively.
These timings are order- and OS-cache-sensitive diagnostics, not physical
SSD latency, asynchronous overlap, or production model throughput.
AC power was verified before the serialized GPU runs. No frequency trace
was collected. No new attention policy or weights were introduced, and this
short screen is not full-corpus qualification of a ranked attention consumer.

Raw reports and checked summaries:
`~/kv-cache-validation/ssd-frozen-query-replay-{dflash2,dspark}{,-summary}.json`.
Build: `~/kv-cache-validation/standalone-frozen-query-replay-build`.

**Conclusion:** preloads reduce demand bytes, but the total application read
traffic rises about 60%. This does not justify promoting feature prediction.
The next decoder change remains the explicitly separate split submission /
actual-Q readiness contract described above; replay does not implement it.

The first layer-level prepare/resume boundary is now implemented and verified;
see [NATIVE_SSD_SPLIT_READINESS.md](NATIVE_SSD_SPLIT_READINESS.md). Full-model command propagation and ranked
SSD consumption remain separate, unfinished integration work.
