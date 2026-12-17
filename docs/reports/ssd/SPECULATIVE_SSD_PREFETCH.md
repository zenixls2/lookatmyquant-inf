# Speculative-window SSD KV prefetch

Implementation work in progress. Do not enable as a qualified default.

## Actual-Q consumer update

The experimental split executor now consumes actual-Q-ranked demand pages in
both index-only and advisory-preload arms, with identical final selection,
budgets and required-miss fallback. This is no longer frozen-query replay.
See [NATIVE_SSD_ACTUAL_QUERY_RANKED.md](NATIVE_SSD_ACTUAL_QUERY_RANKED.md) for the contract and full accounting.

The first AC-gated 128-token ABBA screen matched all 1,024 nonresident IDs,
prefill picks, windows and selection/payload hashes. Preload raised total reads
by 15.398% (DFlash2) / 18.999% (DSpark) and slightly reduced demand hit rates.
Nominal throughput changes were +3.040% / +0.077%; the DFlash2 result includes
a slow control outlier and is not an established gain. Matching memory-fit
screens verified another 1,024 exact IDs with zero SSD/feature resources or
continuation commands. All actual-Q results remain diagnostic: per-visit host
waits are included, physical SSD latency/overlap is not established, and this
new attention policy has not passed fresh full-corpus/retrieval qualification.

## Implemented native interfaces

`native_model_checkpoint_ssd_prefetch(owner, rows)` starts the exact-policy
historical snapshot before either drafter runs. Matching encode joins and
consumes it automatically. `native_model_checkpoint_ssd_prefetch_stats`
reports submissions, completions, consumption, discards, failures, worker
duration and boundary wait. Finish/reset/destruction join before archive
mutation. Memory-fitting owners launch no job.

Separately, `native_ssd_async_*` in `native_ssd_slot.h` provides persistent
worker execution of the previous query/index-ranked selector. Submit copies
queries and visibility into bounded storage. The caller exclusively leases
the archive slot until wait returns, even if poll reports readiness. Results
expire on the next submit. This API is available for feature-conditioned
prediction work; it is not used by the current sink/recent decoder policy.

Local verification after merging both components: 10 benchmark/model tests
passed with the standalone build; seven async/index slot tests passed.
The worker's CPU/read-overlap experiment used a 64 MiB uncached archive and
17,039,360 `pread` bytes in each mode: synchronous 517.351 ms versus async
504.778 ms (1.025x), worker 504.699 ms, exposed wait 493.351 ms. Allocation
was bounded at 2,145,300 bytes. This is not inference throughput or physical
SSD-device byte telemetry.

### First actual-checkpoint scheduling screen

Short shared-loop width-eight ABBA, 128 outputs, 32 sink tokens, eight recent
pages, four readers, nonresident recent history. Four SSD slots were active.
AC was checked before/after each run; GPU clock frequency was not measured.
This deliberately small page budget is not a newly qualified sparse policy.

| Drafter | Synchronous tok/s | Async tok/s | Change |
|---|---:|---:|---:|
| DFlash2 Metal Q4 | 15.448736 | 15.795507 | +2.245% |
| DSpark Metal BF16 | 15.219304 | 14.976459 | −1.596% |

All 1,024 generated IDs and all acceptance windows matched their respective
synchronous controls. Both drafters accepted 108 proposals in 19 rounds.
Every async request was consumed, with zero failures/discards. Mean ready
counts were 18/19 (DFlash2) and 19/19 (DSpark). Mean exposed boundary wait
was 0.4545/0.1640 ms across the entire decode respectively.
Archive reads were unchanged: 21,233,664 bytes for DFlash2 and 21,495,808 for
DSpark. Control rates varied 15.160–15.737 for DFlash2 and 15.074–15.364 for
DSpark; observed speed changes are not sufficient promotion evidence.
Raw: `~/kv-cache-validation/ssd-prefetch-short-{dflash2,dspark}-*`.

## Scope and correctness

### Long-window DFlash2 result

The 1,088-output, capacity-1152, 128-recent-page ordered-attention ABBA
screen measured synchronous 14.748638 / 14.843001 versus asynchronous
15.840122 / 15.704661 tokens/s. Matched means were **14.795819 → 15.772391
(+6.600%)**. All 4,352 output IDs and complete acceptance windows matched:
948 accepted proposals, 139 verification rounds in every run. Both modes
read 1,255,931,904 archive bytes. Each candidate submitted and consumed all
139 requests without failures or discards. Mean worker duration was
5.579122 seconds; exposed wait was 0.855468 seconds. Mean target GPU time
was 58.707457 versus 58.682278 seconds. This is I/O overlap, not faster
target arithmetic. AC was checked before/after each run; GPU frequency
was not measured. Four SSD slots were active. This nonresident-history
policy is not a comparison against the faster retained-recent/sink path
or the historical best dense decoder.

Raw: `~/kv-cache-validation/ssd-prefetch-long-dflash2-*`.

The same long-window DSpark/MTP ABBA screen measured synchronous
14.735213 / 14.786323 versus asynchronous 15.726035 / 15.850096 tokens/s.
Matched means were **14.760768 → 15.788065 (+6.960%)**. All 4,352 output
IDs and acceptance windows matched (948 accepted proposals, 139 rounds).
Read bytes remained 1,256,194,048. All 139 requests were consumed with
zero failures; mean worker time was 5.539758 seconds and exposed wait
0.718405 seconds. Mean target GPU time was 59.063238 versus 59.054971
seconds. Four SSD slots were active, with AC checked before/after each run.
No GPU frequency measurements were collected. Together the two long
screens checked 8,704 token IDs and support hiding boundary I/O under
drafting, not changing the attention policy.

Raw: `~/kv-cache-validation/ssd-prefetch-long-dspark-*`.

### Full-corpus unchanged-policy validation

Teacher-forced width-eight runs at capacity 1152 with the same explicit
ordered speculative kernel configuration, 32 sinks, 128 recent pages and
four read workers compared synchronous staging against
`--ssd-prefetch-validation`. All three complete 1,088-position FP32 logit
files were SHA-256-identical between modes:

| Corpus | PPL change vs upstream | Cumulative vs accepted MLX-backed |
|---|---:|---:|
| Documentation | +0.212466518% | −0.008626709% |
| Literature | −0.061802733% | −0.164510254% |
| Code | +0.525320979% | −0.266567053% |

Every absolute and cumulative quality gate passed. Checksums:

- Documentation: `fab7e5ae2e08cecd14d0201c43b6a1cc105d54317d0533b9eae8126c07db905f`
- Literature: `2e87f6f1452e9619a30772de248a760072444bfb6d6662012abf6e9761cd4159`
- Code: `cb10d1190c9fd03fa22bfce14d74426b678f608477f5c7057d9ba968de62734d`

These checks establish zero incremental numerical regression for async
staging at this policy/context, not quality for a new prediction-based
eviction policy or a larger context. Raw:
`~/kv-cache-validation/ssd-prefetch-quality-{corpus}-{sync,async}*`.

This experiment applies to Inkling's existing native DSpark/MTP and DFlash2
verifiers. It is not a compatible Qwen4 drafter implementation.

The memory threshold is the explicitly configured resident KV budget, not an
estimate of free system memory. When the existing SSD setup determines that
the entire context fits that budget, prefetch must be a no-op.

There are two distinct changes to investigate:

1. **Lookahead scheduling:** the verifier window width is known before
   drafting. Load its committed historical snapshot asynchronously during
   drafting. Keep existing sink/recent selections, descriptors, order and
   arithmetic unchanged. No future/rejected KV may enter the archive.
2. **Feature-conditioned page prediction:** rank likely historical pages
   using future draft features and a validated mapping to target queries.
   This is not implemented by the scheduling flag and must not be inferred
   from it. The separate experimental feature path below implements this
   hinting mechanism, without changing attention selection. Token IDs and
   draft hidden states are not target queries.

The first path provides a controlled correctness/performance baseline for
the second. Index-ranked query-dependent staging is also tested separately;
its inputs and page selections must be held fixed when measuring asynchronous
execution. Neither path establishes that sparse attention matches dense
attention at a larger context.

## Experiment interface

`tools/benchmarks/bench_native_target_checkpoint.py --ssd-speculative-prefetch` requires a
DSpark or DFlash2 checkpoint and greedy width-eight verification. The ordinary
run without the flag is the synchronous control.

`--ssd-prefetch-validation` is a separate teacher-only diagnostic for
full-logit comparisons. It exercises asynchronous staging followed by
an immediate consumer wait, without a drafter; its speed is not a measure
of speculative overlap.

`tools/benchmarks/bench_ssd_speculative_prefetch.py` runs control / prefetch / prefetch / control
serially, checks AC power before and after every run, records raw reports,
and compares exact output IDs and complete acceptance windows. It refuses to
overwrite a run or accept an experiment with zero active SSD slots.

Example after building the candidate:

```sh
caffeinate -i .venv/bin/python tools/benchmarks/bench_ssd_speculative_prefetch.py \
  --build-dir "$HOME/kv-cache-validation/standalone-speculative-prefetch-build" \
  --kernel-config native_kernel_speculative_config.json \
  --reference "$HOME/kv-cache-validation/standalone-shared-long-reference.json" \
  --ssd-dir "$HOME/kv-cache-validation" \
  --dflash2-checkpoint "$HOME/kv-cache-validation/inco-dflash2" \
  --preset 1088 --ssd-recent-pages 128 --ssd-read-workers 4 \
  --output-prefix "$HOME/kv-cache-validation/ssd-speculative-dflash2"
```

Use the same ordered-attention configuration for both groups. Measure the
resident-recent/retained-sink path separately: it already avoids most archive
reads and therefore leaves much less I/O latency to hide.

## Experimental future-feature path

`--ssd-feature-prefetch` is separate from window scheduling. It uses a
bounded 16-exemplar FIFO, cosine nearest-neighbor transfer (threshold 0),
and four ranked historical pages per query. The bank pairs **accepted**
target final hidden with its same-input-row, per-visit prepared Q.
Transferred Q is an approximate proxy, not an architectural conversion.

- DFlash2 uses completed future head-input hidden while its target-head
  projection runs.
- DSpark uses completed backbone hidden while sequential Markov/head work
  runs. This is explicitly a domain-shifted heuristic: backbone hidden is
  not Markov-corrected hidden.
- Draft feature rows 1..n−1 map to verifier input rows 0..n−2. No feature
  is silently fabricated for the final verifier row.
- A persistent CPU worker ranks and reads predicted pages into a bounded
  per-slot hot cache. Ordinary unchanged-policy staging can reuse those
  bytes. Predicted-page stages are never bound to attention.
- GPU Q capture retains every recurrent row at its scheduler-specified
  offset. This diagnostic adds copies/dispatches; it is not free.
- All readers join before ordinary staging, archive mutation, reset,
  accounting, or destruction. Missing/weak signals leave attention unchanged.

`--ssd-feature-observe` enables identical capture, exemplar and cache
allocations without prediction reads. It is the matched feature control,
not the original zero-cache control. Teacher mode may use observation
without a drafter to validate GPU capture numerics.

Use `tools/benchmarks/bench_ssd_speculative_prefetch.py --prefetch-kind feature` for
observe / predict / predict / observe comparisons. Window and feature
experiments cannot be combined. Reports contain `ssd_feature_profile`:
allocated/capture/cache bytes, extra archive reads, cache hits, CPU
prediction/worker/wait times, accepted-row coverage, predicted-page recall
against actual target-Q index ranking, and newest-index baseline recall.
Recall excludes mandatory sink/partial-boundary pages. Actual-Q and
newest-index rankings use metadata only, so diagnostics must report zero
SSD reads and cannot artificially warm the cache.

This mechanism does not yet establish an end-to-end speedup or permit
prediction-based eviction. See `native_ssd_feature_predictor.md` for
representation and ownership contracts.

### First feature-guided checkpoint screen

Shared-loop, 128 outputs, capacity 192, 32 sink tokens and eight recent
pages, four readers. Both drafters used observe/predict/predict/observe
controls with identical capture and cache allocations. AC power was checked
before and after each run; GPU frequency was not measured.

| Drafter | Observe tok/s | Predict tok/s | Change | Target-Q ranked-page recall | Newest-index recall |
|---|---:|---:|---:|---:|---:|
| DFlash2 | 15.480016 | 15.374523 | −0.681% | 95.056% | 50.816% |
| DSpark | 15.086693 | 15.114253 | +0.183% | 91.857% | 48.871% |

All 1,024 generated IDs and complete verification windows matched their
respective controls. Observation controls also matched the earlier ordinary
same-policy controls. Both candidates recorded zero failures and zero
diagnostic reads. Their accepted-row coverage was approximately 96.6%.
Recall is agreement with the actual target-Q **index ranking**, not retained
attention mass or a model-quality metric; this short fixture has few
historical pages and does not establish long-context prediction accuracy.

Prediction added 19,992,576 / 21,262,336 application read bytes for
DFlash2 / DSpark. Total slot reads increased from 13,107,200 bytes to
34,607,104 / 36,139,008 bytes (2.64× / 2.76×). Allocations reported
19,222,728 bytes in both arms, including 1,646,592 capture bytes and
1,184,256 hot-cache bytes. There is no demonstrated throughput benefit;
retain opt-in status. The longer matched feature screen is separate.

Raw: `~/kv-cache-validation/ssd-feature-short-{dflash2,dspark}-*.json`.

### Longer feature screen and capture qualification

At 1,088 outputs, capacity 1152, 128 recent pages and otherwise identical
settings, feature prediction remained slower:

| Drafter | Observe tok/s | Predict tok/s | Change | Target-Q ranking recall | Newest-index recall |
|---|---:|---:|---:|---:|---:|
| DFlash2 | 14.175729 | 13.488943 | −4.845% | 88.731% | 5.807% |
| DSpark | 14.408175 | 13.580421 | −5.745% | 81.148% | 5.680% |

All 8,704 output IDs and verification windows matched within each drafter.
Prediction added 639,008,768 / 562,941,952 application read bytes, with
total reads 1,888,321,536 / 1,812,516,864 versus 1,216,348,160 in
observation controls. Mean exposed worker wait was 4.794 / 3.499 seconds.
Zero failures and zero diagnostic reads; AC checked at each run boundary.
The newest-index comparator is a simple page-ranking heuristic, **not**
the actual-query index selector or the strongest historical SSD control.
Good approximate ranking cannot justify fetching pages the unchanged
sink/recent attention policy does not consume. Do not promote this path.
Raw: `~/kv-cache-validation/ssd-feature-long-{dflash2,dspark}-*.json`.

GPU Q-capture observation also passed all three 1,088-position teacher
corpora. Complete FP32 logit SHA-256 values matched the qualified synchronous
same-policy files exactly. Upstream PPL changes were +0.212467% /
−0.061803% / +0.525321%; cumulative changes versus accepted MLX-backed
were −0.008627% / −0.164510% / −0.266567%. All gates passed.
This validates capture, not feature-guided eviction or larger contexts.
Raw: `~/kv-cache-validation/ssd-feature-observe-quality-*`.

### Feature-requested memory-fit no-op

Actual DSpark and DFlash2 control/feature runs at capacity 192 with 128
recent pages confirmed that enabling the feature does not activate offload
when the configured resident budget fits KV. Each candidate reproduced all
128 control IDs, prefill picks and complete verification windows.
SSD slots, reads, writes, staging/ring/index bytes, feature bank/capture/cache
bytes and all feature counters were zero. The native enable function also
returns before its first allocation when there are no SSD slots.

`tools/checks/check_ssd_feature_memory_fit.py --control REPORT --candidate REPORT` checks
this contract and rejects absent counters, extra feature resources, different
resident KV allocations, or token/schedule mismatches. Three negative/positive
CPU tests passed. This is a feature-resource no-op, not a claim that loading
the model or running Metal itself allocates nothing.
Raw: `~/kv-cache-validation/ssd-feature-fit-{dflash2,dspark}-*.json`.

## Evidence required before promotion

- Native synchronous/asynchronous index staging returns identical page bytes,
  descriptors and selections; input ownership and failure cases pass.
- Decoder commit, rejection, reset and teardown cannot race archive readers.
- Memory-fitting configurations perform no archive reads for prefetch.
- Actual DSpark and DFlash2 runs preserve complete token and acceptance traces.
- Record worker duration, exposed wait, bytes, bounded allocations and total
  decode time. A lower submit latency is not an end-to-end speedup.
- Preserve all corpus quality gates, including zero cumulative perplexity
  regression. Feature-guided eviction needs its own full qualification.
