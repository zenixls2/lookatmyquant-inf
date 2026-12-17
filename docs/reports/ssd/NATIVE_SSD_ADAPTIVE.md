# Adaptive SSD page selection and bounded streaming attention

Experimental, opt-in. **Connected to full-model split inference at zero omission
tolerance; not a qualified replacement for production sink/recent attention.**
Set fixture `ssd_adaptive_stream=true` together with `ssd_actual_q_ranked=true`.
The ranked flag alone still uses the earlier fixed-budget algorithm.

## Full-model integration (zero omission)

`native_model_checkpoint_ssd_stream_enable(owner, library, queue, chunk_pages)`
is called idle, after feature enable. Memory-fit owners return before any
allocation. Offloaded owners preallocate a context-capacity metadata planner,
CPU staging, and five tracked shared Metal slabs/state buffers. The native
benchmark uses 32 pages per chunk. Both index-only and advisory-preload arms
receive identical resources; the reported streaming allocation is 393,468
bytes at context 192. Existing model allocations remain separately reported.

At completed-Q readiness, join advisory cache users before demand reads,
enumerate every archived block/head through the planner with unknown upper
bounds and epsilon **zero**, and stream the bounded chunks. Each chunk command
completes before reusing its slab. Finalize the resident ring, causal tail and
learned sink exactly once. Only split resume can consume the completed result;
ordinary encode rejects a stale ready flag. KV append, gating, output/MoE and
transaction publication remain on the continuation. Failure paths drain any
submitted streaming command before model cancellation.

This deliberately uses no mass-based early stopping yet. Unknown score bounds
cannot silently become a page cutoff. It also creates/waits for Metal commands,
so it is neither fully allocation-free nor proof of MiniMax-style overlap.
No additional C payload buffers are allocated per chunk.

### Actual-checkpoint matched screen

AC-gated ABBA, shared-loop width 8, context 192, 128 outputs, four SSD readers,
32 sink tokens and the same advisory budget/cache in both arms:

| Drafter | Index-only tok/s | Advisory preload tok/s | Total read ratio |
|---|---:|---:|---:|
| DFlash2 | 12.879677 | 12.896334 | 1.021003 |
| DSpark | 12.680415 | 12.692558 | 1.028738 |

All 1,024 IDs across these eight offload runs, prefill picks, verification
windows, selection hashes and payload hashes matched within each drafter.
Per run DFlash2 consumed 56,688 pages in 2,140 chunks; DSpark consumed 59,120
pages in 2,200 chunks. No failures. The small timing differences do not
establish a throughput gain. Total reads include preload, demand **and**
partial-archive-update reads. Filesystem caches were not flushed.

Another eight memory-fit ABBA runs matched 1,024 IDs and schedules with zero
SSD slots/activity, feature/stream allocations, stream chunks/pages and
replacement commands. These measurements do not establish whole-model or
framework allocation freedom.

Evidence: `~/kv-cache-validation/adaptive-stream-{dflash2,dspark}[-fit]-*.json`,
`adaptive-stream-abba.log`, `adaptive-stream-fit.log`.
Build: `standalone-adaptive-stream-build`.

Full three-corpus and 2048-token retrieval qualification is launched separately
under `adaptive-qualification-*`; this screen is not corpus qualification.
The original fixed-budget ranker remains rejected.

```sh
.venv/bin/python tools/benchmarks/bench_ssd_actual_query_ranked.py --build-dir BUILD --adaptive-stream
.venv/bin/python tools/benchmarks/bench_ssd_actual_query_ranked.py --build-dir BUILD --adaptive-stream --memory-fit
.venv/bin/python qualify_ssd_actual_query_ranked.py --build-dir BUILD --adaptive-stream
```

## Why not threshold the page mean?

Mean-key top-k can omit an isolated high-score token. A threshold on those
same means cannot fix that cancellation, and many individually small pages
can collectively carry substantial probability. The native counterexample
in `tests/ssd/test_ssd_ranking_failure_modes.py` drops 99.9986% of attention mass.

Instead, separate the number of selected pages from simultaneous payload
capacity: iterate through a context-bounded metadata index, repeatedly reusing
a small payload slab, and stop only when an unread-mass bound permits it.

## Implemented native control plane

`native_ssd_adaptive.h/.c` owns a preallocated priority heap and chunk indices.
`begin` copies per-page **log mass upper bounds** and mandatory-page flags.
Callers mark every sink/recent/partial page they must protect. Protected pages
are issued first; remaining pages are ordered by upper bound. Draft prediction
does not provide a stopping certificate.

```
begin(page_bounds, protected_sink_recent, epsilon)
repeat:
    next(actual_kept_log_partition_LOWER_bound) -> chunk or finished
    read bounded chunk
    consume every page into persistent attention state
    complete()
```

There is no top-8/top-16 selection limit. The metadata allocation has an
explicit maximum context, and the payload chunk has a separate fixed size.
Exceeding metadata or payload capacity fails with `ENOSPC`, never truncates.
An unsuccessful read or GPU dispatch must abort the query after draining
outstanding work, not call `complete`.

For unread mass upper bound `U` and retained partition lower bound `Zlo`,
the scheduler uses the deliberately loose condition `U/Zlo <= epsilon`.
Since actual omitted probability is at most `U/(Zlo+U)`, this is conservative
given valid numerical input bounds. It recomputes the log-sum of all unread
bounds instead of subtracting dominating pages from a running total.
Unknown bounds (`+infinity`) force reading; epsilon zero reads every page.
No attention-mass tolerance by itself guarantees perplexity or task accuracy.

## Resident summary index

`native_ssd_slot_bounds_enable` allocates an optional radius index while the
archive is empty/idle. Disabled slots do not allocate or update it.
For each full eight-token page and KV head it stores L2 radii for dimensions
64 and 128 around the **existing stored FP16 mean**, including its rounding.

For positive scale `s`, query `q`, stored mean `mu` and radius `r`:

```
score_upper = s * (dot(q, mu) + norm(q) * r) + bias_upper
log_page_mass_upper = log(8) + score_upper
```

The scalar `bias_upper` MUST bound the complete relative-position score and
any additional numerical score margin. It is not safe to pass zero when
learned relative bias is enabled. If this bound is unavailable, pass infinity.
Partial/stale/unavailable summaries also return infinity. Truncation and
rejected suffixes invalidate affected summaries; completed page rewrites
recompute them. Unknown/nonfinite means cannot authorize omission.

FP64 arithmetic uses outward `nextafter` adjustments; this is engineering
conservatism, **not a formally verified interval implementation or a proof
covering Metal FP32 reduction errors**. The GPU integration must establish
its numerical margins before using a positive epsilon.

Radius storage is 128 bytes per eight-token block (16 bytes/token) in addition
to the existing mean index. `native_ssd_slot_bounds_allocated_bytes` reports
the full allocation independently of the older logical/live `index_bytes`
counter. L2 bounds may be loose and force all pages to be read. Metadata
scanning and index maintenance have not been performance-qualified.

`native_ssd_stage_read_chunk` reads explicit archive keys into a fixed stage
slab. Its metadata and payload capacities must both cover the chosen chunk.
It preserves page payloads and descriptors; it does not construct a full
history selection table.

## GPU consumer and numerical validation

`native_ssd_stream_metal.h/.m/.metal` provide reset/chunk/finish dispatches.
Persistent state is one FP32 weighted vector plus `(maximum, partition)`
per query row. Each chunk reuses the same page slab and bounded selection
table. Finish adds resident ring/current tail and the learned sink once.
The shader reuses existing native key scoring and learned relative-bias
arithmetic. It does not decompress or modify model weights.

These helpers allocate/submit/wait for nothing themselves. Callers must
ensure chunk uniqueness, payload visibility and lifetime, one reset/finish,
and transaction cancellation after draining submitted commands. Reordering
pages changes FP32 summation order; all-corpus quality must be measured.
**FP32 partition readback is not a certified lower bound** and must not be
fed directly into the stopping rule.

Memory-fit enable returns before allocation; the matched full-model screen
above verifies zero streaming resources and commands on that path. This is
not a whole-framework allocation claim.

## Component validation

CPU tests execute native C, not Python model inference:

```sh
.venv/bin/python -m unittest -v tests.ssd.test_native_ssd_adaptive tests.ssd.test_native_ssd_stream_metal
```

Verified: 257 pages through three-page chunks; zero-epsilon complete coverage;
collective low-score mass; mandatory recent pages; unknown-bound fallback;
pending-request and capacity errors; 64/128-dimensional bounds against actual
page scores with nonzero positional bias; partial/truncated/rebuilt pages;
salient-token recovery; exact SSD chunk payload parity; unchanged explicit
allocation counters over repeated queries. Objective-C and Metal compile
with warnings-as-errors / no-fast-math; persistent GPU state sizing is tested.

The opt-in GPU fixture passed 36 cases spanning dimensions 64/128,
heads 8/24, learned relative bias, windows, wrapped rings, causal tails,
reversed page order and chunks of 1/3/17. Added edge cases cover empty history,
empty resident rings, and sharp attention logits above 800:

```sh
caffeinate -i .venv/bin/python -m tests.ssd.test_native_ssd_stream_metal --gpu \
  --output ~/kv-cache-validation/ssd-adaptive-stream-gpu.json
```

Verified on the clear, serialized AC-powered GPU lane:

```text
PASS: 36 streaming GPU cases; max absolute error 5.96046448e-07
```

Every case passed `atol=5e-5, rtol=5e-5` against the independent FP64
materialized attention calculation rounded to FP32 output. The native
Objective-C/Metal consumer performed the GPU attention; Python only supplied
fixture inputs and the numerical oracle. The JSON report records every case,
error, and AC check and refuses to overwrite an existing report.

This component test alone validates neither full-model quality nor an adaptive
stopping bound. The full-model integration evidence is reported separately
above. No physical SSD latency or asynchronous-overlap result is established.

Next: finish the full-corpus/retrieval qualification of the integrated zero-
omission consumer. Establish conservative positional-bias and kept-partition
bounds before enabling nonzero omission tolerance. Keep
index-only and draft-prefetch arms identical in selection, protected pages,
resident cache budget and total preload-plus-demand accounting.
