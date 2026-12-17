# Actual-Q-ranked SSD attention with advisory asynchronous preload

Adaptive follow-up: [NATIVE_SSD_ADAPTIVE.md](NATIVE_SSD_ADAPTIVE.md) documents the new native
unread-mass planner, radius summaries and bounded streaming Metal consumer.
They are now connected through the separate `ssd_adaptive_stream` fixture flag
at zero omission tolerance. Without that flag, the setting below still uses
the rejected fixed 1..16-page experiment, not adaptive streaming.

## Contract

This opt-in experimental path now consumes actual-Q-ranked pages in target
attention, rather than replaying frozen queries or retaining sink/recent selection.
It is **not production-qualified**. Both comparison arms use the diagnostic
split executor, including its per-visit GPU completion waits and command-buffer
allocation. It does not establish MiniMax-style device-driven latency hiding.

Set `NATIVE_SSD_ACTUAL_Q_RANKED=1` before checkpoint creation. Resident-budget
gating occurs before any SSD allocation. Nonresident mode currently requires
nonresident history (`NATIVE_SSD_RESIDENT_RECENT=0`), no retained sink, and
`recent_pages` in 1..16. Here that number is the ranked top-page budget, not a
newest-page policy. Enable the feature bank in both arms with the same top-page
budget, exemplar capacity and cache capacity.

Use `native_model_checkpoint_ssd_ranked_ready` with checkpoint/target split
encoding and pass the checkpoint owner as callback user. Ordinary encode is
rejected on ranked SSD owners, preventing accidental selection-policy fallback.
The callback:

1. Reads actual Q only after the source command successfully completes.
2. Joins the persistent advisory worker before any shared slot/cache access.
3. Ranks committed historical pages using actual Q in both arms.
4. Reads all required misses, regardless of prediction, then copies the exact
   deduplicated payload/descriptor/selection union into shared Metal buffers.
5. Resumes target attention; the target head and accepted-prefix transaction
   remain on the propagated final command.

Eager sink/recent staging is skipped in this path. Advisory reads can run while
the target's initial GPU prefix executes; `preload_inflight_at_q` records cases
still outstanding at the completed-Q boundary. This is host-side evidence of
outstanding requests, not a measured device/storage overlap timeline. Completion
of all advisory reads before demand is deliberately conservative; it can expose
unnecessary wait and cache pollution.

## Bounds and accounting

All application stage buffers, feature workers, captures and cache storage are
created before inference. The stage union reserves up to
`8 * (ceil(sink_tokens/8) + max_rows * top_pages + 1)` pages: different speculative
rows can choose different pages. Per-row final selection retains the same fixed
budget in both arms. No per-callback application allocation is introduced.
Metal command allocation and waits remain explicit diagnostic costs.

`ssd_ranked_profile` reports actual-Q visits, failures, demand-only reads/hits/
misses/time, selection and payload hashes, archive-update reads, advisory joins
at completed Q, outstanding joins and exposed CPU join time. Cache lookup counts
from the predictor are excluded from demand metrics. Partial-page archive
updates can read SSD too, so all application reads must satisfy:

```
total_read_bytes = preload_read_bytes + demand_read_bytes + archive_read_bytes
```

Neither application-cache hits nor these timings establish physical SSD
latency: OS/filesystem cache is not flushed. Hashes are deterministic FNV-1a
diagnostics, not cryptographic proof; tokens, prefill picks and complete
verification windows must also match.

## Reproduction

Build with `build_native_target_checkpoint.py`. Given the existing matched
`model-split-contract-{dflash2,dspark}-split.fixture.json` inputs and kernel
configuration in `~/kv-cache-validation`:

```sh
caffeinate -i .venv/bin/python tools/benchmarks/bench_ssd_actual_query_ranked.py \
  --build-dir ~/kv-cache-validation/standalone-ranked-attention-final-build
caffeinate -i .venv/bin/python tools/benchmarks/bench_ssd_actual_query_ranked.py \
  --build-dir ~/kv-cache-validation/standalone-ranked-attention-final-build \
  --memory-fit
```

The runner serializes control/candidate/candidate/control per drafter, checks
AC power at each boundary, and records full environment, JSON and stderr logs.
`compare_ssd_actual_query_ranked.py` rejects unmatched policy/resources,
different output/windows/prefill picks, different final selection/payload
hashes, unexercised prediction, missing completed-Q joins, failures or unaccounted
reads. Ordinary throughput comparators reject these diagnostic reports.

## Promotion

This is a new consumer/selection policy, so prior sink/recent corpus quality
results do not qualify it. Full three-corpus quality, retrieval, long-context
measurements, repeat timing and historical-best comparisons remain required
before promotion. Future optimization should prioritize demand-aligned admission,
deduplication across repeated shared-slot predictions, and narrower readiness
dependencies without sacrificing required-page fallback.

## First matched actual-checkpoint evidence

Serialized AC-gated ABBA for each drafter, capacity 192, 128 generated tokens,
width 8, 32 sink tokens, eight ranked top pages and four SSD readers. Both arms
use identical feature/capture/cache/staging allocations, actual-Q ranker, final
selection and fallback. All 1,024 nonresident output IDs, prefill picks and
verification windows matched. There were 940 DFlash2 / 952 DSpark completed-Q
demand visits per run, zero failures, and identical selection/payload hashes
across all four runs for each drafter.

| Drafter | Index-only tok/s | Advisory-preload tok/s | Nominal change | Total read ratio | Demand hit rate, control → preload |
|---|---:|---:|---:|---:|---:|
| DFlash2 | 14.168198 | 14.598918 | +3.040% | 1.153979× | 68.3949% → 68.2718% |
| DSpark | 14.432126 | 14.443272 | +0.077% | 1.189994× | 67.1852% → 66.9936% |

Mean end-to-end decode seconds were 8.979661 → 8.699796 for DFlash2 and
8.799814 → 8.793021 for DSpark. Wall time including prefill was
9.681596 → 9.404451 and 9.492406 → 9.496764 respectively.
The DFlash2 control runs differed substantially: 14.764834 vs 13.571562
tok/s, with demand CPU time 0.057605 vs 0.752774 seconds. Its positive average
is therefore **not an established gain**. No frequency measurement was made.

Application read bytes per run:

| Drafter / arm | Demand | Preload | Archive update | Total |
|---|---:|---:|---:|---:|
| DFlash2 / index only | 71,507,968 | 0 | 2,097,152 | 73,605,120 |
| DFlash2 / preload | 71,786,496 | 11,055,104 | 2,097,152 | 84,938,752 |
| DSpark / index only | 77,152,256 | 0 | 2,097,152 | 79,249,408 |
| DSpark / preload | 77,602,816 | 14,606,336 | 2,097,152 | 94,306,304 |

Every candidate had 18 DFlash2 / 19 DSpark advisory joins at completed Q.
All workers were already done at those boundaries (`preload_inflight_at_q=0`);
this does not prove device-level latency hiding. Cache pollution increased
demand misses slightly despite preloading. Keep the feature opt-in.

The same ABBA screen with 128 resident pages (KV fits) reproduced all 1,024
memory-fit IDs/prefill picks/windows, with zero SSD/feature resources, reads,
writes, callbacks and continuation commands in both arms. Total verified IDs
across the nonresident and memory-fit screens: 2,048.

CPU/build verification:

```
PASS: 10058 full-model split cases ... final-command propagation, drained rollback
PASS: 10200 split cases ... all dispatch failure positions
Ran 22 tests in 16.999s
OK
PASS: ranked sync/async archive equality, copied inputs, bounded busy queue,
      worker errors/reuse, parallel reads, pending destroy
```

Raw reports and strict summaries:
`~/kv-cache-validation/actual-query-ranked-{dflash2,dspark}[-fit]-*.json`.
Log: `~/kv-cache-validation/actual-query-ranked-final.log`.
Build: `~/kv-cache-validation/standalone-ranked-attention-final-build`.
Tests: `~/kv-cache-validation/ranked-attention-tests.log`.

## Fresh corpus and long-context qualification protocol

`qualify_ssd_actual_query_ranked.py` runs all three existing full 1,088-position
corpora for both drafters, index-only then advisory-preload, on the same ranked
eight-page budget and sink/fallback policy. It exports every native FP32 logit
and scores against fingerprinted upstream reference caches and the accepted
native reports using `tools.evaluation.eval_standalone_logits.evaluate`. All established gates
apply, including cumulative perplexity change at most zero. A gate failure is
recorded, not used to skip the remaining corpora.

The qualification-only `teacher_draft_features` fixture switch proposes from
the next teacher anchor using the real native drafter in **both** arms.
Proposal token IDs are discarded; actual verification inputs and accepted
prefixes come exclusively from the corpus. Only the candidate submits advisory
reads from those draft features. This is not a speculative acceptance-rate or
throughput benchmark.

The long-context fixture places a secret at token offset 512, outside the sink,
in a 2,048-token history. It compares dense native retrieval with both ranked
arms for both drafters. It retains expected/device-predicted answer IDs and
answer NLLs. This is a single synthetic retrieval fixture, not a retrieval suite.

Strict comparison checks identical outputs/windows, selection/payload hashes,
allocations and complete read accounting. SHA256 over **all** exported logits
adds a full-logit parity check independent of the selection hash. Raw exports
are deleted only after scoring, retaining hashes and per-position reports to
bound disk use; existing reports are never overwritten. OS caches are not
flushed and no physical SSD overlap claim is made.

```sh
caffeinate -i .venv/bin/python qualify_ssd_actual_query_ranked.py \
  --build-dir ~/kv-cache-validation/standalone-ranked-qualification-build
```

Results are written as `~/kv-cache-validation/ranked-qualification-*`;
`ranked-qualification-summary.json` is written only after all runs finish.
`promotion_allowed` remains false even if these checks pass: per-visit
synchronization, timing qualification and broader retrieval coverage remain.
