# Actual-Q split readiness: layer, model and target contracts

## Status

Implemented explicit, opt-in layer prepare/resume plus full-model and target
split execution APIs. Existing encode-only APIs retain their original submission
contract. The diagnostic executor propagates replacement commands through
recurrent/rowwise visits and into the target head/acceptance encoder.
Actual-query-ranked staging is now connected by the separate opt-in consumer
described in [NATIVE_SSD_ACTUAL_QUERY_RANKED.md](NATIVE_SSD_ACTUAL_QUERY_RANKED.md). The original contract screen
below still uses sink/recent selection and does not itself measure latency hiding.

The contract creates the missing boundary where CPU-ranked staging can safely
read the current target Q, rather than stale Q or a sink/recent preliminary pass.

## API and lifetime

```objc
native_layer_metal_split ticket = {0};  // caller-owned fixed storage
native_decoder_layer_prepare_split(&ticket, pipelines, bindings, source,
    kv, conv, tokens, kv_commit, q, k, v, hidden);
// Check success. No metadata has been staged/published by prepare.
// End every other encoder; shared encoder scopes must be closed BEFORE prepare.
[source commit];
[source waitUntilCompleted];
// Check Completed, not merely Scheduled or Committed.
// Rank bindings->prepared_q_capture.contents against the committed archive.
// Join any speculative preload worker before touching the same slot/cache.
// Load any missing actual-Q demand pages. Never substitute predicted selection.
// Fill SSD payload/descriptors/selection using the existing bounded buffers.
native_decoder_layer_resume_split(&ticket, destination, mlp_input, user);
// Check success, submit destination, complete the remaining model traversal.
// Publish accepted prefix only after successful whole-model completion.
```

Both APIs encode only; neither allocates, submits, waits nor reads Q on the CPU.
The caller must retain every borrowed resource through completion. Preparation
requires a distinct shared Q capture. Source completion is checked by resume,
as are device identity, fresh retained destination, unchanged KV/convolution
transactions and absence of an open shared encoder. A ticket cannot be prepared
twice or resumed twice. Readiness rejection leaves it live for retry; an actual
resume attempt consumes it even on an encoding failure.

Preparation runs the same projection, K/V convolution and attention-preparation
dispatches as the normal path. Resume runs attention, output projection,
post-attention convolution, MLP input, MoE and post-MoE convolution. Only a
successful resume publishes staged transaction metadata. Committed metadata
still changes only through the existing accepted-prefix finish APIs.
Preparation may write speculative K/V convolution history beyond the committed
prefix; cancellation must drain submitted GPU work before group cancellation
with accepted=0 and scratch reuse. Never free or overwrite resources while
either command is in flight. Discard a partially encoded failed destination.

## Verification (2026-12-11)

`tests/inkling/test_native_decoder_layer_metal_wiring.m` exercises the original and split
paths with the same fake leaf encoders, widths 1–8, projection/attention/conv
variants, and failure at every dispatch boundary. It checks no early staging,
no attention before readiness, balanced encoder endings, rejection of failed
sources, same/foreign-device destinations, submitted destinations, missing MLP
callbacks, changed transactions and repeated ticket consumption.
The wiring harness passed 10,200 split cases. The decoder-layer, model-checkpoint
and feature-predictor unittest modules passed all six tests, including standalone
link checks for the new exported symbols.

Actual GPU fixture `tests/inkling/test_native_layer_visit_checkpoint.m --split` submits and
waits for preparation, verifies finite CPU-visible actual Q, and resumes on a
new command. The normal and split runs both pass the independent CPU oracle.
SHA256 of all five stage outputs plus K/V tails matched exactly for all 12
captured visits: layers 0, 5, 6 and 23, positions 0/4/5, widths 4/1/1 (24
token-layer rows). AC power was verified, runs were serialized, frequency was
not measured. This is short captured-layer arithmetic/lifetime verification,
not corpus quality qualification.

Build:
`~/kv-cache-validation/layer-split-readiness-build`.
GPU logs:
`~/kv-cache-validation/layer-split-readiness-{single,split}.log`.
Input captures:
`~/kv-cache-validation/layer-visit-build/visit-{0,5,6,23}.bin`.

## Full-model / target execution (2026-12-11)

New entry points:

```objc
native_model_metal_encode_split(..., initial_command, queue, ...,
    ready_callback, user, &final_command);
native_model_checkpoint_encode_split(owner, initial_command, queue, initial,
    rows, ready_callback, user, &final_command);
native_target_checkpoint_encode_split(target, model, initial_command, queue,
    rows, acceptance, full_logits, prefill, ready_callback, user, &final_command);
// Check success: initial_command may already be completed.
// Only final_command is the unsubmitted tail that must be committed now.
[final_command commit];
[final_command waitUntilCompleted];
native_target_checkpoint_finish(target, accepted_rows);
```

The executor ends arithmetic encoding before preparation, completes the source,
then calls the readiness hook with CPU-visible actual Q. It retains the source
through ticket consumption, replaces `pending.command` before the resumed MLP
callback, and returns a retained final tail. The target writes head/logits and
optional GPU acceptance to that tail, never to a previously completed prefix.
Exceptions after submission are drained before cancelling all transactions.
Explicit cancellation of an unsubmitted tail also rolls back completed prefixes'
metadata; final GPU failure never accepts a partial traversal.

No SSD history or no Q capture means no split, callback, or additional command.
The executor itself deliberately creates Metal continuation command buffers and
waits at each split. It is **not** allocation-free or a production latency-hiding
claim. Profiling/shared-encoder scopes on the input are rejected.

With ranked mode disabled, the checkpoint wrapper prepares existing sink/recent
history before execution. That original callback screen is not a fair actual-Q
demand experiment. Ranked mode instead skips eager staging and connects the
consumer described in [NATIVE_SSD_ACTUAL_QUERY_RANKED.md](NATIVE_SSD_ACTUAL_QUERY_RANKED.md).

### Verification

The full-model CPU harness tests recurrent and fully rowwise schedules, widths
1–8, hidden carry on/off, every arithmetic/layer/readiness failure, first/later
command allocation failure, failed GPU prefixes, wait exceptions, cancelled
unsubmitted tails, failed final GPU tails, and no-SSD command identity.
Committed prefixes are unchanged on every failed/cancelled case.
It passes 10,058 full-model split cases; the combined layer/model/predictor,
performance-comparison and report-checker suite passes all 13 unittest tests.

Actual checkpoint smoke pairs, serialized on AC, capacity 192, width 8, sink 32:

| Drafter / resident budget | SSD slots | Completed-Q callbacks | Windows with replaced final command | Exact IDs/prefill/windows |
|---|---:|---:|---:|---|
| DFlash2 / 8 recent pages | 4 | 940 | 20 | Yes |
| DSpark / 8 recent pages | 4 | 952 | 20 | Yes |
| DFlash2 / 128 recent pages (fits) | 0 | 0 | 0 | Yes |
| DSpark / 128 recent pages (fits) | 0 | 0 | 0 | Yes |

Each pair compares 128 generated IDs per arm. Nonresident controls and split
runs have identical SSD read/write bytes. Memory-fit reports show zero SSD
ring/staging/index/feature allocations and all-zero feature counters. The
readiness hook only checks finite completed Q; it does **not** rank or load
pages. These runs exercise the real target head and CPU-computed speculative
acceptance/transaction finish; optional GPU acceptance was not enabled.
No GPU frequency or physical SSD service latency was measured.

Fixture-only `ssd_split_contract_test` selects this smoke path; it is not a
public performance CLI option. Reports are labeled `split-readiness-contract`
with `production_throughput_valid=false`; the performance comparator rejects them.
GPU timing fields cover the final command only, not all split segments.
`tools/checks/check_native_model_split_readiness.py` verifies parity/no-op reports without
claiming ranked attention or asynchronous overlap.

Build/logs/reports:
`~/kv-cache-validation/standalone-model-split-build`,
`~/kv-cache-validation/model-split-{build,tests,contract}.log`,
`~/kv-cache-validation/model-split-contract-{dflash2,dspark}[-fit]-{control,split,summary}.json`.

## Ranked consumer integration and remaining qualification

The opt-in actual-Q consumer now stages final demand pages with real completed Q
in both arms, joins advisory reads only at the first completed-Q boundary, and
counts demand, preload and archive-update reads separately. See the separate
ranked-consumer report for comparisons and the memory-fit no-op screen.

Per-visit host waits remain explicitly diagnostic. Removing them for production
requires a further GPU/readiness design. Full three-corpus gates, long-context
retrieval and repeated/historical-best throughput comparisons remain necessary
before promoting this changed attention policy.
