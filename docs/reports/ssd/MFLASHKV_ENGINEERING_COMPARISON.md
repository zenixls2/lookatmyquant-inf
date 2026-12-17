# MFlashKV / MSA2 engineering comparison

Reviewed 2026-12-11. Upstream source revision:
`bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8`.
This is a source/paper review, not a reproduction of MiniMax performance.

Implementation update: an opt-in diagnostic actual-Q-ranked consumer is now
connected to the full-model split executor. Its matched advisory-preload
comparison and limitations are recorded in [NATIVE_SSD_ACTUAL_QUERY_RANKED.md](NATIVE_SSD_ACTUAL_QUERY_RANKED.md).
Production attention remains the qualified sink/recent policy; the new path
still uses per-visit host completion waits, not accelerator-driven I/O.

## The crucial distinction

MFlashKV does not merely run an SSD reader on another thread. MSA2 changes
the model's selection contract: layer `l`'s indexer consumes the pre-MoE
residual of layer `l-2`, and its selected block IDs **are the final set
consumed by attention**. Continued training adapts the Index Branch and
learned pooling. Target-layer selection and corrective reads are eliminated.
This is layer lookahead within the same token/block, not a dependency on
DSpark or DFlash2 token prediction.

Our native draft-feature predictor instead transfers queries from a bounded
bank of committed feature/query exemplars. Its predictions are advisory.
Production attention still consumes the existing sink/recent selection.
Predicting actual-query-ranked pages accurately does not imply that the
sink/recent loader will consume those pages.

## Critical path

The paper defines the available window as:

```
A_l = MoE_time(l-2) + layer_time(l-1)
selection_and_planning(l) + fetch_to_ready(l) <= A_l
```

Its sufficient schedule is selection/planning during source MoE, followed
by reads during the intervening layer. Late reads still delay attention;
selected blocks are never dropped to meet a deadline.

The storage API exposes separate submit and finish operations. Submit
issues the first wave and returns; finish drains it and issues remaining
waves. Consequently, oversize miss batches need not all be in flight
during the useful compute window. Worst-layer misses and tail completion
latency matter, not just average IOPS.

## Mechanisms and portability

| Mechanism | MiniMax design | Our current implementation / implication |
|---|---|---|
| Early selection | Trained two-layer lookahead; final attention set | Untrained draft-feature query transfer; advisory pages |
| Resident index | Learned four-token Softmax Pool + FP4; 18 bytes/token/layer | Mean-key page index; no equivalent trained compression |
| Read unit | Shared-KV MQA, FP8, 16 tokens in one 4 KiB block | Inkling GQA, separate FP16 K/V; eight tokens per head per 4 KiB page |
| Reuse | Deduplicate across eight speculative queries before reading | Need demand-policy-aligned deduplication and admission |
| Cache | One global exact-LRU GPU pool across layers/requests | Bounded per-slot caches; static quotas can strand capacity |
| Buffer ownership | Three block tables; consumption-ordered plans | Preallocated buffers and explicit reader lifetime protection |
| I/O submission | Accelerator-driven NVMe/RDMA or Ascend UDMA | Native CPU workers and filesystem `pread` into shared Metal storage |
| Completion | Device stream/graph dependency | Boundary joins; actual-Q CPU ranking cannot use an unsubmitted GPU Q |
| Startup | Prefill selections warm decode cache | Potential portable improvement without changing attention policy |

The public CUDA local backend requires Linux, Hopper or newer, exported
NVMe queues/doorbells and an exclusive-controller kernel module. Remote
CUDA uses DOCA GPUNetIO/RoCE; Ascend uses AIV/UDMA. These are not available
through ordinary public Metal APIs on our M3/macOS system. Shared memory
removes a copy, not filesystem submission or CPU wake-up latency.

Their model layout is also not a drop-in optimization for immutable
Inkling weights: changing GQA to shared-KV MQA or adopting their FP8
representation changes model/cache numerics.

## Our measured evidence

Matched long-fixture window preloading, with the **same sink/recent policy**:

| Drafter | Synchronous tok/s | Async window tok/s | Change |
|---|---:|---:|---:|
| DFlash2 | 14.795819 | 15.772391 | +6.600% |
| Intuit DSpark | 14.760768 | 15.788065 | +6.960% |

All 8,704 generated IDs across the eight runs matched. Application read
bytes were unchanged; full-corpus sync/async logits also matched exactly
and passed the quality gates. These controls are not the historical best
retained-sink implementation or an actual-query-ranked attention baseline.

In contrast, long-fixture feature prediction slowed DFlash2 by 4.845% and
DSpark by 5.745%. Recall against actual-Q index rankings was 88.731% and
81.148%, respectively, but added reads were approximately 639 MB and
563 MB per run. The unchanged sink/recent consumer did not require much
of that predicted working set. Recall is not attention-mass coverage or
proof of quality.

## Engineering priorities

1. Align predicted pages with the consumer's demand policy. Measure total
   preload plus demand bytes and demand-only hits/misses.
2. Separate preparation, issue, independent compute and readiness explicitly.
   Measure deadline slack and exposed wait per consuming layer/window.
3. Deduplicate speculative query selections, reserve destinations before I/O,
   cap in-flight batches and prioritize likely-to-be-used pages.
4. Warm from actually consumed prefill pages; investigate cross-layer cache
   pooling with fixed memory budgets and in-flight reader protection.
5. For model-independent exact prefetch, preserve actual target selection and
   a miss fallback. Do not consume an untrained early selection as final.
6. A genuine MSA2-like final early selector requires adaptation/training and
   full corpus/retrieval qualification; it is not achieved by C scheduling alone.

Our decoder currently prepares Q and consumes it in one unsubmitted command
buffer. Actual-Q CPU-ranked end-to-end SSD attention therefore needs a new
split submission/readiness contract. Frozen-query CPU replay can compare
page traffic and payload parity, but cannot demonstrate end-to-end latency
hiding or equivalent attention quality.

## Sources

- [MiniMax announcement](https://www.minimax.io/blog/mflashkv-open)
- [Paper, sections 4–7](https://github.com/MiniMax-AI/MFlashKV/blob/bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8/docs/MFlashKV-MiniMax.pdf)
- [Transport design](https://github.com/MiniMax-AI/MFlashKV/blob/bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8/DESIGN.md)
- [API / ownership / wave scheduling](https://github.com/MiniMax-AI/MFlashKV/blob/bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8/API_IOLINK.md)
- Local measurements: [SPECULATIVE_SSD_PREFETCH.md](SPECULATIVE_SSD_PREFETCH.md).
