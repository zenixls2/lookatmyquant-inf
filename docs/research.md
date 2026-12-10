# Research results

Historical results on an Apple M3 with 24 GB unified memory, using the
Inkling-2-Mini-LookAtMyQuant-3.9GB checkpoint. These are measurements from
the preceding research lab, not freshly reproduced results from this export.

| Backend | Short tok/s | Long tok/s |
|---|---:|---:|
| Original Python MLX | 18.765 | 17.850 |
| Historical native MLX-backed | 20.473 | 18.064 |
| Standalone Metal historical best | 19.283 | 17.409 |
| Research target | 26.271 | 24.990 |

The historical short/long fixtures generated 128/1088 tokens with capacities
192/1152. Best observed values are not matched experimental means.

Export smoke test: the standalone runtime built from this repository
reproduced all 128 expected shared-loop greedy tokens. The measured
10.344 tok/s was obtained on battery power and is not a matched performance
comparison with the AC-powered historical results.

| Corpus | Qualified standalone PPL change vs upstream | Cumulative vs accepted MLX-backed |
|---|---:|---:|
| Documentation | +0.214% | −0.007% |
| Literature | −0.062% | −0.165% |
| Code | +0.525% | −0.267% |

The historical serial-order speculative configuration produced bit-identical
1088-position logits on all three corpora, but was slower than serial
inference. The SSD ordered retained-sink configuration matched the preceding
ordered SSD logits exactly and passed the quality gates at capacity 1152.
At capacity 4224, 128 and 64 recent pages improved throughput in a matched
experiment but attained only 112/128 and 107/128 top-1 agreement with dense
attention. Those budgets were rejected.

The bounded convolution history and skipped intermediate vocabulary
projection reduced a previously swapping 12800-capacity server from
approximately 55 seconds to approximately 1.5 seconds total on a short
16-input/16-output request. Full-corpus requalification of those changes is
pending.

## Remaining research

- Requalify the current standalone snapshot.
- Improve exact recurrent MoE and draft verification costs.
- Establish long-context SSD quality and memory/throughput trade-offs.
- Reproduce the matched controls and meet the throughput target without
  violating any quality gate.
