# Research results

See the [Qwen4 optimization bulletin board](qwen4-optimization-board.md) for the current Apple Silicon experiments.

Historical results on an Apple M3 with 24 GB unified memory, using the
Inkling-2-Mini-LookAtMyQuant-3.9GB checkpoint. The throughput records below
are from the preceding research lab; the quality results were also reproduced
using the exported standalone runtime.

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

| Corpus | Standalone PPL change vs upstream | Cumulative vs accepted MLX-backed | Top-1 agreement | Mean KL (nats) |
|---|---:|---:|---:|---:|
| Documentation | +0.214% | −0.007% | 98.438% | 0.002235 |
| Literature | −0.062% | −0.165% | 97.702% | 0.001445 |
| Code | +0.525% | −0.267% | 97.059% | 0.006112 |

The exported runtime passed all quality gates using 1,088 teacher-forced
positions per corpus, context capacity 1152, the shared-loop architecture,
and `native_kernel_config.json`. Each complete FP32 logit file matched the
previously qualified standalone file by SHA-256. The largest next-token
accuracy degradation was 0.184 percentage points.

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
16-input/16-output request. The exported dense decoder passed the
full-corpus requalification described above; this does not establish
quality at the server's larger SSD-backed context capacity.

## Remaining research

- Improve exact recurrent MoE and draft verification costs.
- Establish long-context SSD quality and memory/throughput trade-offs.
- Reproduce the matched controls and meet the throughput target without
  violating any quality gate.
