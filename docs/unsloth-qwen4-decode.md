# Separate investigation: Unsloth Qwen4 decode

Read-only research, 2026-12-11. No kernels were copied and no GPU benchmark
was run. Unsloth source pinned to
`5790ef81ef99f19b89bfc5b7300ddc50ebc58852`; local Qwen4 upstream inspected at
`0abf32d8cfdf5a4c414297c353867d416ef0cd96`.

**Qwen4 is explicitly supported**, including a default-enabled Apple MLX
path using vendored oMLX Metal kernels. Generic CUDA training speed claims
are not evidence of native Qwen4 decode performance.

## Relevant mechanisms

| Mechanism | Concrete optimization | Relevance to native M3 |
|---|---|---|
| Hyperconnections | RMS normalization, down/inject projection, activation, up/mix fusion; optional preceding residual folding | Audit native gaps; custom packed weights require a new implementation |
| Attention | Grouped projections, norm + RoPE, SDPA + sigmoid gate; row-exact verification plans | Useful if dispatch/intermediate writes dominate; preserve arithmetic/eligibility |
| KV/QSA allocation | Capacity-based growth and in-place slot writes | Persistent native slabs already address much of this |
| Compilation | `mx.compile` hyperconnections plus explicit Metal kernels | Not proof of whole-model graph capture |
| SSD PLE rows | Selective mmap gathering, concurrent missing-page prefetch, seen-page tracking with slow-read rearming | Portable scheduling concepts; seen pages are not guaranteed resident |
| Expert caching | llama.cpp hot-expert VRAM cache, enabled only in profitable residency/link bands | PCIe host/VRAM economics differ from M3 unified memory/SSD |
| MTP | Cheap native head, multi-row target verification, accepted-prefix commit/rollback | Benchmark depth by delivered tokens/wall time, including extra SSD reads |

The local upstream already contains fused QKV, hyperconnections, shared
gate/up and PLE projections, static KV/QSA/GDN/PLE caches, and a three-kernel
GDN path for small decode batches. Audit what is absent in the native runtime
before duplicating existing optimizations.

Some QSA kernels require 8–32+ query rows to beat the fallback: prefill
speedups do not establish single-token decode wins. M5 NAX/tensor-unit paths
do not apply to M3. Unsloth's native MTP head is not interchangeable with
the local separate small drafter.

## Recommended next steps

1. Jointly budget hot weights, expert/PLE caches, KV and scratch; measure bytes
   per delivered token, cache misses and exposed SSD wait.
2. Adapt speculative depth using committed-token throughput, not acceptance
   alone; preserve rollback of recurrent, convolution, indexer and cache state.
3. Profile native dispatch gaps, then consider residual + next-norm,
   hyperconnection, and attention norm/RoPE/gate fusion with parity fallback.
4. Keep stock routing. The local card's fast-router quality and cold-read
   tradeoff is not a lossless speedup.

No M5/B200 number is an M3 measurement. The local model card explicitly labels
its M5 kernel-plus-overlapped-I/O estimates as interpolated, not observed
end-to-end native server throughput.

## Licensing

Unsloth's root Apache-2.0 license does **not** cover every file uniformly:
inspected Studio adapters/launch policies carry AGPL-3.0-only headers.
Vendored oMLX fusion files carry Apache-2.0, with retained MIT MLX notices
in some kernels. Review each file and retain provenance before copying.

## Pinned sources

- [Official Qwen4 guide](https://unsloth.ai/docs/models/qwen4) (mutable documentation).
- [Backend selector](https://github.com/unslothai/unsloth/blob/5790ef81ef99f19b89bfc5b7300ddc50ebc58852/studio/backend/core/inference/mlx_qwen4_moe.py).
- [Vendoring manifest](https://github.com/unslothai/unsloth/blob/5790ef81ef99f19b89bfc5b7300ddc50ebc58852/studio/backend/vendor/omlx_qwen4_exp_manifest.json).
- [Hyperconnection fusion](https://github.com/unslothai/unsloth/blob/5790ef81ef99f19b89bfc5b7300ddc50ebc58852/studio/backend/vendor/omlx_qwen4_exp/hc_fused.py).
- [Attention fusion](https://github.com/unslothai/unsloth/blob/5790ef81ef99f19b89bfc5b7300ddc50ebc58852/studio/backend/vendor/omlx_qwen4_exp/attn_fused.py).
- [QSA kernels](https://github.com/unslothai/unsloth/blob/5790ef81ef99f19b89bfc5b7300ddc50ebc58852/studio/backend/vendor/omlx_qwen4_exp/qsa_fast.py).
- [Cache/PLE/MTP model implementation](https://github.com/unslothai/unsloth/blob/5790ef81ef99f19b89bfc5b7300ddc50ebc58852/studio/backend/vendor/omlx_qwen4_exp/language.py).
