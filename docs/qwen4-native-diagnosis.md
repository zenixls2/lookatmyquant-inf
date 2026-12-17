# Qwen4 native decoder diagnosis

Updated 2026-12-13. The Qwen4 native path is still experimental and does not
meet the active goal.

## Reference and gates

The installed Unsloth GGUF on the Apple M3 measured 27.235546, 28.974996 and
29.819708 delivered decode tokens/s in the recorded 64-prompt, 128-output
single-session runs. These are the current speed reference; they use HTTP
delivery timing and must be compared with a matched end-to-end run.

The quality harness compares native FP32 logits with the same Unsloth
reference. Its promotion checks require each corpus to keep perplexity change
at or below 1.5%, accuracy drop at or below 1.5 percentage points, top-1
agreement at or above 95%, and mean KL at or below 0.02. A full-corpus run is
required for a quality claim. The short screen and the 64+16 greedy screen are
diagnostics only.

## Integrated decoder results

The 12 GPU component parity checks passed. The guarded standalone 64+16 run
used stock routing, an 80-position cache, the T1 LM5 path, reduction-tail
fusion, AC power and the 10 GiB sampled footprint stop. Its watchdog completed
at 4,212,018,800 bytes peak footprint with 65% minimum free memory.

The standalone output matched the candidate reference for 10 of 16 IDs; the
first mismatch was output index 7 (native 264, reference 279), followed by
indices 8–12. The measured 15-token decode interval was 1.823156 seconds, but
the harness rejected the output and emitted no qualified throughput report.
The implied 8.23 tokens/s is diagnostic only and is not comparable to the
128-output Unsloth delivery rate.

A separately submitted reduction control produced the same 16 IDs and a
bit-identical first-prediction logits file. Reduction-tail fusion is therefore
not the cause of this mismatch.

The prompt-path hypothesis was checked by scoring the same 64 prompt tokens
and 15 teacher-forced continuation tokens through one-token-at-a-time MLX calls
on the same packed checkpoint. The guarded run peaked at 3,916,713,992 bytes
with 67% minimum free memory. Serial MLX and native selected the same top token
on 14 of 16 rows. Both selected the Unsloth token on the two disagreements:
row 7 (native 264 vs MLX/Unsloth 279) and row 12 (native 11 vs MLX/Unsloth
5335). Native-vs-serial-MLX logit cosine ranged from 0.912 to 0.980. This
rules out batched-vs-serial prefill as the explanation, but the close-call
flips and broader perplexity regression remain unresolved. This 16-row probe
is diagnostic only.

The existing parity manifest covers routed/shared expert work, GDN and several
projection paths, but no numerical GPU comparison of the integrated full-
attention operation. `tests/qwen4/attention/test_native_qwen4_full_attention.py` checks offline
compilation and encoder bindings only. Full attention is therefore the next
high-priority numerical isolation target.

That isolation was started with deterministic BF16 inputs on the M3. The
online attention kernel matched the FP32 grouped-query reference at all 4,096
BF16 outputs for a 64-token context. Q/K normalization plus partial RoPE
matched upstream MLX at 5,005/5,120 BF16 values; V was exact and the maximum
absolute mismatch was 0.015625. A single-round RoPE accumulation experiment
reduced exact matches to 4,953/5,120, so that change was reverted. These
random-input probes validate basic kernel math only; they do not replace an
end-to-end tensor capture using model activations.

## Actual activation drift and MoE routing

An isolated diagnostic build captured native decoder tensors at prompt
position 63 and compared them with serial MLX execution of the same packed
checkpoint. The diagnostic compile flag is off for ordinary builds. The
instrumented 64+16 screen reproduced the baseline screen's output IDs exactly,
so the capture path did not alter the observed inference result. Captures were
run with the 10 GiB guard; the native run peaked near 4.212 GB and serial MLX
near 3.896 GB.

At the first full-attention layer (layer 3), the input cosine was 0.98866 and
the attention core cosine was 0.99253. Across full-attention layers, input/core
cosines were respectively 0.97398/0.98704 at layer 7, 0.80336/0.95263 at
layer 11, 0.52152/0.91303 at layer 19, and 0.43693/0.58327 at layer 27. This
puts the large accumulated state divergence between layers 7 and 11; it does
not by itself establish attention as the source, since the inputs already
diverge before those attention operations.

The first captured MoE difference appears at layer 0. An isolated replay fed
the exact captured native BF16 MLP input into the upstream MLX router and
experts. For all 40 layers, router logits and probabilities matched the
captured native outputs exactly (zero logit/probability RMSE) and expert IDs
matched. However, the complete expert output differed even with identical
inputs and routes: layer 0 RMSE was 0.00828 (cosine 0.99878), layer 1 RMSE
0.00507 (cosine 0.98582), and layer 4 RMSE 0.00897 (cosine 0.96519). The
layer-0 error is nearly unchanged from the ordinary MLX activation comparison,
so the small input difference does not explain it. This isolates the first
substantial mismatch to the selected-expert computation or output combination,
not router matmul/softmax/top-k. Routing switches later in normal execution
follow from differences in the evolving layer inputs. Expert-level gate/up/down
captures are still needed to identify the exact operation.

These activation comparisons are diagnostic, not quality results. The short
teacher-forced perplexity samples above still fail the quality gates, and no
full-corpus quality or matched 64+128 throughput result is available.

## Speculative decoding candidate

The published 51.93 MB Qwen4 drafter is a two-layer Eagle-3 model (`d_model`
2048, 16 query heads, 4 KV heads, 4-bit `nvfp4r`) for the Qwen4-35B-A3B
family. Its card reports 1.873 mean tokens per verification step and bit-
identical greedy output after target verification. These are publisher results,
not measurements on this M3 or proof of compatibility with this native build.
The card now recommends the separate 373.6 MB MTP head for desktop use; its
reported acceptance and H100 speed results also need local validation.

The current `native_qwen4_model_step` only runs one token at a time. The
generic speculative-generation helpers in this repository require a target
verifier that can produce serial-equivalent logits for a multi-token window
and commit exactly the accepted cache prefix. Qwen4's native decoder does not
currently expose that interface or cache rollback. The standalone model card's
`--drafter` flow targets the newer upstream LookAtMyQuant runtime, not this
experimental native Qwen4 implementation. Before implementing a draft path,
first repair and qualify the current target decoder; speculation cannot mask
its existing logit and perplexity drift.

## Teacher-forced quality diagnostic

To inspect quality before greedy parity is repaired, the quality runner gained
an explicit `--allow-screen-mismatch` mode. It validates the same model,
library, shaders, prompt and watchdog, scores teacher-forced logits, and always
marks the result diagnostic-only with `gates_passed=false`.

The first 8 targets per corpus (24 total) measured:

| Corpus | PPL change vs Unsloth | Top-1 agreement | Mean KL |
|---|---:|---:|---:|
| Code | +7.37% | 100.0% | 0.0821 |
| Documentation | +89.50% | 87.5% | 0.5050 |
| Literature | −12.86% | 87.5% | 0.2270 |
| Combined | +21.03% | 91.7% | 0.2714 |

These small samples do not establish full-corpus perplexity, but they fail the
diagnostic quality thresholds and are sufficient to keep the decoder
unqualified. The position-64 reference audit matched the existing HTTP
reference for all three corpora.

Artifacts:

- [`results/native-parity-001/summary.json`](../results/native-parity-001/summary.json)
- [`results/native-screen-001-diagnostic-v2.json`](../results/native-screen-001-diagnostic-v2.json)
- [`results/native-screen-001/output.json`](../results/native-screen-001/output.json)
- [`results/native-screen-control-001/output.json`](../results/native-screen-control-001/output.json)
- [`results/native-quality-diagnostic-002/summary.json`](../results/native-quality-diagnostic-002/summary.json)
- [`results/native-logit-debug-001/`](../results/native-logit-debug-001/)
- [`results/native-logit-debug-001/mlx-serial.json`](../results/native-logit-debug-001/mlx-serial.json)
- [`results/native-attention-parity-001/full-attention.json`](../results/native-attention-parity-001/full-attention.json)
- [`results/native-attention-parity-001/append-mlx-retry-001.json`](../results/native-attention-parity-001/append-mlx-retry-001.json)
- [`results/native-attention-parity-001/append-single-round.json`](../results/native-attention-parity-001/append-single-round.json)
- [`results/native-layer-drift-003/router-replay-mlp.json`](../results/native-layer-drift-003/router-replay-mlp.json)
- [`results/native-layer-drift-003/router-replay-mlp2-guard.json`](../results/native-layer-drift-003/router-replay-mlp2-guard.json)

## Follow-up with the corrected shared expert gate

The previously proposed same-input replay has since been completed. The
shared gate counted half of its dot product twice. With disjoint spans,
the replay at position 63 matched every shared and combined BF16 output
across 40 layers. The ordinary decoder then matched the short reference
sequence, with its first long-screen mismatch at output 39 in the control
build. See [the build and capture records](qwen4-native-bringup.md).

On documentation positions 64–71 the corrected native build had +150.51%
perplexity relative to Unsloth. The hybrid on the same positions had
+182.43%. These figures use the corpus and token hashes from
`qwen4-native-short-001/documentation-64/scores.json` and
`qwen4-lm5-full-v1/documentation-64/scores.json` under
`~/kv-cache-validation`. The eight reference negative log likelihoods
were identical. The largest increases for both candidates occurred at
positions 67, 70 and 71. The full 4,012-position hybrid documentation
result was −3.81%, so these eight positions alone cannot establish a
full-corpus regression for the corrected native build.

### Prompt-copy drafter on the saved reference trace

An offline greedy replay used the hybrid reference from
`qwen4-lm5-t1-abba-v1/candidate0.json`, with 64 prompt IDs and the first
output ID already available. At each verification step the drafter searched
the observed history for the longest matching suffix of up to 16 IDs,
chose its latest earlier occurrence, and proposed the following observed
IDs. The replay committed the matching prefix and one target token, capped
at the end of the trace. Minimum suffix lengths were 1, 2 and 3 and the
maximum proposal lengths were 2, 4, 8 and 16.

The best setting accepted eight draft tokens over the remaining 127
outputs, requiring 119 target calls (1.067 outputs per call). Even if
drafting were free and each verification cost one ordinary target step,
the saving on this prompt would be too small to close the observed speed
gap. This measures a history-copy policy on one sequence. A trained
drafter and the cost of verifying multiple rows require separate measurements.

## Remaining work

1. Compare teacher-forced logits at output 39 under the shared prefix for
   the corrected native decoder and the hybrid reference.
2. Resolve the long-screen divergence and repeat the 64+128 screen.
3. Run full-corpus quality against the installed Unsloth checkpoint; do not
   promote the current short diagnostic as a quality result.
4. Measure a matched 64+128 end-to-end delivered-token comparison against the
   27.24–29.82 tokens/s Unsloth baseline, then repeat the passing quality gates.
5. Once target quality passes, evaluate multi-row Qwen4 verification and cache
   prefix commit/rollback before integrating either the Eagle-3 drafter or the
   publisher's separate MTP head.
