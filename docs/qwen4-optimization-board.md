# Qwen4 optimization bulletin board

Use this page to coordinate Apple Silicon experiments. Before running a
variant, check the experiment log in the sibling kv-cache-lab checkout
under `experimental/qwen4_stop_second/README.md`. Post the hypothesis,
baseline, measured result and decision here when another developer could
use the finding. Keep weights, private prompts and machine logs local.

## Benchmark contract

On the 24 GB M3 use the same 64-token stock prompt, 128 greedy outputs,
127 timed decode steps, stock eight-expert routing, BF16 KV and FP32 GDN.
Reset request state. Exclude process warmup and report it separately.
Record time to first token, decode throughput and wall time for the same
request. Compare repeated interleaved runs with identical prompts and
cache settings. Check greedy IDs, first logits, router choices and KV
hashes. Score code, documentation and literature separately on the final
candidate. A partial grid or a different binary cannot qualify it.

The Unsloth reference requires at least 28.8073 decode tokens/s, at most
4937.1 ms per request and at most 1.5% perplexity regression per corpus.
**Open.** The fastest observed lab request (Build 182) took 4994.429 ms.
The two grouped-output runs took 4994.429 and 4995.774 ms.

## Results worth carrying forward

* **Overlap expert reads.** [Build 214](../experimental/qwen4_simd/README.md)
  ran packed adaptive MTP with pressure overlap and prefill down enabled.
  One audited stock run took 1061.606 ms to first token and 5066.729 ms
  total at 31.710 tokens/s. It needs another 129.629 ms. Independent
  Build 216 scoring matched stock exactly on code (2979 targets, PPL
  2.862748 vs 2.913012) and documentation (4012, 16.111510 vs 16.688206).
  Literature is pending. Do not reuse older binaries' scores.
* **Measure host waits too.** In Build 215, compact LUT staging with SIMD
  reduction cut summed GPU work by 45.50 and 38.15 ms on matched groups.
  Layer spans changed by −24.70 and +30.65 ms. Faster shaders exposed
  reader waits. Measure the interval through the final routed completion.
* **Keep prefix verification.** In Build 217 the stock verifier discarded
  27 of 154 rows. Shared experts limit even perfect pruning to 3655 of
  29546 packets per projection at fixed group starts. Eight layers of
  routing features did not improve held-out rejection prediction across
  three prompts. Avoid adding a synchronization point for this signal.
* **Train for accepted prefixes.** The [MLX pilot](../experimental/predictor_pack/PREFIX.md)
  used two MTP positions then two diffusion positions. Diffusion added
  three tokens over 23 eligible windows. Continuing MTP added 22. Keep
  Qwen4 as verifier. Compare against continued MTP on fresh prompts and
  include drafting time before promoting a checkpoint.

## In progress

* Test an eight-row final prompt group in place of seven rows and a
  separate target step. CPU MTP history needs only the first 63 target
  states. Its KV-only path may fill disjoint positions concurrently.
  Check the last vocabulary projection, position counters, expert bank
  handoff and draft state before measuring. No measured gain yet.
