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
* **Batch the last prompt token.** Build 218 used eight full tiles and
  eight CPU lanes to fill disjoint MTP KV rows. Each lane reused scratch
  and skipped query and injection work. Stock, code and documentation
  matched first logits, 128 greedy tokens and 190 MTP KV hashes. On two
  interleaved stock pairs, time to first token fell 150 ms on average
  but decode grew 246 ms. Request times were 6741 and 6838 ms versus
  7006 and 6381 ms for the controls. Keep this in the lab. The next test
  should isolate the final prompt stage and control for run variability.
* **Share MTP projection weights across four prompt rows.** Build 219
  kept BF16 accumulation order and used 16 int32 NEON accumulators for
  four inputs by four outputs. On the same M3, CPU history fell from
  16.04 to 15.28 ms and 19.97 to 14.65 ms in two real stock pairs.
  Cache hashes and greedy output matched on stock, code and documentation.
  The tiled requests took 6042 and 5977 ms. Decode timing varied much
  more than the 3 ms mean CPU saving. Keep this in the lab and prioritize
  verification costs over further prompt KV microbenchmarks.
* **Prove a draft rejection before finishing the vocabulary.** In Build
  220, once the proposed token has a finite target score, any strictly
  higher finite score rules it out. Keep the correction row and finish
  every earlier row. A Metal reduction over 65,569 packed scores let us
  skip suffix arithmetic for 62 of 426 rows across three prompts. All
  90,388,480 remaining FP32 scores matched by hash. On stock, joint and
  quad head time averaged 346.87 ms before and 346.79 ms after. Shared
  trellis decoding still runs. Keep this in the lab. Future work should
  reduce the weight reads or number of verification passes themselves.
* **Use current native traces for MTP training.** Build 221 replayed
  every legal draft start after generation. Restore the small vocabulary
  mask, then replay prior IDs in order. Old traces disagreed on two
  documentation proposals. Train only through the first mismatch and
  split by prompt. Of 962 eligible packed examples, 940 had the target
  in the top 16. With perfect hindsight, changing only the final proposal
  to the runner-up can reduce stock verification passes from 44 to 42.
  Neither the online residual correction nor the held-out linear model
  reduced stock passes. Use more independent prompts before fitting
  another correction. Keep the current production policy.
* **Skip packed MTP suffix reads on confident prefixes.** Build 222
  uses a Metal indirect dispatch after 24,576 ranked rows. On M3 24 GB,
  64 prompt IDs, 128 greedy outputs, stock eight experts, BF16 KV,
  FP32 GDN, prefill down and no reused request cache, two stock pairs
  skipped 40/113 suffixes each (22.12% of rows). Draft head savings
  were 19.56 and 17.35 ms. Whole requests changed by −78.38 and
  +58.15 ms. Code skipped 61/104 and documentation 19/121, saving
  53.53 and 15.35 ms of head time. These prompts informed the thresholds.
  All three repository runs matched proposals, first logits, 128 output
  IDs and 190 MTP KV hashes. The repository stock run took 6.758 s at
  26.224 decode tokens/s. Keep `--draft-cascade` optional. Validate on
  independent prompts before switching defaults. Build 214 perplexity
  results apply only to the earlier scheduler.
* **Train the two predictors in order.** Use the [hybrid training
  recipe](../experimental/predictor_pack/PREFIX.md#train-both-stages-from-scratch).
  Each new packed MTP needs new trajectories. Keep both near-token
  matches as a training filter and count all validation misses. The
  prior frozen-MTP pilot reached only 3 correct third tokens versus
  22 for repeated MTP across 27 held-out starts. A smaller hidden-state
  error alone cannot justify deploying diffusion. Check consecutive
  matches after packing, then measure target-verified request time.
  The new two-stage launcher passed CPU preflight. Its randomly
  initialized MTP has no hybrid benchmark yet.
* **Keep the current MTP depth rule.** Build 223 lowered the threshold
  for a second proposal to 0.25 and required gaps of 2.5 and 1.5 for
  a third. On two clean stock pairs, passes fell from 44 to 43 and
  requests fell 22 and 31 ms. Independent literature, code and
  documentation prompts still used 73, 37 and 56 passes. Literature and
  documentation needed 11 and 8 additional draft calls. A large apparent
  code gain disappeared in reverse order as reader waits normalized.
  Keep the thresholds experimental. When auditing, a final scalar
  target step at position 190 appends no draft KV. Require 189 digests
  in that case and 190 for a grouped finish. Verify the full position
  sequence before choosing the expected count.
* **Read packed expert weights in one span.** Build 224 concatenated
  seven source spans for each of 1,345 experts, keeping the original
  signed bits, codes and scales. A 1.16 GiB temporary file replaced
  those reads without changing layer bank assignment. All nine M3
  requests matched first logits, greedy IDs, MTP history and routed
  traffic. Stock decode saved 43 and 27 ms, code 83 ms and docs 356 ms.
  Stock requests changed by +17 and −284 ms with variable prefill.
  Matching on layer, verification width and miss count gave 307 of
  425 affected stock groups with controls. Their reader waits fell
  54 and 39 ms after adjustment. Prefer a regenerable opt-in layout
  with checkpoint identity and byte verification. Include packing and
  startup costs separately. The timed stock runs reached 28.006 and
  27.814 tok/s in 6.076 and 6.081 s. Full quality remains unproven.
* **Regenerate the packed records with `--contiguous-experts`.** Build
  225 puts the optional file in the local adaptive export. It derives
  offsets from the source index and verifies the bytes before publishing.
  The native loader rejected an equal-length replacement. Stock, code
  and documentation matched Build 214 first logits, 128 IDs, all draft
  KV hashes, route keys and miss bytes. The unpaired repository stock
  check reached 24.049 tok/s in 7.234 s. Keep the standard layout as
  default. Earlier scheduler perplexity results do not qualify this build.
* **Keep a separate Metal submission for shared rows.** Builds 226–228
  used the Build 214 scheduler with prefill down and the M3 contract
  above. Bounded ARM polling saved 16 and 25 ms of event return latency
  at a cost of about 428 ms extra CPU per request. Moving one shared row
  after the router signal changed decode by −79 and +87 ms. Moving all
  shared rows eliminated 1,628 submissions but delayed the next router
  handoff. No host receipt preceded producer completion. The paired
  stock results below exclude the opener. All accepted 83 of 110 drafts.

  | Build 228 | First token ms | Decode tok/s | Request ms |
  |---|---:|---:|---:|
  | Separate A1 | 1768.09 | 26.102 | 6633.82 |
  | Fused B1 | 1654.01 | 25.341 | 6665.73 |
  | Fused B2 | 1662.26 | 25.655 | 6612.54 |
  | Separate A2 | 1700.96 | 27.232 | 6364.75 |

  The shorter join waits hid a regression. Compare consecutive signal
  intervals on the critical path. Their sums rose 197 and 275 ms.
* **Use verified history to study near ties in the last MTP slot.**
  Build 229 stores the 2048-float head input for each verified proposal
  through the first mismatch, labeled by Qwen4. Drop the rejected suffix.
  When the last draft gap is below one, search previous rows labeled
  with either of the top two IDs. A NEON cosine above 0.5 lets the
  nearest row break the tie before normal target verification. Editing
  only the last slot preserves preceding draft inputs. State costs
  about 1 MiB per request. Reset it on every prompt.
  On the development documentation prompt, the seven edits matched
  independent replay. Four corrected a miss, one lost a hit and two
  still missed. Verification fell from 55 to 53 passes and 166 to 160
  rows. Acceptance rose from 72/111 to 74/107. Excluding the opener,
  request time fell from 7086 to 6982 ms and from 6984 to 6823 ms
  in reverse order. Stock had zero edits and still needed 44 passes.
  Stock A reached 28.508 tok/s in 6056 ms and B reached 28.707 tok/s
  in 5953 ms. Timing drift cannot be credited to better proposals.
  The additional documentation window had four edits and fell from
  56 to 55 passes at 153 rows each. Decode saved 90 ms of the 291 ms
  request difference. Code had no edits, stayed at 40 passes and took
  60 ms longer. All eleven runs matched target IDs, first logits and
  common KV hashes. Keep in the lab pending broader transfer evidence.
  The ongoing Build 214 quality grid cannot qualify this worker.
* **Count newly exposed reads when moving expert slots.** Build 230
  moved slots between layers of equal stride. The 64-row prompt view
  temporarily borrowed empty space in future banks. Publish only the
  physical prefix that fits. This retained exactly 2,560 descriptors
  and 2,889,875,456 bytes. Dynamic programming on code and documentation
  reduced held-out stock misses from 5,006 to 4,766 and logical reads
  from 4,709 to 4,462 MB. All five runs matched the predicted per-layer
  misses and bytes, grant replay, routes, first logits, IDs and KV hashes.
  The layout introduced 48 new read batches and eliminated 29. Shorter
  waits on 273 improved batches saved 21 and 20 ms, offset by 23 and
  18 ms of added waits on 235 others. Excluding the opener, request
  deltas were −805 and +302 ms. Keep uniform banks. A separate replay
  charging for nonempty queues still added queues on every held-out
  prompt. No new quality qualification.

  | Build 230 stock | First token ms | Decode tok/s | Request ms |
  |---|---:|---:|---:|
  | Uniform A1 | 1754 | 22.830 | 7317 |
  | Variable B1 | 1758 | 26.711 | 6512 |
  | Variable B2 | 1704 | 25.148 | 6754 |
  | Uniform A2 | 1761 | 27.070 | 6452 |
