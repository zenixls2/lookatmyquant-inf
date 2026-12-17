# Opt-in Qwen4 decoder for Apple Silicon

This is an experimental single-token decoder for the split Qwen4 35B A3B
LookAtMyQuant checkpoint. The default build and model files stay unchanged.
The C read pool stages eight routed experts in a 16 MiB buffer. It reads
each resident-format expert directly from seven spans in the original
files. The host records commands while the reads are pending. It commits
only after all reads succeed and the slot assignments are verified.
The default router uses the [shared SIMD top-k operator](../../docs/architecture.md#shared-metal-operators).
The SIMD build also uses a rank-16 shared projection with 32 SIMD groups
per threadgroup. The control build enables `LAMQ_ROUTER_SERIAL` to keep
the original serial top-eight scan for comparisons. Both arms support
stock and fast gate weights independently of the selection algorithm.

## Build

Run from the repository root on macOS with Xcode's Metal tools, Git
and Python 3. The existing shader exporters read pinned Git objects
from a local upstream checkout at revision
`0abf32d8cfdf5a4c414297c353867d416ef0cd96`. The default upstream is
`~/qwen4-upstream-review`. Override with `--upstream PATH`. The model
defaults to `models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB`. Override
with `--model PATH`. No lab checkout, model download or GPU is needed
to compile with those local inputs.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_port.py --out "$BUILD" --pair
```

Use a fresh BUILD directory. The builder checks source hashes from
`inputs.json`, copies the files to a temporary tree, applies
`gather_record.patch` for the common decoder and `simd.patch` for
the SIMD variant, then compiles the C and Objective-C sources and
Metal kernels. The manifest records the actual source and binary
hashes for each arm, including uncommitted files. The optional
`--pair` builds the control as well. Both use the same model.

## Run

Use a binary PROMPT of 64 little-endian unsigned 32-bit token IDs,
a fresh OUTPUT directory and exclusive GPU access on AC power.

```sh
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$BUILD" --prompt "$PROMPT" --tokens 16 --out "$OUTPUT" --gpu
```

The default arm is `simd_pair`. Use `--arm control` for the
gathered control and `--tokens 128` for longer runs. This command
validates the binary and shaders, requires four normal launch samples
at least 50% free and runs under the repository's sampled watchdog.
It saves the prompt, output IDs, first FP32 logits and guard report.
The native time covers the intervals after the first output. It
excludes HTTP delivery and prefill. No corpus qualification is implied.

## Router selection

The split checkpoint contains two sets of 40 BF16 expert gates. Each
model loads just one set (40 MiB). Omit `--router-mode` or pass
`--router-mode stock` for the original behavior. Pass `--router-mode fast`
to use the alternative expert selection. This changes the generated
sequence and can affect quality and MTP acceptance. The name does not
guarantee higher throughput. Both modes use the same checkpoint, KV
format, attention kernels and draft weights.

Rebuild older exports before selecting a router. One new build supports
both modes. Use a fresh output directory for each run.

```sh
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$BUILD" --prompt "$PROMPT" --tokens 128 --router-mode fast --out "$FAST_OUTPUT" --gpu
```

The same option works with `run_mtp.py` and `run_mtp_warm.py`, including
`--joint`. It selects the target model at launch. The serial result
(`output.json`) and streaming result (`result.json`) record `router_mode`.
For the separate `tools/benchmarks/bench_qwen4_standalone.py` parity screen in fast mode,
supply `--fast-reference` with an independent native fast result containing
the prompt, output IDs and router mode. Keep stock and fast references separate.

In C, call `native_qwen4_model_open_with_router(root, shaders, capacity, "fast")`.
The existing `native_qwen4_model_open` always selects stock. Reset preserves
the selected weights. Open a new model to change modes. Unrecognized names,
missing layers and invalid gate shapes fail without a fallback.

## Per-layer expert cache

Use a separate build directory for this option. The cache keeps up to
eight packed experts from the previous visit to each of 40 layers. The
C reader pins all hits before evicting unused entries. Reads for misses
still have to complete successfully before the GPU can consume them.
The shared slab grows from 15,826,944 to 422,051,840 bytes. This layout
requires the split model with 80 archive files and a 1,318,912-byte
aligned slot stride. The regular decoder stays unchanged.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_cache.py --out "$CACHE_BUILD" --pair
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$CACHE_BUILD" --arm layer_cache --prompt "$PROMPT" --tokens 16 --out "$CACHE_OUTPUT" --gpu
```

For this pairing, `--arm control` runs the SIMD decoder with the small
global cache. Both arms require four stable samples at 54% free memory
or above. The candidate prints the actual hit, miss and byte counts on
shutdown. Record reads may be served by the filesystem cache.

On a 24 GiB M3 the independent cache build delivered 11.0351 tok/s
versus 10.4547 for its SIMD control (+5.55%). Eight fresh processes
served a fixed 64-ID prompt with 128 greedy outputs over loopback HTTP
in ABBA and BAAB order. Each candidate avoided 28,794 of 61,120 expert
record loads. Average first-token latency was 6.29 seconds for both.
Peak sampled process footprint was 2,483,751,360 bytes. Full-corpus
perplexity and parity with Unsloth's delivery speed remain open.

## Pack hyperconnection weights by SIMD lane

The optional `hclanes` build uses the eight-slot cache in both arms.
It changes the in-memory order of 256 consecutive LM4, LM5, LM6 or
LM8 codes at load time. Each of 32 GPU lanes reads eight codes in
the original accumulation order. The checkpoint and total packed
size are unchanged. Other hyperconnection formats use the original
layout. The new shader has a separate entry point.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_variants.py hclanes --out "$LANE_BUILD" --pair
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$LANE_BUILD" --arm hclanes --prompt "$PROMPT" --tokens 16 --out "$LANE_OUTPUT" --gpu
```

Use `--arm control` with a fresh output directory to run the same
cache with the original weight layout. Both require at least 54%
free memory before loading. Request timing excludes model startup
and the one-time conversion.

On a 24 GiB M3, eight fresh processes in ABBA then BAAB order
delivered 12.1782 vs 11.7368 tok/s (+3.76%) over loopback HTTP,
with a fixed 64-ID prompt and 128 greedy outputs. Average request
time fell from 16.4088 to 15.8969 seconds. The IDs and first logits
matched the control. Full-corpus quality remains unverified.

## Pack attention weights for matrix operations

The optional `attlanes` build also arranges LM5 attention weights for
the M3 matrix registers. It preserves the packed size, scales and K
partitions. Each 160-byte tile contains eight rows of 32 weights. The
C loader transforms a private copy at startup. Its companion shader
uses four FP32 matrix products per tile. Keep the library and shaders
together. This path has only been tested on the M3.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_stack.py attlanes --out "$ATTN_BUILD" --pair
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$ATTN_BUILD" --arm attlanes --prompt "$PROMPT" --tokens 16 --out "$ATTN_OUTPUT" --gpu
```

In this pair, `--arm control` is the preceding `hclanes` decoder.
Use a fresh output path per run. Both arms use the eight-slot cache
and require at least 54% free memory before launch.

On the same M3 HTTP protocol, `attlanes` averaged 12.3266 vs 12.1118
tok/s (+1.77%). Full requests took 15.7073 vs 15.8710 seconds (−1.03%).
The first token arrived 19 ms later on average. All 1,024 output IDs
and the first logits matched the native reference. Startup and packing
are excluded. Perplexity qualification remains open.

## Shared trellis tables

The opt-in `staged` build starts with `attlanes` and changes only the
vocabulary, expert gate/up and expert down shaders. Each threadgroup
stages 4,096 half values in 8 KiB of shared memory. The vocabulary
projection reuses an activation across four rows at a time on the M3.
The patches apply after the existing shader export. All model files
and the default build stay unchanged.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_staged.py --out "$TABLE_BUILD" --pair
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$TABLE_BUILD" --arm staged --prompt "$PROMPT" --tokens 16 --out "$TABLE_OUTPUT" --gpu
```

Use fresh directories. With `--pair`, `--arm control` selects the
unaltered attention decoder. Both require four normal samples at
54% free memory or above. The manifest records the pre-export source
hashes, the three patches and the final shader and host hashes.

With 64 input IDs and 128 greedy outputs over loopback HTTP on a
24 GiB M3, the staged decoder averaged 11.8712 vs 11.2997 tok/s
(+5.06%). Eight fresh processes ran in ABBA then BAAB order. Mean
first-token latency fell from 6.1488 to 6.0524 s and full request
time from 17.3902 to 16.7524 s. Throughput rose in each order.
All 1,024 IDs and first logits matched the native reference.
Loading is excluded and file caches were unflushed. Compare arms
within this series. Corpus quality and Unsloth parity remain open.

## Process known prompt tokens by layer

The optional `bulk` build groups up to eight known positions at a time
inside each layer. The router can request shared expert records once for
the group. An 84,410,368-byte temporary read pool is released before
ordinary decoding. Recurrent history and attention advance in position
order within each layer. Layer one fences each token for PLE history.
The final layer writes its KV cache and skips the unused expert output.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_bulk.py --out "$BULK_BUILD" --pair
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$BULK_BUILD" --arm bulk --prompt "$PROMPT" --tokens 16 --out "$BULK_OUTPUT" --gpu
```

Use fresh directories and the same 64-ID binary prompt as above.
The CLI batches the first 63 inputs. The last input produces the first
prediction with the regular decoder. Select `--arm control` for the
staged decoder. Both arms require four normal readings with at least
55% free before loading. The reported CLI decode rate excludes prefill.

The opt-in library exports
`int native_qwen4_model_prefill(native_qwen4_model *, const uint32_t *, unsigned)`.
Call once on a fresh window with 1–64 known IDs and leave enough capacity
for the next input. On success, call `native_qwen4_model_step` at the
position equal to the count passed to prefill. On failure close the model.

On a 24 GiB M3 with the 64-ID prompt, 128 greedy outputs and loopback
HTTP, eight fresh processes ran in ABBA then BAAB order. The paired
control and bulk decoders averaged 6.0739 and 4.5054 s to first token
(−25.82%) and 16.7251 and 15.2001 s per request (−9.12%). Decode
averaged 11.9242 and 11.8786 tok/s (−0.38%). Both orders reduced
latency. All 1,024 generated IDs and first logits matched the native
reference. Model startup was excluded and the page cache was unflushed.
Full-corpus quality and Unsloth speed parity remain open.

## Four-row expert and vocabulary dispatch

Build the optional `tiles` variant in a fresh directory. Its control
uses the same bulk prefill. The four-row kernels select each expert
directly, cooperatively load the lookup tables with vectors and limit
the vocabulary grid to groups with work. The compact grid is enabled
only for the matching four-row entry point on the 16-lane path.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_tiles.py --out "$TILES_BUILD" --pair
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$TILES_BUILD" --arm tiles --prompt "$PROMPT" --tokens 16 --out "$TILES_OUTPUT" --gpu
```

Use the same 64-ID prompt and a new output directory for each run.
Both arms require four normal readings at 55% free or above. The CLI
reports decode speed after prefill. Corpus validation is ongoing.

In an independent run on a 24 GiB M3 on AC, eight fresh loopback HTTP
requests used ABBA then BAAB order with 64 input IDs, 128 greedy outputs,
no prompt reuse, unflushed filesystem cache and startup excluded.
The measured pair used bulk prefill in both arms.

| Variant | Delivered tok/s | First token (s) | Request (s) |
|---|---:|---:|---:|
| Bulk | 12.3552 | 3.9870 | 14.2665 |
| Tiles | 12.6622 | 4.0623 | 14.0926 |

Decode improved 2.48% (+2.95% ABBA and +2.02% BAAB). Requests took
1.22% less time overall, while first-token latency rose 1.89%. All
1,024 generated IDs and all first logit rows matched the native archive.
Peak sampled footprint was 2,491,746,800 bytes with at least 48% free.
The series used raw logits. Full perplexity and speed parity with
Unsloth remain open.

## Optional probability calibration

The `adjusted` variant adds Metal calibration to the four-row decoder.
It computes both normalization constants while finding the greedy winner
and then adjusts the vocabulary row in a separate dispatch. The sampling
distribution changes. Greedy selection still uses the original scores.
On adjusted rows the largest logit is shifted to zero, so compare
normalized log probabilities when checking against other implementations.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_adjusted.py --out "$ADJUSTED_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$ADJUSTED_BUILD" --arm adjusted --prompt "$PROMPT" --tokens 128 --out "$ADJUSTED_OUTPUT" --gpu
```

Use fresh build and output directories. The model, upstream and prompt
requirements match the other builds. The launch requires four normal
samples at 55% free memory or above and the same exclusive GPU guard.

Let p be the original distribution and q the distribution at T=1.1.
For Rényi entropy H of order 10/11 below 1.5 nats, use
`(1+a)q − ap` with `a = 2.5 / (1 + 11 expm1(H/11))`. Otherwise keep p.
The coefficient bounds the slope of the adjusted probability as a
function of the original probability to preserve rank.

The independent build reproduced all 116 lab outputs. Its 64+128 CLI
run matched the lab's generated IDs and first calibrated vocabulary row.
The lab's 40 teacher rows matched an FP64 calculation to 5.91e-6 in
log probability over 9,932,800 values. These are numerical checks.
Full-corpus quality and end-to-end speed qualification are pending.

## Optional prefill overlap

The `overlap` build uses the calibrated decoder and schedules the next
group of prompt tokens while the current group reads expert weights.
It keeps the same Metal shaders and the same 55% launch threshold.
Use a fresh directory for each command's output.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_prefill.py --out "$OVERLAP_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$OVERLAP_BUILD" --arm overlap --prompt "$PROMPT" --tokens 128 --out "$OVERLAP_OUTPUT" --gpu
```

The standalone build matched 193 source hashes and all 116 lab outputs.
Eight loopback requests in the lab on a 24 GiB M3 on AC (64 prompt IDs,
128 generated IDs, four requests per variant) reduced mean first-token
time from 4.8700 to 4.0493 s. Mean total time fell from 15.8787 to
15.0527 s. Decode was essentially unchanged. Standalone timing and
full-corpus quality remain open.

## Stream embedding rows for host token IDs

The `embed_row` decoder adds a smaller embedding reader to the calibrated
overlap build. The reader hashes the full checkpoint file on open and
checks the requested pages again before each Metal command. Keep the
pack immutable while the decoder is open. Only the CPU-token path uses
the new constructor. GPU-generated input IDs still need the resident
implementation. The default build is unchanged.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_streamed_embed.py --out "$ROW_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$ROW_BUILD" --arm embed_row --prompt "$PROMPT" --tokens 128 --out "$ROW_OUTPUT" --gpu
```

Use fresh output paths, the same 64-ID prompt and the same 55% launch
threshold. On the lab M3 the reader reduced peak memory by 188.38 MB
in a 128-output run and 188.50 MB in a 40-row replay. The lab matched
all greedy IDs and teacher logits. This independent build reproduced
194 source hashes and 116 compiled bundle files. No paired speed gain
or corpus qualification has been established for the reader.

## Fused hyperconnection residual and RMSNorm

The optional `hc_residual` build starts from `attention_pair32` with
nine expert slots per layer. It updates the four BF16 residual streams
in place and normalizes them in one Metal kernel. It preserves the two
roundings at the scaled update and residual sum. The default is unchanged.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_hc_residual.py --out "$HC_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$HC_BUILD" --arm hc_residual --prompt "$PROMPT" --tokens 128 --out "$HC_OUTPUT" --gpu
```

Supply fresh build and output directories and a binary prompt of 64
little-endian uint32 IDs. The command runs the native smoke test. In the
lab, eight alternating M3 HTTP requests with the same 64 inputs, 128
greedy outputs and no prompt reuse averaged 13.243 tok/s on pair32 and
13.567 with fusion (+2.45%). All 116 exported files matched the timed
build. Single-prompt logit parity passed. Sequential scoring passed
code (2,979 targets, −1.73% PPL vs Unsloth) and documentation (4,012
targets, −3.46%). Literature scoring is still pending.
The MTP experiments are separate from this serial decoder.

## Compact expert tables and selective fragment pipelining

The optional `compact_fragments` build is based on `hc_residual`.
It saves 303 KiB per decoder in the seven expert lookup buffers
(331 → 28 KiB). The v2 loader and projection shaders must be used
together. Keep the original checkpoint, KV format and attention path.
This build uses a 128-thread, four-row fragment pipeline for the
2/3-bit single-token projections. Prefill uses 256 threads and shares
the decoded fragment across paired rows. Both use 8 KiB of threadgroup
memory and fuse trellis decoding, dot products, reduction and scaling.
The compiler schedules prefill loads. Explicit prefetching there raised
median GPU time by roughly 18–21% on the M3.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_compact_fragments.py --out "$COMPACT_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$COMPACT_BUILD" --arm compact_fragments --prompt "$PROMPT" --tokens 128 --out "$COMPACT_OUTPUT" --gpu
```

Use fresh output directories and a 64-ID little-endian uint32 prompt.
On the 24 GiB M3, eight HTTP requests averaged 12.976 → 13.014 tok/s
against the same HC control (+0.29%). ABBA gave +3.28% and BAAB −2.76%.
The medians were 13.137 and 13.142 tok/s. Use this option for table
storage savings. A stable throughput improvement remains unproven.
All 116 exported files matched the timed bundle. The independent CLI
matched 128 greedy IDs and first logits. The timed configuration matched
40 forced full-vocabulary rows. Full corpus quality remains unqualified.

## Deferred shared experts on M3

The optional `deferred` variant starts with `hc_residual`. It retains
the HC shaders, quantization, prefill path, attention and nine cache
slots per layer. It records the next shared expert while the current
routed command is in flight. After the router finishes, the host
validates IDs and starts the reader pool. It commits the independent
shared command on a validated preview. The routed projections must
still wait for all reads and matching ranges. Every token checks 39
handoffs before committing state.

Use a fresh build directory, a fresh output directory and the same
64-ID little-endian uint32 prompt. The runner checks for AC power and
stable headroom before starting the guarded GPU worker.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_deferred.py --out "$DEFERRED_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$DEFERRED_BUILD" --arm deferred --prompt "$PROMPT" --tokens 128 --out "$DEFERRED_OUTPUT" --gpu
```

Eight guarded HTTP requests on a 24 GiB M3 used 64 input IDs, no
prompt reuse and 127 decode intervals per request. HC averaged 14.1150
tok/s and deferred 14.6101 (+3.51%). Gains were +5.37% in ABBA and
+1.74% in BAAB order. Request time averaged 11.736 vs 11.409 s.
The new shortest individual request lasted 11.191 s. The fastest
decode reached 14.9862 tok/s on a different request. The two exports
of the candidate matched across 116 files. The independent run matched
the first FP32 row and all 128 output IDs. The timed candidate also
matched 9,932,800 teacher logits. Full corpus quality remains open.

## Native launch headroom

All variants launched by `run_port.py` require four consecutive readings
of at least **50% available memory** at normal pressure, three seconds
apart. Check AC power and exclusive access before launching. Once
running, a worker can continue below 50%. The guard stops it below
30% available, at a sampled footprint of 10 GiB or on abnormal pressure.

## Grouped LM6 and LM8 prefill on M3

The optional `dense_loop` variant extends `deferred`. It reuses a weight
tile across up to eight prompt tokens. For a 64-ID prompt it issues
408 Metal dispatches for 3,213 projections. Single-token decode, cache
updates and attention semantics stay unchanged. Use fresh paths for
both the build and the output.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_dense_loop.py --out "$LOOP_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_port.py --build "$LOOP_BUILD" --arm dense_loop --prompt "$PROMPT" --tokens 128 --out "$LOOP_OUTPUT" --gpu
```

In eight interleaved HTTP requests with no prompt reuse, mean first
token time fell from 2.922 to 2.614 s (10.53%). Mean request time
fell from 12.368 to 11.864 s, with wins in two of four pairs. The
independent build matched all 116 measured files, the first FP32
logit row and all 128 greedy IDs. Sampled footprint peaked at 2.13 GiB
and available memory reached 48% during that run. The experimental
three-token MTP verifier has a separate build below.

## Native Qwen4 MTP with batched prompt history

The optional MTP worker runs C++17 with NEON and Accelerate for the
draft and the native Metal target for verification. It uses the
[pinned 3-bit Qwen4 companion](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp/tree/7cf7f0d15112f5cad4490372b5d62bc2093420af).
Supply the directory containing layer_00_packed.safetensors,
steering.safetensors and luts.safetensors. These files are separate
from the target. The reader checks their sizes and SHA-256 digests.
The build derives the 98,304 draft vocabulary rows from the target
tokenizer. Verification uses all 248,320 target logits.

Use the same macOS toolchain and upstream source as the other SIMD
builds, with json-c available through pkg-config. Run from the
repository root with fresh build and output paths.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp.py --out "$MTP_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/test_mtp.py
rtk proxy python3 -B experimental/qwen4_simd/run_mtp.py --build "$MTP_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$MTP_OUTPUT" --gpu
```

Use run_mtp.py for this variant. It opens a single loopback SSE
request using a 64-ID little-endian uint32 prompt, with no prompt
reuse. The fixed-length benchmark requires 128 greedy outputs and
rejects early EOS. It records result.json, guard.json, the prompt,
the first FP32 vocabulary row and a worker log. The result includes
timing over 127 feedback intervals, draft counts and verified IDs.
The launcher requires the same 50% stable headroom and runtime
guards as run_port.py.

Prompt processing retains the final expert pass for the first 63
tokens and computes the wide residuals together. The draft predicts
up to two tokens. The verifier tiles the LM5, LM6 and LM8 projections,
writes rotated expert outputs directly to their route slots and
commits only the accepted prefix. Its cache has 24 slots per layer.
The separate fallback reader uses eight slots total. That choice is
specific to speculative decoding.

On the 24 GiB M3 all 116 target files matched the measured lab bundle.
Two additional prompts produced identical first logit rows and all
128 output IDs compared with deferred. These are one-off checks on
each input. Code went from 13.02 to 14.96 tok/s with 80/93 drafts
accepted. Documentation went from 12.93 to 13.23 tok/s with 69/114
accepted and a 0.7% longer total request. Corpus quality is pending.

### Optional tiled prompt path

Use a verified plain MTP build as input. Supply a new WARM_BUILD path
outside MTP_BUILD. The builder checks the original worker and source
hashes and extends five attention shaders. The new prompt kernel takes
a variable number of rows. The three-position decode kernel stays
specialized. The host records routed work during reads and writes
expert outputs directly to scratch for the prompt.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_warm.py --base "$MTP_BUILD" --out "$WARM_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/test_mtp_warm.py
rtk proxy python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$WARM_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$WARM_OUTPUT" --gpu
```

Use the same command with `--control` and a different output directory
to measure the original prompt path on this binary. Both modes validate
the prompt schedule counters and retain full target verification.
Compare time to first token separately from steady-state throughput.

### Optional shared vocabulary projection

Add `--joint` to the build command above to include the three-position
Metal head. With this build, the following three modes use the same
worker and target library. Use a fresh output path for each invocation.

| run_mtp_warm.py options | Prompt | Target verification |
|---|---|---|
| `--control` | Original | Serial head |
| No additional flag | Tiled | Serial head |
| `--joint` | Tiled | Three-position head on full groups |

On a full group the kernel reuses decoded weights across three
activations. Each gets its own complete set of 248,320 calibrated
logits. The worker publishes the longest matching prefix, restores
the committed row and uses the existing repair path. One and two
position tails use the original code. The launcher checks commit
boundaries and requires the four-row specialization.

The independent joint build matched all 198 source hashes and 116
target files in the M3 lab test. Across four HTTP requests per arm
in ABBA BAAB order, changing only the target head increased decode
from 15.9351 to 16.6935 tok/s. Total time fell from 10.1875 to
9.8203 s. The test used one 64-ID prompt and 128 greedy outputs.
The original MTP export's perplexity measurements do not qualify
this build.

### Optional LM5 source unrolling and weight prefetch

Start with a WARM_BUILD made with `--joint`. The optional build replaces
only the LM5 verifier source and its compiled Metal library. The existing
launcher still selects one 8-row fragment for 2048 → 4096 and two for
the other shapes. The four MMA steps per 32-column tile are written
explicitly. Each activation fragment feeds both accumulators in the
16-row path. The loop reads the next compressed tile before computing
the current tile and handles the last tile separately within each split.
The general prompt and single-position kernels are unchanged.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_prefetch.py --base "$WARM_BUILD" --out "$PREFETCH_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$PREFETCH_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$PREFETCH_OUTPUT" --gpu --joint
rtk proxy python3 -B experimental/qwen4_simd/check_mtp_prefetch.py --base "$WARM_BUILD" --build "$PREFETCH_BUILD" --reference "$JOINT_OUTPUT" --candidate "$PREFETCH_OUTPUT"
```

Use a separate parent run with the same prompt and `--joint` for
JOINT_OUTPUT. A three-position projection replay on M3 checked 28 real
LM5 matrices with seeded inputs. Each candidate matched 15,261,696 FP32
values bitwise. Median paired GPU time fell by 5.2–9.4% across the three
shapes with prefetch. Source unrolling alone gave no consistent gain.
In a separate four-request test with a reduced 64-slot expert cache,
joint averaged 12.858 tok/s and prefetch averaged 12.686 tok/s. All
128 IDs and first-step logits matched. The regular 960-slot test stopped
under memory pressure. Keep the original joint decoder as the default.

### Stage the remaining trellis tables in threadgroup memory

Use a verified WARM_BUILD built with `--joint` and a new TRELLIS_BUILD
directory. The parent already stages the routed expert, attention,
ranked draft and three-position target trellis tables. This variant
also stages shared RTR4 projections, the embedding, both PLE
operations, the scalar and grouped HC projections and the eight-lane
output path. In each affected kernel the group cooperatively loads
4,096 entries and synchronizes before indexed reads. Embedding and PLE
lookup retain FP32 tables (16 KiB). Kernels which already rounded each
weight to FP16 stage the rounded values (8 KiB). LM and NVFP4R tables
retain their original paths.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_trellis.py --base "$WARM_BUILD" --out "$TRELLIS_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$TRELLIS_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$TRELLIS_OUTPUT" --gpu --joint
rtk proxy python3 -B experimental/qwen4_simd/check_mtp_trellis.py --build "$TRELLIS_BUILD" --reference "$JOINT_OUTPUT" --candidate "$TRELLIS_OUTPUT"
```

JOINT_OUTPUT must come from the parent build with the same prompt,
weights and `--joint` settings. One M3 code request matched all 64
prompt state hashes, the complete first logit row, 128 greedy IDs and
80 of 93 accepted proposals. This checks the exercised paths only.
The eight-lane output branch requires separate hardware coverage.
There is no matched throughput comparison or full quality result for
this variant. Copying an entire table for a small projection may cost
more than the saved device reads.

### Tile order

The LM5 SIMD matrix multiply uses 8-column fragments. One decode
position, three verification positions and prompt groups of up to
eight positions each occupy a single token tile. The K splits run
inside a threadgroup. Only the output-row axis spans multiple
threadgroups, so ordinary two-dimensional Morton order would reduce
to a one-dimensional walk here. A wider prompt dispatch with multiple
tiles on both output axes would allow a separate Morton experiment.

An earlier M3 test interleaved expert IDs and output-row tiles on
the scalar routed path. In 320 matched samples per projection at
256 threads, median GPU time with Morton relative to the same
compact linear layout was +0.16% for gate/up and +0.69% for down.
That test changed traversal of distinct expert matrices. It did
not measure a wide dense GEMM.

### Optional packed cache for MTP verification

The joint verifier normally reserves 24 slots in each of 40 layers,
each as wide as the largest expert record in the entire checkpoint.
This opt-in build rounds the largest record **in each layer** up to
4 KiB and uses that stride for 28 slots. The 3.5–10.6 GB split uses
1,264,320,512 bytes for 1,120 slots, down from 1,266,155,520 bytes
for 960. Layouts exceeding the original budget fail during planning.
Prompt staging, the worker, Metal shaders and MTP weights stay unchanged.

Start from a joint build produced by the same checkout. Use fresh
directories for PACKED_BUILD and each run. Set MODE to stock or fast.
REFERENCE must contain a joint run using the same mode and prompt.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_packed.py --base "$WARM_BUILD" --out "$PACKED_BUILD"
rtk proxy env Q4_PACKED_BUILD="$PACKED_BUILD" python3 -B experimental/qwen4_simd/test_mtp_packed.py
rtk proxy python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$PACKED_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$PACKED_OUTPUT" --gpu --joint --router-mode "$MODE"
rtk proxy python3 -B experimental/qwen4_simd/check_mtp_packed.py --base "$WARM_BUILD" --build "$PACKED_BUILD" --reference "$REFERENCE" --candidate "$PACKED_OUTPUT"
```

The M3 lab comparison on the earlier stock build measured 15.294
versus 15.884 decode tokens/s over four requests per arm. All eight
used the same 64 prompt IDs, 128 greedy outputs, BF16 KV, two draft
steps and no prompt reuse. The selectable-router export separately
matched 64 warm states, all first-token logits, output IDs and draft
counts for each router against its own uniform-cache run. Requested
expert bytes fell by 8.51% on stock and 11.28% on fast. These are
reader requests, not physical SSD measurements. A single short
sequence does not qualify corpus perplexity or long-context speed.

### Optional shared command preparation

For the packed joint verifier, add `--prepare-shared` to the build
command above and prefix the corresponding run with
`rtk proxy env Q4_RECORD_NEXT=1 python3` in place of `rtk proxy python3`.
Use the same packed checker. It requires 37 prepared commands at each
three-row position for this build. Leave both options off for the
ordinary packed path.

After submitting a routed command, the CPU can record the next layer's
shared expert work using the known activation buffer addresses. It still
waits for the previous commands to succeed and validates the router IDs
before submitting the prepared command. Layers 3 through 39 consume
these commands. Prompt processing and the serial tail are unchanged.

On the M3 stock test with 64 input IDs and 128 greedy outputs, matched
verification positions averaged 42.009 versus 40.924 ms per output
interval for layers 2 through 39. Both paired trials favored preparation.
The reader wait increased by 0.505 ms per interval. The result covers
this part of verification only. Fast routing and full corpus quality
remain unverified for this option.

## Compact ARM64 draft worker

Use this optional build on a joint export such as PACKED_BUILD. The
worker keeps the original target library and shaders. Only the MTP
companion changes. The checkpoint files stay unchanged on disk.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_compact.py --base "$PACKED_BUILD" --out "$COMPACT_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$COMPACT_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$COMPACT_OUTPUT" --gpu --joint --router-mode stock
```

Use a fresh output directory per run. Set `Q4_FULL_DRAFT=1` to use
the original FP32 Accelerate path in the same worker. Leave the
variable unset to enable the compact path on CPUs reporting both
FEAT_BF16 and FEAT_FHM. Other arm64 CPUs use the FP32 path. The
worker logs `q4compact 67108864` for compact mode and `q4compact 0`
for FP32. This number counts the weight storage saved in bytes.

The [shared NEON kernels](../../lamq_compact_gemv.hpp) process four
output rows per input tile. The predictor keeps the embedding and
hidden matrices in BF16 and expands the LM8 query and output weights
to FP16. Four residual streams share each hidden matrix read. The
remaining matrices use Accelerate. Accumulation order and rounding
can change draft proposals. The target still verifies each proposal.
Compare generated tokens, proposal acceptance and complete request
times before selecting a mode.

Run the CPU numerical tests on a supported Mac from the repository root.

```sh
rtk proxy xcrun clang++ -std=c++17 -O3 -fblocks -Wall -Wextra -Werror -I. -fsanitize=undefined,bounds -fno-sanitize-recover=all tests/shared/test_lamq_compact.cpp -o "$TMPDIR/lamq-compact-test"
rtk proxy "$TMPDIR/lamq-compact-test"
```

### Optional predictor embedding cache

Add `--projected` to the compact build command to include the
[shared cache](../../lamq_projected_cache.hpp). Set `Q4_PROJECTED=1`
for the run command to activate it. Leave the variable unset for
the control. Both settings support the FP32 and compact workers.

Each request starts empty. On a token ID hit the predictor can skip
the Metal embedding fetch, RMS normalization and embedding matrix
multiply. Each vector is stored only if every FP32 value is exactly
representable in BF16. Hidden projections, attention positions and
KV repair remain separate for each occurrence. The first 256 distinct
eligible tokens consume at most 1 MiB of vector storage plus map
metadata. At capacity, misses use the original computation.

The worker logs `q4projected` followed by the enable flag, total lookups,
hits and retained vector bytes. Run the cache test from the repository root.

```sh
rtk proxy xcrun clang++ -std=c++17 -O3 -Wall -Wextra -Werror -I. -fsanitize=undefined,bounds -fno-sanitize-recover=all tests/shared/test_lamq_projected_cache.cpp -o "$TMPDIR/lamq-projection-test"
rtk proxy "$TMPDIR/lamq-projection-test"
```

### Optional three-row PLE verification

The PLE convolution updates one of ten history rows per token. The anchor
always commits. Before a three-row target group starts, save the two
16 KiB rows that its speculative tokens may overwrite. Encode all three
ordered updates in the layer-zero routed command. After completion,
restore only rejected rows and select the corresponding token history.
The three positions share one layer-one expert submission. Serial execution
remains the default. The overlap option also reads the 16 embedding heads
concurrently during layer zero. Prompt processing stays unchanged.

Build from the joint export with a fresh output path. This schedule and
`--prepare-shared` both modify command recording and are mutually exclusive.
The reference should use the same prompt, router and two-proposal policy.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_packed.py --ple-ring --base "$WARM_BUILD" --out "$RING_BUILD"
rtk proxy env Q4_PACKED_BUILD="$RING_BUILD" python3 -B -m unittest discover -s experimental/qwen4_simd -p 'test_mtp_ring.py'
rtk proxy env Q4_PLE_RING=1 Q4_PLE_GROUP=1 python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$RING_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$RING_OUTPUT" --gpu --joint --router-mode "$MODE"
rtk proxy python3 -B experimental/qwen4_simd/check_mtp_ring.py --base "$WARM_BUILD" --build "$RING_BUILD" --reference "$REFERENCE" --candidate "$RING_OUTPUT" --overlap
```

To test synchronous file reads, omit Q4_PLE_GROUP and --overlap.
Unset both environment variables to use the serial control. The flags
are checked by presence. The ring checker validates matched outputs,
accepted prefix lengths, successful staging, all 40 layer widths and
expert traffic. Use the original packed checker for ordinary packed builds.

On M3 the early section from the start of layer zero to the start of
layer three averaged 1,193 ms serially and 637 ms with overlap across
51 grouped steps of a 64+128 stock request. Mean client decode was
16.27 and 16.73 tok/s respectively in two runs each. The individual
rates overlapped. These results are preliminary. The first 128 code
score records matched the archived stock run bitwise. Corpus qualification
and a repeatable throughput gain remain open.

### RTR4 attention tiles

The optional `--rtr4` build adds two Metal kernels for the 24 eligible
four-bit trellis attention matrices in layers 2 through 38. Each group
stages the 8 KiB lookup table once and reuses decoded weights across three
verification rows or four prompt rows. The original attention algorithm,
BF16 KV state and router remain in use. The build embeds the Metal template
in the host library. The packed manifest records the template and patch
hashes. Existing packed builds use their original scalar RTR4 path.

Start with a joint warm build. Use separate fresh directories for the
export and each measurement. These examples keep the PLE ring and
concurrent reads enabled on both arms. Unset both RTR4 switches for
the control. Setting a switch to zero still enables it.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_packed.py --base "$WARM_BUILD" --out "$TILED_BUILD" --ple-ring --rtr4
rtk proxy env -u Q4_RTR4_VERIFY -u Q4_RTR4_PROMPT Q4_PLE_RING=1 Q4_PLE_GROUP=1 python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$TILED_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$SCALAR_OUTPUT" --gpu --joint --router-mode stock
rtk proxy env Q4_RTR4_VERIFY=1 Q4_RTR4_PROMPT=1 Q4_PLE_RING=1 Q4_PLE_GROUP=1 python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$TILED_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$TILED_OUTPUT" --gpu --joint --router-mode stock
rtk proxy python3 -B experimental/qwen4_simd/check_mtp_rtr4.py --base "$WARM_BUILD" --build "$TILED_BUILD" --reference "$SCALAR_OUTPUT" --candidate "$TILED_OUTPUT" --verify --prompt
```

To isolate verification, unset Q4_RTR4_PROMPT and omit `--prompt` from
the checker. For prompt-only runs unset Q4_RTR4_VERIFY and omit
`--verify`. The checker expects 192 prompt dispatches covering 1,512
projections when enabled and 24 dispatches covering 72 projections
per enabled three-token verification group. It also compares the warm
states, first logits, generated IDs, draft counts and layer traffic.

On M3 with 64 prompt IDs and 128 greedy outputs (127 timed intervals),
scalar and verification-only arms averaged 18.69 and 20.00 tok/s over
two requests each in ABBA order. Affected GPU commands averaged 1,620
and 1,322 ms. The first scalar run had longer reader waits. A single
combined run reached 20.15 tok/s in 8.29 s. These are preliminary
measurements. Full-corpus quality and the Unsloth target remain open.

### Launch the next shared expert on the router signal

Build with `--ple-ring --rtr4 --route-event` to include the optional
Metal shared event path. Run with `Q4_ROUTE_EVENT=1` to enable it.
Unset the variable to use the original completion fence. The runtime
checks for support for the blocking shared event wait. It does not poll.

During three-position verification, the host prepares the shared
command for layer L+1 while layer L runs. After the router signals,
the CPU validates all 24 selections against the next bank, submits
its reads and commits the shared work before draining L. The routed
consumer still waits for the read results and compares all ranges.
Failures drain pending GPU work and disk reads. Prompt processing,
short tails and draft selection retain their original schedules.

Use the same packed export and RTR4 switches for both runs. The
checker requires 37 ordered signals per full group in the candidate,
none in the control, identical traffic and the same committed outputs.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_packed.py --base "$WARM_BUILD" --out "$EVENT_BUILD" --ple-ring --rtr4 --route-event
rtk proxy env -u Q4_ROUTE_EVENT Q4_RTR4_VERIFY=1 Q4_RTR4_PROMPT=1 Q4_PLE_RING=1 Q4_PLE_GROUP=1 python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$EVENT_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$FENCE_OUTPUT" --gpu --joint --router-mode stock
rtk proxy env Q4_ROUTE_EVENT=1 Q4_RTR4_VERIFY=1 Q4_RTR4_PROMPT=1 Q4_PLE_RING=1 Q4_PLE_GROUP=1 python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$EVENT_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$EVENT_OUTPUT" --gpu --joint --router-mode stock
rtk proxy python3 -B experimental/qwen4_simd/check_mtp_rtr4.py --base "$WARM_BUILD" --build "$EVENT_BUILD" --reference "$FENCE_OUTPUT" --candidate "$EVENT_OUTPUT" --verify --prompt --route-event
```

On M3 the eight stock requests in BAAB ABBA order averaged 20.128
tok/s with the original fence (A) and 20.126 tok/s with the event (B).
Mean request time was 8.290 s for A and 8.447 s for B. Three B runs
were faster than their paired controls. The first B took 9.280 s,
including 657 ms between shared and routed commands on layers 3–39.
Keep the feature opt-in. All outputs matched and 384 teacher-forced
scores matched stock exactly. Full-corpus quality remains unverified.

### SIMD rotations for projection inputs

The packed builder accepts `--simd-rotation`. In that build,
`Q4_FAST_ROT=1` selects the new transform when the worker creates its
Metal pipelines. Unset it for the original kernel. The implementation
shares `lamq_hadamard` with the other projection kernels. It preserves
the order of the signed FP32 butterflies and the final FP16 conversion.
For 512, 2,048 and 4,096 channels it needs a single threadgroup barrier
between the row and column passes. The kernel requires 32-lane SIMD
groups and uses the original 256 threads and scratch allocation.

For a matched comparison keep the RTR4 verification and prompt flags
and both PLE flags enabled throughout. Leave Q4_ROUTE_EVENT unset.
The checker verifies five pipeline selections, including the shared
down and attention output paths, and compares router traffic, warm
states, first logits, generated IDs and draft counts.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_packed.py --base "$WARM_BUILD" --out "$ROT_BUILD" --ple-ring --rtr4 --simd-rotation
rtk proxy env -u Q4_FAST_ROT Q4_RTR4_VERIFY=1 Q4_RTR4_PROMPT=1 Q4_PLE_RING=1 Q4_PLE_GROUP=1 python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$ROT_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$ORIGINAL_OUTPUT" --gpu --joint --router-mode stock
rtk proxy env Q4_FAST_ROT=1 Q4_RTR4_VERIFY=1 Q4_RTR4_PROMPT=1 Q4_PLE_RING=1 Q4_PLE_GROUP=1 python3 -B experimental/qwen4_simd/run_mtp_warm.py --build "$ROT_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$ROT_OUTPUT" --gpu --joint --router-mode stock
rtk proxy python3 -B experimental/qwen4_simd/check_mtp_rtr4.py --base "$WARM_BUILD" --build "$ROT_BUILD" --reference "$ORIGINAL_OUTPUT" --candidate "$ROT_OUTPUT" --verify --prompt --simd-rotation
```

With the stock router, 28 slots per layer and 64 input IDs plus 128
greedy outputs on M3, the SIMD path won all four matched pairs.
Mean decode throughput rose from 19.81 to 20.36 tok/s and mean request
time fell from 8.516 to 8.246 s. Medians were 19.97 and 20.35 tok/s.
All eight requests matched the prior RTR4 outputs and traffic.
The SIMD build reproduced 384 sampled stock scores exactly. This
experiment remains opt-in pending full-corpus validation.

### Four-token prompt mixing and grouped layer-one history

Use the joint warm export as the base. The optional `--prompt-tiles`
build includes SIMD rotations, RTR4, the PLE ring and router events.
The dedicated runner selects those paths for both arms. Its
`--control` switch disables grouped prompt processing in layer 1
and fused residual mixing in both prefill and verification. The
ordinary packed and warm commands keep their existing defaults.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_packed.py --base "$WARM_BUILD" --out "$TILED_TARGET" --prompt-tiles
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_compact.py --base "$TILED_TARGET" --out "$TILED_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_mtp_prompt.py --build "$TILED_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$CONTROL_OUTPUT" --gpu --control --router-mode stock
rtk proxy python3 -B experimental/qwen4_simd/run_mtp_prompt.py --build "$TILED_BUILD" --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$TILED_OUTPUT" --gpu --router-mode stock
```

The runner expects 64 prompt IDs and generates 128 greedy outputs.
Use fresh directories and leave `Q4_FULL_DRAFT` unset for compact
prediction on supported CPUs. The projected embedding cache is
excluded from this comparison.

Each group of eight prompt positions in layers 2–38 uses two tiles
of four. The final group uses four and three. Each projection loads
one weight for all rows in the tile. The residual update, normalization,
rotations, activation and injection retain their BF16 boundaries.
The verifier uses the three-row version. During prompt processing,
layer 1 orders its convolution writes within eight commands and
commits token history after each successful fence. The runner checks
320 prompt groups, 2,520 direct expert writes, 1,110 four-row and 74
three-row residual tiles, and ordered verification events.

On M3, two tiled stock requests averaged 1.633 s to first token,
22.13 tok/s and 7.371 s overall. The two controls averaged 2.168 s,
20.82 tok/s and 8.280 s. The opening control took 8.856 s. The closer
pair improved from 7.704 to 7.375 s. This small ABBA comparison
measures the combined schedule. The build remains experimental
pending full-corpus quality evaluation.

## Adaptive MTP on Apple Silicon

This opt-in experiment uses the same checkpoint and MTP companion as
the tiled build. It requires ARM dot-product instructions, Metal, and
the existing native build dependencies. Start with the **target**
created by `build_mtp_packed.py --prompt-tiles` above, before running
the compact conversion. Use fresh output directories.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_adaptive.py \
    --base "$TILED_TARGET" --out "$ADAPTIVE_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_mtp_adaptive.py --gpu \
    --build "$ADAPTIVE_BUILD" --weights "$MTP_WEIGHTS" \
    --prompt "$PROMPT" --out "$ADAPTIVE_OUTPUT" --router-mode stock
```

The runner takes 64 little-endian uint32 IDs and emits 128 greedy
tokens through the existing loopback SSE client. Use `--serial-prefill`
to keep the shared expert and following prefix in a single command.
The default separates them on 266 prompt groups so Metal can overlap
independent work. In both modes, expert reads and speculative KV
updates remain subject to the original ordering and completion checks.

The C++ predictor can propose up to three tokens per verification
round. It screens 98,304 vocabulary rows using four-bit weights.
A small margin between the two highest draft scores shortens the
group. Below 0.1 the predictor retries once with FP16 expert arithmetic.
The verifier uses the full target vocabulary and advances only through
the matching prefix plus the target's next token. A rejected suffix
is rolled back. The target keeps eight experts and BF16 KV and state.

Four distinct sets of eight experts require 32 slots per layer.
A cache grant allows early gate/up work only on records already
resident at submission. No new read becomes eligible on completion
during the batch. Before consuming those records the runtime joins
all reads and checks the actual byte ranges against the preview.
The launcher verifies draft decisions, layer visits, event order,
cache traffic, and the observed resident work.

To exercise the native allocation checks for both exports, run from
the repository root with absolute build paths.

```sh
Q4_PACKED_BUILD="$TILED_TARGET" Q4_ADAPTIVE_BUILD="$ADAPTIVE_BUILD" \
  rtk proxy python3 -B -m unittest discover -s experimental/qwen4_simd -p 'test_mtp*.py'
```

### December 17 M3 results

The stock comparison used the same 64 prompt IDs, no prefix reuse,
128 output IDs and 127 timed intervals. One opening adaptive request
took 8.059 s. The following four requests used compact, adaptive,
adaptive, compact order. All first logits and output IDs matched.

| Worker | First token (s) | Decode (tok/s) | Whole (s) | Accepted | Rounds | Sampled peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Tiled compact | 1.766 | 19.680 | 8.225 | 75/102 | 52 | 3287 |
| Adaptive | 1.575 | 22.469 | 7.227 | 83/110 | 44 | 3509 |

macOS storage services were active during this session. Treat these
two-run means as a paired comparison. The earlier local Unsloth
reference reached 28.8073 tok/s and 4.9371 s overall. The adaptive
path remains experimental and requires per-corpus quality checks.

On 2,979 code targets, adaptive scoring matched stock at every position.
Perplexity was 2.86275 against 2.91301 for Unsloth (−1.73%). Documentation
and literature still need separate checks against the 1.5% regression limit.
