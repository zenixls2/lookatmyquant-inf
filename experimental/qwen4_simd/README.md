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
from `~/src/lookatmyquant` at 0.8.14
(`6d20b8939557bb0fba8fbeffd49f2e03d78d960b`). To reproduce the older
`0abf32d8cfdf5a4c414297c353867d416ef0cd96` export, pass
`--upstream ~/qwen4-upstream-review`. The model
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
[pinned 3-bit Qwen4 companion](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp/tree/6d3a256b807fabf043e117367d15d43a691690f5).
Supply the directory containing layer_00_packed.safetensors,
steering.safetensors and luts.safetensors. These files are separate
from the target. The reader checks their sizes and SHA-256 digests.
The build derives the 98,304 draft vocabulary rows from the target
tokenizer. Verification uses all 248,320 target logits.

Use the same macOS toolchain and upstream source as the other SIMD
builds, with json-c available through pkg-config. Run from the
repository root with fresh build and output paths.

```sh
export MTP_WEIGHTS="$PWD/models/Qwen4-35B-A3B-LookAtMyQuant-mtp"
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

With 0.8.14, all five shared RTR4 shaders already stage their tables.
The trellis builder preserves these source/library pairs and rebuilds the
other five. A mixture of old and new shared shaders fails validation.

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
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_adaptive.py --no-pressure-overlap \
    --base "$TILED_TARGET" --out "$ADAPTIVE_BUILD"
rtk proxy python3 -B experimental/qwen4_simd/run_mtp_adaptive.py --gpu \
    --build "$ADAPTIVE_BUILD" --weights "$MTP_WEIGHTS" \
    --prompt "$PROMPT" --out "$ADAPTIVE_OUTPUT" --router-mode stock
```

For the optional MTP overlap path, add `--overlap` to the adaptive
build command. Use the same runner and a fresh output directory.
This variant supports the adaptive three- and four-position heads.
The separate `--eight` build has a different command schedule.

On Apple silicon with macOS 13 or newer, add `--concurrent-projections`
to the adaptive build to run independent attention projections concurrently.
It can be combined with `--overlap`. Both options are off by default and
incompatible with `--eight`. In the grouped attention path the input
rotation and the first rank-16 LoRA product read the same BF16 row.
Their outputs are disjoint. Metal tracks dependencies across encoders
for the main projection and the final LoRA correction. Each postprocessor
has a 2 KiB private buffer with a separate aligned slot per active row.
KV reservations and recurrent updates retain their original order.
The `parallel_proj` record reports the starting position, width, input
and output encoder counts, and corresponding row counts.

Use `--concurrent-moe` to include the concurrent attention projections
and extend that scheduling to shared experts and the stock router.
Combine it with `--overlap` for the measured MTP path. This option
uses the existing attention scratch layout. Gate and up have separate
rank-16 slots. Special pairs with a reused raw output stay serial.
Grouped router rows write distinct private logits, then a Metal buffer
barrier precedes softmax and top-eight selection. The router uses
16 KiB of extra scratch. The `q4_shared` counter includes scalar steps
since the previous report. The `q4_route` counter covers grouped
attention prefixes only. Full-corpus quality is still under evaluation.

Use `--group-boundaries` on the adaptive build to extend grouping to
layers 1 and 39. This includes `--concurrent-moe` and its projection
prerequisite. Combine with `--overlap` for the measured MTP schedule.
This build supports verification widths 2–4 and leaves prompt processing
unchanged. Use the same runner and a fresh output directory.

At layer 1, each token consumes the preceding expert output, applies
PLE and saves its history checkpoint in sequence. The resulting
per-token vectors share the projection dispatches. GDN and KV updates
remain ordered. The last attention layer reuses the same grouped
projection and routing path. Each group reports 51 interior tiles in
`q4verify_tile` and two additional tiles covering both boundary layers
in `q4boundary`. The native verifier checks the additional row count
before committing. This mode is experimental. The documentation
prompt showed a longer request time in the paired lab trial and
full-corpus quality is under evaluation.

Add `--tile-ple` to the adaptive build for the experimental tiled PLE
projection path. It enables grouped boundary layers and their prerequisites.
Use `--overlap --tile-ple` to also overlap the MTP predictor and target
head. Build into a fresh directory and use the existing adaptive runner.
The eight-position verifier has a different scratch layout and cannot
use this option.

The key and value projections depend on proposed token IDs. They can
run during layer zero before the convolution consumes the expert result.
Each Metal kernel shares a decoded weight vector across 2, 3 or 4 input
rows and keeps separate accumulators. Prompt groups use 4+4 or 4+3 rows.
The existing tracked rotation, raw and auxiliary buffers are reused before
attention needs them. The worker verifies the position and all 16 lookup
IDs for each row before applying the convolution in order. The
`ple_stage` trace records the first position, width and whether the
projection ran in the shared expert command. Resident experts use the
same command as their prefix. Validate each export separately before
choosing it for a workload.

To compare tiled and scalar key/value outputs on your GPU, run the
following from this directory on a free GPU with a fresh report path.

```sh
rtk proxy python3 -B check_ple_tiles.py --build "$ADAPTIVE_BUILD" --report "$PLE_GUARD_REPORT"
```

The test links the exported library, checks width 2–4 input vectors
against the same packed weights and rejects aliased key/value buffers.
A pass covers 1,105,920 BF16 values. Corpus scoring remains a separate
quality check.

Use `--warm-chain` to enable the experimental prompt schedule, grouped
outer layers, tiled PLE and MTP overlap together. It uses the adaptive
three/four-position verifier. Build from the original prompt-tiles
export and run with split prefill enabled, the adaptive runner default.

```sh
rtk proxy python3 -B build_mtp_adaptive.py --base "$PROMPT_BUILD" --out "$CHAIN_BUILD" --warm-chain
rtk proxy env Q4_ADAPTIVE_BUILD="$CHAIN_BUILD" python3 -B -m unittest test_mtp_warm_chain test_mtp_adaptive test_mtp_overlap
```

The 63-row warm pass alternates two banks. After submitting the current
routed expert reduction, the CPU encodes and submits the next shared
experts and, when available, the following prefix. The same Metal
queue orders tracked scratch accesses. Expert IDs and slab slots stay
behind the existing completion checks. Layers 1 and 39 keep their
history and final-layer fences. Expect 266 `warm_chain` records, of
which 228 include a prefix. The grouped layer-zero projection uses
the 4,096-entry RTR3 table in threadgroup memory. It decodes reverse
48-bit groups and applies eight half2 dots in the original order.

Single warm 64+128 stock request on M3 with BF16 KV and stock routing
measured 1.190 s to first token, 28.814 tok/s over 127 transitions and
5.598 s total. The opening request took 6.804 s. This change targets
prefill. Decode differences are within observed run variation.
Full-corpus qualification is pending.

### Temporal GDN on Apple GPUs

Build with `--temporal-gdn` to enable the grouped linear-attention
kernels and all `--warm-chain` prerequisites. This is an opt-in
adaptive verifier variant. Use the same prompt-tiles base for the build
and the state comparison, and a fresh output and guard report.

```sh
rtk proxy python3 -B build_mtp_adaptive.py --base "$PROMPT_BUILD" --out "$TEMPORAL_BUILD" --temporal-gdn
rtk proxy python3 -B check_temporal.py --base "$PROMPT_BUILD" --build "$TEMPORAL_BUILD" --report "$STATE_REPORT"
```

The verifier reserves convolution and recurrent slots in token order.
A SIMD group owns a 128-element recurrent row. Each lane keeps four
FP32 elements in registers and steps through the proposed tokens,
saving every candidate state for rollback. A seven- or eight-row prompt
group needs only the final state. The bridge uses one 395,264-byte
tracked private buffer for normalized inputs, readouts and gates.
Grouped steering, convolution, recurrence and output normalization
share one encoder. Full attention and the single-token path are unchanged.

The probe reconstructs the export source inventory, then compares the
Metal kernels against the scalar pipeline for widths 2, 3, 4, 7 and 8
at all four ring starts. On M3 all 96 BF16 outputs and 44 required
pairs of FP32 state buffers matched byte for byte. The 64+128 stock
request measured 29.21 tok/s and 5.482 s warm. Documentation reached
23.43 tok/s in a separate single run. Full quality scoring is pending.

Use `--causal-rows` to group full attention as well. It enables the
temporal path and its prerequisites. This option requires the adaptive
verifier and cannot be combined with `--eight`.

```sh
rtk proxy python3 -B build_mtp_adaptive.py --base "$PROMPT_BUILD" --out "$CAUSAL_BUILD" --causal-rows
rtk proxy python3 -B check_temporal.py --base "$PROMPT_BUILD" --build "$CAUSAL_BUILD" --report "$CAUSAL_REPORT" --attention
```

For compatible LM6/8 projections, group the 512-wide K and V outputs
across input rows. Append each row to its own KV slot, issue one buffer
barrier, then dispatch queries concurrently. Query i reads only through
position first + i. The encoder reuses projection scratch. Unsupported
K/V shapes retain the previous path.

The attention probe matched scalar queries, outputs and KV bytes in
25 cases spanning widths 2, 3, 4, 7 and 8 and positions up to the
2048-token limit. A warm stock 64+128 request measured 29.50 decode
tok/s and 5.4095 s overall with adaptive MTP. The 4.9371 s target
and the independent corpus quality gates remain open.

Use `--prompt-hc8` to share the hyperconnection projection weights across
eight prompt tokens. This enables `--causal-rows` and works with either
the standard or packed adaptive draft. It changes only prompt processing.
Each SIMD group keeps two sets of four FP32 accumulators and decodes
each weight once. The normalizations and rotations still use four rows.
Complete eight-token groups need 264,192 extra bytes of scratch before
allocator overhead. The seven-row tail uses the existing four-plus-three
path. A 63-row warm pass must log `hc_octets 546`.

```sh
rtk proxy python3 -B build_mtp_adaptive.py --base "$PROMPT_BUILD" --out "$HC8_BUILD" --prompt-hc8 --packed-draft
rtk proxy python3 -B check_temporal.py --base "$PROMPT_BUILD" --build "$HC8_BUILD" --report "$HC8_REPORT" --hc8
```

The guarded probe compares BF16 output bytes from one eight-row projection
and two four-row projections for both matrix shapes, six formats and
four input patterns. All 48 comparisons passed on M3. Across two paired
stock trials the measured prompt GPU span fell by 8.9 and 20.6 ms.
First-token latency fell 11.4 ms in one pair and rose 1.8 ms in the
other. This option remains experimental.

Use `--cross-prompt` to enable `--prompt-hc8` and schedule the first
eight rows of layers 3 through 39 with the preceding layer's last shared
expert command. The same tracked Metal queue orders both input banks.
The final seven rows retain bank one until reduction. The normal fence
protects the CPU read of the next router IDs. A full 63-row warm pass
logs 37 consecutive `warm_cross` records. PLE commits and decode retain
their original schedule.

```sh
rtk proxy python3 -B build_mtp_adaptive.py --base "$PROMPT_BUILD" --out "$CROSS_BUILD" --cross-prompt --packed-draft
```

On M3, two paired stock 64+128 trials reduced mean first-token latency
from 1.0941 to 1.0505 s. The repository export completed two warm stock
requests in 5.3051 and 5.4771 s. First logits, warm hashes, proposal
history and output IDs matched the packed HC8 control on stock, code
and documentation. Corpus qualification is separate.

Use `--async-history` to build MTP prompt KV on a user-initiated
CPU queue while Metal processes the last prompt token. It implies
`--overlap`. The job reads the immutable prompt features and fetches
embedding rows through the same verified archive as anchor prediction.
Only that job updates the draft. The request waits for all 63 history
rows before publishing the first token. A successful run logs
`async_history 63`. With overlap disabled the serial path remains
available. This option does not change the target model or routing.

```sh
rtk proxy python3 -B build_mtp_adaptive.py --base "$PROMPT_BUILD" --out "$HISTORY_BUILD" --cross-prompt --packed-draft --async-history
```

Two paired M3 stock requests reduced mean time from the end of batched
prefill to first-token readiness from 115.60 to 85.54 ms. On stock,
code and documentation, all 63 prompt and 127 later draft KV hashes
matched the serial control. These checks cover the greedy requests.
They do not establish corpus perplexity.

To try the smaller draft scan, build with `--packed-draft`. It includes
`--causal-rows` and requires the adaptive verifier. Use a fresh directory.

```sh
rtk proxy python3 -B build_mtp_adaptive.py --base "$PROMPT_BUILD" --out "$PACKED_BUILD" --packed-draft
```

The MTP screen scans the first 65,536 eligible rows in packed weight
order. The builder retains the complete 98,304-row INT4 screen. At load
time the runtime creates a second inverse map (993,280 bytes) to mask
unwritten logits. If the prompt or any committed input contains a token
in the omitted suffix, the worker restores the original map and scan
width for the rest of the request. The existing full-vocabulary fallback
also remains active. `draft_count` logs the position and new scan width.

The target always verifies with all 248,320 rows. A shorter draft list
can change both guesses and confidence margins. The fallback observes
only committed history and cannot prevent every missed guess. On a
64+128 stock prompt the lab comparison saved 50 ms in draft vocabulary
work and 54 ms overall on average. Code restored all ranked rows at 64
and documentation at 124. This is an opt-in result on three prompts.

The draft is autoregressive. While Metal scores the target vocabulary,
the CPU repairs draft KV from completed hidden rows. After 65,569 packed
rows are ready, a NEON scan selects a tentative token. The CPU can run
one step of the next proposal while Metal finishes all 248,320 rows.
Only the full target result commits tokens. The worker reuses the
tentative step only when position, token, embedding and hidden state
match. On a mismatch it discards the temporary KV and computes the
step with verified inputs. A nonfinite provisional score skips prediction.
The worker logs `anchor_span` for the split commands and `anchor_reuse`
for each attempted reuse. A pending command measures opportunity for
overlap and does not establish simultaneous hardware execution.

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

### Expert policies and verification width

The standalone decoder built by `build_qwen4_native.py` accepts `--mtp`
as its first argument. It locates this checkout's Python launcher and
starts the guarded native C++/Metal worker using the supplied export.
Keep the checkout available and put the intended python3 on PATH.
This mode still requires a 64-ID binary prompt, the supported MTP weights
and a fresh output directory. Ordinary standalone requests are unchanged.

```sh
rtk proxy build/qwen4/native_qwen4 --mtp --gpu --build "$ADAPTIVE_BUILD" \
    --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$RESIDENT_OUTPUT" \
    --router-mode stock --resident-layers 2
rtk proxy python3 -B experimental/qwen4_simd/check_mtp_resident.py \
    "$ADAPTIVE_OUTPUT" "$RESIDENT_OUTPUT"
```

| `--expert-policy` | Verification cache |
| --- | --- |
| `standard` (default) | 32 LRU slots per layer |
| `wide` | 64 LRU slots per layer |
| `auto` | Use 64 if the extra slab fits both `--extra-cache-mib` and current guarded headroom, otherwise 32. The extra budget defaults to zero. |
| `lru` | Variable banks from `--expert-plan`, all slots evictable |
| `fixed` | Same banks with dedicated slots for calibrated keys |
| `demand` | Promote a calibrated key after its second distinct request batch |

For a new compatible split archive, rebuild the export and capture
separate calibration requests with `--expert-trace "$TRACE"` on the
standard streamed path. Keep a held-out evaluation prompt. Run the
[residency planner](../expert_residency/README.md) on those fresh traces.
The native reader checks the plan against local file identities, timestamps
and record layouts. Recalibrate after replacing weights or changing routers.
The 384 MiB budget below applies to extra plan slots.

```sh
rtk proxy python3 -B experimental/expert_residency/regenerate.py \
    "$PLAN" "$CODE_TRACE" "$DOC_TRACE" --extra-bytes 402653184
rtk proxy build/qwen4/native_qwen4 --mtp --gpu --build "$ADAPTIVE_BUILD" \
    --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$PLAN_OUTPUT" \
    --expert-policy lru --expert-plan "$PLAN"
```

### Preparing the streaming verifier during prefill

Add `--prepare-stage` to `build_mtp_adaptive.py` to enable cross-prompt
prefill and prepare the verifier's Metal buffer in parallel. For example,
use `--prepare-stage --packed-draft --async-history` with the usual
`--base` and `--out` arguments. The normal launcher needs no new flags.

During the 63-row prompt pass a background job creates the streaming
stage, then fills four bytes of its empty buffer on a separate Metal
queue. This moves the first GPU access into prefill. The prompt keeps
its own reader. The worker waits for both operations before publishing
the new stage, including on failure. No cache entry is marked valid by
the fill. Each expert must still be loaded before verification reads it.
The log entry `stage_prepared 1 N` records the successful join and exposed
wait in nanoseconds. Setup remains inside the client request.
Run `check_mtp_resident.py CONTROL CANDIDATE --require-stage` to check
that only the candidate prepared a stage and report `stage_wait_ms`.

The option applies to standard banked streaming. Resident layers, custom
expert plans and trace capture keep their usual stage creation path.
Overlapping the two buffer lifetimes can raise the sampled memory peak.
The original build remains available by omitting the flag.

### Retaining prompt experts for verification

Build with `--reuse-prompt-experts` to enable `--prepare-stage` and
retain expert weights from prefill. Use the same cache policy for
the control and candidate. Custom plans, trace capture and resident
layers skip this handoff.

The prompt uses its usual storage for layers 0–3 while the verification
stage initializes. Later layers use a 64-slot view of the same buffer.

* With the standard policy, layers 4–37 retain up to 32 slots each.
  The second half borrows space in unused later banks. The final two
  layers use the original prompt storage.
* With `--expert-policy wide` on the runner, layers 4–39 retain up to
  64 slots each. Each prompt view fits entirely inside its layer's bank.
  This model's wide slab requires 2,756 MiB versus 1,378 MiB standard.

Each layer uses the stride from the packed index. After the layer's
GPU work finishes, the decoder validates the buffer bounds and publishes
the retained keys and ages. Reuse adds no weight copies or Metal buffers
to the selected policy. Only immutable expert weights survive the handoff.
Prompt KV and cross-request prefix reuse are unchanged.

Compare a prepared control with the reuse candidate using
`check_mtp_resident.py CONTROL CANDIDATE --require-windows`.
This checks all 34 standard or 36 wide handoffs and permits changes
in read counts only within the corresponding layers. To test both
cache sizes and the metadata handoff with unequal
layer strides and no model, run the following from this directory.

```sh
rtk proxy xcrun clang -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=bounds,undefined -fsanitize-trap=all test_mtp_window.c -o /tmp/test_mtp_window
rtk proxy /tmp/test_mtp_window
```

### Ranked expert retention

Build with `--ranked-experts` and run with `--expert-policy wide`.
The build option enables prompt expert reuse. In a wide bank, the
reader pins all requested experts, then chooses eviction victims by
router rank and recent reuse. Each visit advances the layer clock by
32 route positions. Rank adds up to 112 positions of priority and
a repeated hit carries forward up to 256 more. The standard 32-slot
bank and explicit residency plans keep their existing eviction rules.
The policy changes retention only. The same eight experts run per row.

```sh
python3 -B build_mtp_adaptive.py --base "$PROMPT_TILES_TARGET" --out "$RANKED_BUILD" \
    --ranked-experts --packed-draft --async-history
Q4_RANKED_BUILD="$RANKED_BUILD" python3 -B test_mtp_ranked.py
python3 -B run_mtp_adaptive.py --build "$RANKED_BUILD" --weights "$MTP_WEIGHTS" \
    --prompt "$PROMPT_BIN" --out "$OUT" --gpu --expert-policy wide
```

Three stock 64+128 runs per arm on M3 averaged 5.243 s with wide LRU
and 5.206 s with ranked retention. Decode averaged 30.31 and 30.55
tok/s respectively. The ranked build matched the original greedy IDs,
first logits and draft history checks. This is an opt-in experiment
with no corpus perplexity qualification.

### Resident layers

`--resident-layers N` loads all 256 experts in each of the first N
layers. With a new `--cross-prompt` export and N of at least two, a
GCD job loads the requested layers during batched prefill. The job
reads the immutable index and builds the resident buffers while
prefill uses its own stage. The request drains the job even if warm
processing fails. Setup remains inside the timed request. Other builds
and the single-layer option load at first verification. Streaming is
the default. `--resident-layer0` selects one.
Use an explicit policy for this experiment. The decoder derives offsets,
formats and rotations from the live index. One SIMD group per layer
combines repeated IDs across two to four positions and sets the indirect
projection grid sizes. One tracked command buffer covers the resident
layers through the next streamed prefix. Each layer has its own error
record. Prefill and later layers keep their existing readers.
The launcher checks the allocation estimate before starting the worker.
The comparison script reports total loader time as `setup_ms` and
exposed join time as `preload_wait_ms` (null for synchronous loading).
Neither number alone measures end-to-end benefit. In an M3 sizing
sweep, four resident layers added 0.91 GiB to the sampled peak. Eight
and sixteen layers slowed the request despite fewer streamed bytes.
On this checkpoint 40 padded banks alone require 11,559,501,824 bytes,
above the 10 GiB worker stop threshold. Keep the watchdog enabled.

For eight positions build a separate export. The manifest selects a
64-slot cache, seven draft positions, transactional rollback and a second
four-row head tile only when the first four predictions match. This
configuration keeps the original projection arithmetic. The experimental
matrix variant that diverged in the lab is disabled. Additional cache
options and serial prefill are rejected for this export.

```sh
rtk proxy python3 -B experimental/qwen4_simd/build_mtp_adaptive.py \
    --base "$TILED_TARGET" --out "$EIGHT_BUILD" --eight
rtk proxy build/qwen4/native_qwen4 --mtp --gpu --build "$EIGHT_BUILD" \
    --weights "$MTP_WEIGHTS" --prompt "$PROMPT" --out "$EIGHT_OUTPUT"
```

The pair checker compares the prompt, first logits, warm hashes and
128 output IDs. Adaptive pairs must also match draft decisions. Equal
cache policies must reproduce the remaining streamed layers' read counts
and bytes. Eight-position requests have their own draft, commit and
head checks. Staged bytes include preload and verification reads and
exclude prefill. They measure logical reader traffic.

One matched stock request per arm measured 21.24 tokens/s streamed and
18.63 with eight resident layers plus variable LRU. Logical reads fell
from 10.30 to 8.35 GB while sampled peak footprint rose from 3,509 to
5,799 MiB. The separate eight-position verifier measured 13.12 tokens/s.
These are smoke measurements. Streaming with adaptive widths remains the
default.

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

### Concurrent DFlash2 for the adaptive verifier

This experimental runner accepts the five-layer Qwen4 LM8 compact
predictor produced by the lab's qwen4_dflash2/live_weights.py. Supply its
trusted SHA-256 and the same model and MTP weights used for that pack.
Use fresh export and result directories.

```sh
python run_dflash.py build "$PROMPT_TILES_TARGET" "$EXPORT"
python run_dflash.py run "$EXPORT" "$MTP_WEIGHTS" "$PROMPT_BIN" "$OUT" \
    "$COMPACT_WEIGHTS" "$SHA256"
```

The guarded worker processes one stock 64+128 greedy request. MTP chooses
the width and generates its candidates sequentially. DFlash2 runs on a
separate Metal queue while the target verifies the current block. It reads
only committed features from layers 19, 23, 27, 31 and 35. The worker
joins after verification. A prediction can supply the next block only
when its prefix matches every committed token and its remaining suffix
covers the entire proposal. The target still verifies every substitution.
The final single-token step has no successor to predict.

Use `--shadow` to measure concurrent execution without substituting tokens.
Use `--predictions FILE` to compare with a prompt-specific offline reference
of 127 × 7 uint32 IDs. The default checks timing and reuse without that
reference. Require a successful exit and overlap.json. The audit rejects
missing rounds, missing layers and any draft with zero overlap against the
union of the recorded verifier command intervals. GPU timestamps establish
overlapping command lifetimes, not simultaneous use of individual GPU cores.
The output directory includes committed hidden features in features.bf16.

The Qwen4 checkpoint uses causal sliding attention in all five layers.
Each of the eight draft queries sees the committed prefix and draft rows
through itself. The test below checks all 16 heads of every row against
a double-precision CPU calculation at prefix lengths 64, 127 and 190.

```sh
xcrun clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal test_dflash_gqa.mm -o /tmp/test_dflash_gqa
/tmp/test_dflash_gqa
```

Rebuild older DFlash2 exports and regenerate offline predictions before
passing `--predictions`. The original full-block mask produced different
draft IDs. In a stock 64+128 run the causal version matched all target
IDs. All 49 draft commands overlapped verification (78.47% of draft GPU
time). Reuse changed eight blocks and achieved 22.60 decode tok/s in
6.650 s. Shadow mode ran at 24.54 tok/s in 6.418 s. The archived
prepared-stage MTP run reached 30.17 tok/s in 5.233 s. Concurrent
DFlash2 remains experimental without corpus perplexity qualification.

### Optional routed reduce-scatter

Build with `--scatter-rows --packed-draft --async-history` and the usual
`--base` and `--out` arguments. This enables prepared staging. Use the
normal adaptive launcher. The build manifest binds the shader patch to
the export. Set `Q4_SCATTER_BUILD` to the export directory when running
`python -B -m unittest test_scatter` to include its manifest tests.

Each group of 16 lanes shares the trellis carry bits from adjacent chunks
of the same row. The first two XOR exchanges split four output rows
among four quartets. The last two sum the remaining partials in the
original order. Four lanes write one scaled result each. This applies
to routed gate/up and down packets during prefill and verification.

On the stock M3 64+128 test the two measured pairs saved an average of
5.7 ms in prompt routed commands and 22.4 ms in decode routed commands.
Longer gaps between layers offset the savings. Mean request time was
5.215 s versus 5.213 s for prepared staging alone. Leave this option
off by default. The greedy checks do not establish corpus perplexity.

### Grouped expert outputs

Add `--output-grid` to the ranked adaptive build above. This enables
prompt expert reuse and requires the adaptive verifier without
`--scatter-rows`. Set `Q4_GRID_BUILD` when running
`python3 -B -m unittest test_mtp_output_grid` to check the export.

For each group of two to eight rows, the first Metal dispatch rotates
expert outputs into separate slices of 512 KiB of tracked private
scratch. The second performs the eight-way sum in the original order
and adds the shared branch with the same BF16 rounding. The stock
64+128 request used 4,160 dispatches for these operations, down from
17,360. In two paired M3 trials the mean request fell from 5.108 to
4.995 s. The repository replay took 5.078 s at 31.42 decode tok/s.
These measurements use MTP alone and do not establish corpus perplexity.

For concurrent DFlash2, add `--output-grid` to the `run_dflash.py build`
command. This option also selects ranked expert retention and the wide
bank at runtime. The normal run command still requires the compact
weights and their trusted digest. Inspect `overlap.json` after the run.

With this option both causal reuse runs overlapped all 49 draft
commands with verification. The repeat reached 23.04 tok/s in 6.623 s,
with 79.68% of draft GPU time overlapping verification and 0.42 ms
total join time. Both runs matched the prior causal reuse tokens,
first logits and committed features. Reuse changed eight blocks per
request. MTP alone remains faster on this prompt.

### Experimental scheduling during expert reads

Build the combined path on Apple Silicon from the unmodified
`--prompt-tiles` target described above. Run from the inference checkout.
Use a matching packed MTP directory, a 64-token prompt binary and fresh
output paths. A build without variant flags selects the pressure profile.
Use `--no-pressure-overlap` for the earlier plain adaptive verifier.
Explicit research variants such as `--eight` still select their own settings.

```bash
P=experimental/qwen4_simd
rtk proxy python3 -B "$P/build_mtp_adaptive.py" \
  --base "$TILED_TARGET" --out "$PRESSURE_BUILD"
rtk proxy python3 -B "$P/run_pressure.py" --gpu --build "$PRESSURE_BUILD" \
  --weights "$MTP" --prompt "$PROMPT" --out "$RESULT"
```

Both `run_pressure.py` and `native_qwen4 --mtp` with this build default to
overlap through the prefill down projection. Use `--no-prefill-down` to
limit prompt overlap to the earlier stages. Older non-pressure builds
retain the standard expert policy. The builder enables the ranked output grid, packed MTP
and asynchronous history. Use this launcher for stock routing and wide
banks. It checks the normal adaptive trace and all 190 KV digest records,
then uses the route keys to replay prompt LRU, layer handoff, ranked
eviction, pressure history and packet grants. Only a successful replay
writes `pressure.json`. Compare KV digests with a reference separately.
The trace contains routed expert IDs. Keep it with local test artifacts.

For the 0.8.14 adaptive MTP comparison, add `--mtp-fused-mid` to the
builder. Run the resulting binary with `--prefill-down` in both arms.
Only the B run adds `--mtp-fused-mid` to `run_pressure.py`. The normal
`mid_grid` already fuses SwiGLU and the signed transform across rows.
B substitutes the single-row `qwen4_expert_mid` kernel for each contiguous
run of selected experts within a row, retaining early and late visit masks.
The runner checks for a dispatch marker before writing `pressure.json`.
The standalone `DEVICE_MV` hot-bank path is incompatible with this
verifier's staged expert packets and stays disabled.

After a warmup, run the two arms serially in ABBA then BAAB order.
From the inference root, compare the eight directories in execution order:

```bash
python3 ../kv-cache-lab/qwen4_pressure_compare.py --order ABBABAAB \
  "$RESULT"/{0,1,2,3,4,5,6,7}
```

This checks the prompt and generated IDs, first full vocabulary row,
ordered expert keys for grouped calls, speculative decisions and committed
KV digests. It excludes the pending-read counts, which depend on I/O timing.
The comparison does not score all vocabulary rows or qualify corpus quality.

For a separate diagnostic pair, build with `--audit-logits` (implies
`--mtp-fused-mid`) and repeat A and B once. The worker checks finite
values and greedy picks and hashes all 128 committed FP32 vocabulary rows.
Compare with the same script in AB order. Audit timings are excluded.

On the 24 GB M3, the 0.8.14 rebuild with stock routing and 64+128 tokens
averaged 29.911 tok/s and 5.396 s per request for the grouped grid versus
29.733 tok/s and 5.422 s for the replacement. B lost 0.16% in ABBA and
1.03% in BAAB. All 1,024 output IDs matched; the separate audit matched
31,784,960 FP32 values by row digest. Keep the grouped grid as the
adaptive MTP baseline. Code and documentation single runs of the baseline
reached 31.23 and 24.12 tok/s respectively. Corpus quality remains open.

**Experimental GDN checkpoints.** Build the four-slot pressure variant
with `--gdn-log`. Use that same build in `run_pressure.py` for A (no
extra flags) and B (`--gdn-log`). Keep the default grouped expert grid
on both arms. For a separate diagnostic pair, add `--audit-logits` to
the build command and compare the two directories with
`../kv-cache-lab/qwen4_gdn_compare.py A B`. Use fresh paths for each run.

B keeps four convolution slots, two FP32 recurrent states and three
24,704-byte log entries per GDN layer. The final state is ready on full
acceptance. A partial accept recomputes only the accepted prefix from
the preserved base, in order, before making the new state visible. The
repair adds one Metal submission and wait per partial acceptance. The
diagnostic hashes all 30 recurrent states after each grouped verification;
it also hashes the committed vocabulary rows. The stock 64+128 audit
matched all 44 grouped checkpoints (19 repairs) and all 128 logit rows.

For a separate placement experiment use `--gdn-log` on both runs and
add `--first-at-two` to B in `run_pressure.py`. Only width-two groups
change: save row one and log row two. Keeping one row requires no repair;
keeping both replays the second update in place before publishing. A
workload that usually accepts both rows can incur extra waits. The
runner checks `ntfirst` markers against the width-two verification trace.

The builder installs `read_pressure.h` and applies `read_pressure.patch`,
`expand_pressure.patch`, `down_pressure.patch`, `prefill_pressure.patch`
and `grant_trace.patch` after the output grid. The following measurements
describe the individual development builds.

The scheduler uses only current and past request keys and join times.
With at least three slow reads in the last eight sampled groups the
expanded version starts all granted cached gate/up packets for a new-key
batch that would launch an early command. Every new slot remains behind
the reader fence. Check `q4grant` with `Q4_CHECK_HISTORY=1` against route
order before using experimental results. The standard launcher only
validates the original `q4hits` records. Additional commands are logged
as `q4cold` and `q4expand`.

On M3 with the same stock prompt, 64 inputs, 128 greedy outputs, 127
timed transitions, BF16 KV and packed MTP, two reversed pairs under
storage pressure averaged 25.83 tok/s and 6.461 s with the first patch,
27.16 tok/s and 6.248 s with both. The individual request savings were
424 ms and 3 ms. All seven runs including warmup and two other prompts
matched reference output IDs and first logits. These timings do not
establish a corpus quality result or a low-pressure speedup.

Apply `down_pressure.patch` after both pressure patches to extend the
same expanded grants through the middle and down projections. Only
direct grids up to four rows qualify. All visits to a cached expert
fit one packet. The masked middle shader skips ungranted threadgroups
before accessing the slab. Final rotation and reduction wait for the
full join. For each expanded grant check the corresponding `q4resdown`
record in order against width, cached expert count, unique expert
count and number of granted visits.

On a separate M3 trial with the same 64+128 setup, the expanded gate/up
control averaged 29.38 tok/s and adding early down averaged 30.29 tok/s.
The two reversed pairs saved 118 and 142 ms in decode. First-token
timing differed by 1.484 s in the first pair. In the second pair, with
first-token times within 2 ms, whole-request time fell from 5.758 to
5.618 s. Output IDs and first logits matched on stock, code and
documentation probes. Full corpus quality and low-pressure performance
remain unverified for this variant.

For the 63-row prompt pipeline, apply `prefill_pressure.patch` after
`down_pressure.patch`. After the first tile of each layer, at least four
pending reads enable early gate/up projections for pinned cache hits.
The seven- and eight-row tiles may require two packets per expert.
Grant all visits together. The launcher option `--prefill-down` also advances
the masked middle and down projections. Omit that option for
gate/up only. With `Q4_CHECK_HISTORY=1`, replay the 320 `q4prefill`
masks in route order, checking `q4warmfront` packet counts against the
sum of visits per cached expert rounded up in groups of four. For the
extended path check `q4warmdown` against the same packets and visits.

Two reversed stock M3 trials using the preceding 64+128 recipe gave
these means after one excluded warmup. All variants retained the
previous decode overlap and matched first logits and all 128 IDs.

| Prompt schedule | First token (ms) | Request (ms) |
|---|---:|---:|
| Wait for reads | 1357.0 | 5522.0 |
| Early gate/up | 1269.7 | 5445.0 |
| Early through down | 1269.5 | 5443.1 |

The two early schedules were close in this sample. These experiments
do not establish a low-pressure gain or full-corpus quality.

The combined repository build with grant tracing and KV digests ran
the stock 64+128 request in 5.193 s at 31.20 tok/s with gate/up only
and 5.067 s at 31.71 tok/s with `--prefill-down`. These are single
post-warmup checks. Both matched the reference first logits, 128 IDs,
190 KV digests and 2,080 route groups. Neither reached the 4.9371 s
request target. Independent corpus qualification remains open.

### Optional packed MTP vocabulary screen

Build with `--draft-cascade` to include the pressure overlap recipe and
a two-stage draft scan. Use a fresh build directory and the same base,
weights and prompt as the pressure example. Leave the flag off for the
control. Set `LAMQ_CASCADE_TRACE=1` for post-fence diagnostics. Each
`cascade` line reports eligible rows, remaining threadgroups, proposed
ID, prefix peak, runner-up and GPU seconds.

The first dispatch scans 24,576 ranked INT4 rows. Each SIMD group
reduces 128 scores to two maxima, preserving ties, and clears stale
suffix scores. A second reduction sets the indirect launch count to
zero for a peak of at least 27 or a gap of at least 6. Otherwise scan
the remaining rows up to 65,536 or 98,304. The full vocabulary fallback
and target verification remain unchanged. This is a heuristic. It can
alter draft IDs, margins and speculative widths on unseen input.
The three tuning prompts are regression fixtures. See the
[optimization board](../../docs/qwen4-optimization-board.md) for timing.

### Optional contiguous expert records

For a compatible split Qwen4 target, precompute one on-disk record per
expert whose native projection data spans seven regions. Use a fresh
local build directory. This option enables the pressure overlap recipe
and leaves the model directory untouched.

```bash
P=experimental/qwen4_simd
rtk proxy python3 -B "$P/build_mtp_adaptive.py" --contiguous-experts \
  --base "$TILED_TARGET" --out "$CONTIGUOUS_BUILD"
rtk proxy python3 -B "$P/run_pressure.py" --gpu --prefill-down \
  --build "$CONTIGUOUS_BUILD" --weights "$MTP" --prompt "$PROMPT" --out "$RESULT"
```

The native index supplies all seven offsets and sizes. The offline packer
copies codes, scales and sign bits directly, checks the bytes as it goes
and records a SHA-256 digest. The builder separately hashes the completed
file before publishing the export. The tested checkpoint produced 1,345
records and a 1,245,530,560-byte `experts.bin` (1.16 GiB). The number of
records and total size come from the model. Existing contiguous experts
still read directly from the original files.

Build and run on the same machine. Keep the model and build read-only
during inference. The loader checks the ordered mapping and local file
identities, including inodes, sizes and change timestamps. It keeps the
original layer banks and reader pool. The fast check assumes immutable
files and avoids hashing the entire payload on every request. Rebuild
after copying, editing or replacing weights or the pack. To recheck
the full digest and exercise native rejection of a same-size replacement,
run the integration tests from the inference checkout.

```bash
(cd "$P" && Q4_PACK_TEST_BUILD="$CONTIGUOUS_BUILD" \
  rtk proxy python3 -B -m unittest test_contiguous_experts)
```

Use absolute paths and a fresh result directory. For paired comparisons,
build the control with `--pressure-overlap` alone. Keep prefill settings
identical. Record offline build cost and worker startup separately from
the request timer. The [optimization board](../../docs/qwen4-optimization-board.md)
reports the experimental timing and variability.
