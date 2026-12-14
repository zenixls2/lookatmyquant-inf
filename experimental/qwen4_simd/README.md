# Opt-in Qwen4 decoder for Apple Silicon

This is an experimental single-token decoder for the split Qwen4 35B A3B
LookAtMyQuant checkpoint. The default build and model files stay unchanged.
The C read pool stages eight routed experts in a 16 MiB buffer. It reads
each resident-format expert directly from seven spans in the original
files. The host records commands while the reads are pending. It commits
only after all reads succeed and the slot assignments are verified.
The SIMD build adds parallel top-eight selection and a rank-16 shared
projection with 32 SIMD groups per threadgroup.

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
at least 52% free and runs under the repository's sampled watchdog.
It saves the prompt, output IDs, first FP32 logits and guard report.
The native time covers the intervals after the first output. It
excludes HTTP delivery and prefill. No corpus qualification is implied.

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
