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
