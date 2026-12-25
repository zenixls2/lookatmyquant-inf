# lookatmyquant-inf

A research implementation of native Inkling-2-Mini inference on Apple Silicon.
It executes packed checkpoint weights directly in Metal, with a C/Objective-C
runtime and a Rust tokenizer. Python is used for build orchestration, reference
evaluation, and research tooling; the standalone server has no Python or MLX
runtime dependency.

This is an independent experimental companion to
[lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant).
It does not distribute model weights.

The [shared Metal operators](docs/architecture.md#shared-metal-operators)
serve both Inkling and the experimental Qwen4 decoder. They cover gate
projection, expert selection, activation, expert mixing, packed weight reads
and greedy token selection.

See the [test guide](tests/README.md) for regression suites and opt-in GPU checks.

## Features

- Native packed projections, mixture-of-experts, convolution, attention, and
  looped decoder traversal.
- Transactional cache updates and bounded convolution history.
- Local OpenAI-compatible greedy chat and streaming server.
- Experimental native DSpark and DFlash2 speculative verification.
- Experimental SSD-backed global KV history with bounded resident recent pages.
- Teacher-forced numerical evaluation and GPU stage profiling.

### Config-controlled SSD backport

Native async SSD preloading, advisory DSpark/DFlash2 feature loading, and the
experimental bounded streaming consumer are available behind explicit runtime
configuration; existing inference defaults are unchanged. Build-time
`disable_debug` is **enabled by default**, excluding stage-counter/visit-trace
instrumentation without removing validation or error reporting.
See [configuration, build switches, and qualification limits](docs/ssd-backport.md).
Separate research notes: [Unsloth Qwen4 decode mechanisms and portability](docs/unsloth-qwen4-decode.md).

## Quick start

Requirements: Apple Silicon macOS, Xcode with the Metal toolchain, Python 3.11+
with NumPy, Rust/Cargo, `pkg-config`, `json-c`, and `libarchive`.
For the qualified native configuration use the original 3.9 GB NPZ checkpoint.
The current Hub downloads use newer packed formats. Keep them in separate
directories when reproducing earlier results. For a flat Hub cache snapshot on
APFS, `python3 tools/prepare_native_snapshot.py SNAPSHOT NEW_DIRECTORY`
creates regular files and checks their hashes. This also works for Qwen4
companions whose native readers reject symlinks.

The native benchmark prefers the local packed 3.9 GB snapshot when present.
Pass `--checkpoint` explicitly to reproduce a legacy run. The 0.8.14
Safetensors paths for 3.9 GB and 8.9 GB are experimental. To validate the
packed target layout without submitting GPU work, use a fresh build directory:

```sh
python3 -B build_native_target_checkpoint.py --output build/inkling-current \
  --cpu --checkpoint models/Inkling-2-Mini-LookAtMyQuant-3.9GB
build/inkling-current/target-checkpoint-cpu models/Inkling-2-Mini-LookAtMyQuant-8.9GB
```

For these snapshots `--cpu` checks geometry only. Metal decodes the packed
weights, including fractional RTR buckets. Whole-expert kernels bypass the
legacy row-group tuning switches. They apply inverse rotation per route
before reduction, which can round differently from rotating the weighted
sum. GPU logit parity, throughput and full-corpus quality remain unverified.

See [Qwen4 native bring-up](docs/qwen4-native-bringup.md) for the 0.8.14
build, prompt benchmark and quality checks.

### Model downloads — Inkling-2-Mini quantization variants

Choose a weight budget and follow its Hugging Face link to download the
packed checkpoint. The mixed-precision quantizations use different bit
allocations across weights; bpp is the average bits per parameter.

| Checkpoint | Text weights | Average bpp | Hugging Face download | Native validation |
|---|---:|---:|---|---|
| 3.9 GB | 3.85 GB | 1.18 | [Download](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9GB) | Legacy NPZ only: full-corpus qualified |
| 4.7 GB | 4.72 GB | 1.45 | [Download](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-4.7GB) | Not qualified |
| 5.4 GB | 5.38 GB | 1.65 | [Download](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB) | Not qualified |
| 8.9 GB | 8.85 GB | 2.72 | [Download](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB) | Not qualified |
| 11.2 GB | 11.16 GB | 3.43 | [Download](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-11.2GB) | Not qualified |
| 12.8 GB | 12.74 GB | 3.92 | [Download](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-12.8GB) | Not qualified |

Weight sizes and bpp are from the [upstream published model table](https://github.com/ShinMegamiBoson/lookatmyquant/blob/6170110d7f564f2abc825034d6dbb41894206e17/README.md#inkling-2-mini-39-gb-to-128-gb).
Actual download size and runtime memory requirements are larger than the
text-weight size alone. The native quality and performance results in this
repository apply to the 3.9 GB checkpoint; the other variants require
separate validation.

### Other LookAtMyQuant models

| Model | Hugging Face download | Native support |
|---|---|---|
| Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB | [Download](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB) | [Experimental Qwen4 decoder](experimental/qwen4_simd/README.md) |

The native Qwen4 decoder supports [stock and fast routing](experimental/qwen4_simd/README.md#router-selection).
For guarded speculative requests, see [MTP expert caching and verification width](experimental/qwen4_simd/README.md#expert-policies-and-verification-width).
Stock is the default. Use `--router-mode fast` to opt into different expert
selection, which can change the output.

The [adaptive MTP default](experimental/qwen4_simd/README.md#experimental-scheduling-during-expert-reads)
uses stock routing, wide ranked expert banks, grouped expert fusion and
overlapped reads through the prefill down projection. `native_qwen4 --mtp`
selects this profile with a default adaptive build. The standalone T1
path remains available without `--mtp`.

This Qwen checkpoint uses a different model architecture and a split
weight format. Its opt-in Apple Silicon decoder accepts fixed-length
token ID prompts and runs separately from the Inkling runtime. Corpus
quality validation is incomplete.

### Reference model and optional drafters

| Model | Hugging Face repository | Usage |
|---|---|---|
| Original Inkling-2-Mini | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Original model, upstream reference |
| Intuit DSpark | [intuit/Inkling-2-Mini-dspark](https://huggingface.co/intuit/Inkling-2-Mini-dspark) | Optional experimental drafter |
| Inco DFlash2 | [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | Optional experimental drafter |

The standalone runtime requires the packed LookAtMyQuant checkpoint format.
The original model is not a drop-in replacement. Neither drafter is required
for ordinary serial inference. See [Speculative draft models](docs/drafters.md)
for experimental usage.

### Build

```sh
brew install pkg-config json-c libarchive rust
python3 -m venv .venv
source .venv/bin/activate
pip install numpy tokenizers

mkdir -p .deps
git clone https://github.com/ShinMegamiBoson/lookatmyquant.git .deps/lookatmyquant
git -C .deps/lookatmyquant checkout 6170110d7f564f2abc825034d6dbb41894206e17

export LIBARCHIVE_PREFIX="$(brew --prefix libarchive)"
python build_native_target_checkpoint.py \
    --upstream=.deps/lookatmyquant --output=build --http
```

The upstream checkout supplies pinned shader source at build time; MLX is not
required to build or run the standalone executable. Install the appropriate
Xcode Metal toolchain if `xcrun -sdk macosx metal` is unavailable.

Set the local checkpoint directory and start the server:

```sh
pip install huggingface_hub
# Choose 3.9, 4.7, 5.4, 8.9, 11.2, or 12.8.
QUANT_SIZE=3.9
MODEL_NAME="Inkling-2-Mini-LookAtMyQuant-${QUANT_SIZE}GB"
export CHECKPOINT="$PWD/models/$MODEL_NAME"
hf download "shinmegamiboson/$MODEL_NAME" --local-dir="$CHECKPOINT"
./build/native-owned-http --checkpoint="$CHECKPOINT" --model=inkling-2-mini \
    --port=8080 --context=4096 --prefill-width=1 \
    --kernel-config=native_kernel_config.json
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hello!"}],"temperature":0,"max_tokens":512,"stream":true}'
```

The server listens on loopback and serves one request at a time. Greedy
generation is the supported sampling mode. Reasoning tokens count toward the
completion limit.

## Native command-line configuration

The server accepts `--parameter=value` options in any order.

| Parameter | Default | Description |
|---|---|---|
| `--checkpoint=PATH` | Required | Local packed model directory |
| `--model=ID` | `inkling-2-mini` | Model ID exposed by the HTTP API |
| `--port=PORT` | `8080` | Loopback HTTP port |
| `--context=TOKENS` | `4096` | Reserved context capacity |
| `--prefill-width=ROWS` | `1` | Prompt processing chunk size (1–8) |
| `--kernel-config=PATH` | `build/native_kernel_config.json` | Optional kernel configuration override |

The build copies the default kernel configuration alongside the executable.
The native runtime reads this file automatically and merges any supplied
JSON override before opening the checkpoint. Override values take precedence
over inherited kernel environment variables. Unknown options, duplicate
command-line parameters, and invalid kernel settings are rejected.

For example, the minimal launch command is:

```sh
./build/native-owned-http --checkpoint="$CHECKPOINT"
```

### Experimental SSD-backed context

```sh
mkdir -p results/ssd
NATIVE_SSD_DIR="$PWD/results/ssd" \
NATIVE_SSD_SINK_TOKENS=32 \
NATIVE_SSD_RECENT_PAGES=1024 \
NATIVE_SSD_READ_WORKERS=4 \
NATIVE_SSD_RESIDENT_RECENT=1 \
caffeinate -i ./build/native-owned-http \
    --checkpoint="$CHECKPOINT" \
    --context=12800 \
    --kernel-config=native_kernel_ssd_config.json
```

This retains 8,192 recent tokens plus sink tokens in global attention.
Quality at the full 12,800-token capacity remains experimental. See
[Serving](docs/serving.md) for memory sizing and configuration details.

### Benchmark

```sh
mkdir -p results
python tools/benchmarks/bench_native_target_checkpoint.py \
    --build-dir=build --skip-build \
    --checkpoint="$CHECKPOINT" \
    --kernel-config=native_kernel_config.json \
    --preset=128 --output=results/short.json
```

The native benchmark executable also accepts
`--checkpoint=PATH --build-dir=PATH --spec=PATH --kernel-config=PATH`
directly, using a prepared JSON benchmark specification. See
[Benchmarking and quality gates](docs/validation.md).

## Research status

Historical M3 (24 GB) shared-loop experiments reached standalone serial
19.283 / 17.409 tokens/s at short / long contexts, respectively. These are
historical best observations, not a guarantee for the current snapshot.
The current standalone configuration passed full-corpus requalification with perplexity changes of
+0.214%, −0.062%, and +0.525% on documentation, literature, and code.
All 3,264 evaluated logits rows were bit-identical to the previously
qualified standalone configuration.

The 40% throughput improvement objective remains unmet. Speculative decoding
has not consistently surpassed serial decoding; aggressive SSD eviction has
failed the top-1 agreement gate at longer contexts.

## Developer documentation

- [Architecture and ownership](docs/architecture.md)
- [Native Metal API integration](docs/native-api.md)
- [Building, testing and contributing](CONTRIBUTING.md)
- [Serving and memory configuration](docs/serving.md)
- [Developer tools](tools/README.md) and [regression tests](tests/README.md)
- [Benchmarking and quality gates](docs/validation.md)
- [Engineering reports](docs/reports/README.md)
- [Speculative draft models](docs/drafters.md)
- [Research results and limitations](docs/research.md)

Licensed under [MIT](LICENSE); upstream attribution is retained.
