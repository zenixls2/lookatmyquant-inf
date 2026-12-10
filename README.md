# lookatmyquant-inf

A research implementation of native Inkling-2-Mini inference on Apple Silicon.
It executes packed checkpoint weights directly in Metal, with a C/Objective-C
runtime and a Rust tokenizer. Python is used for build orchestration, reference
evaluation, and research tooling; the standalone server has no Python or MLX
runtime dependency.

This is an independent experimental companion to
[lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant).
It does not distribute model weights.

## Features

- Native packed projections, mixture-of-experts, convolution, attention, and
  looped decoder traversal.
- Transactional cache updates and bounded convolution history.
- Local OpenAI-compatible greedy chat and streaming server.
- Experimental native DSpark and DFlash2 speculative verification.
- Experimental SSD-backed global KV history with bounded resident recent pages.
- Teacher-forced numerical evaluation and GPU stage profiling.

## Quick start

Requirements: Apple Silicon macOS, Xcode with the Metal toolchain, Python 3.11+
with NumPy, Rust/Cargo, `pkg-config`, `json-c`, and `libarchive`.
Use a compatible packed Inkling-2-Mini checkpoint (the historical experiments
used Inkling-2-Mini-LookAtMyQuant-3.9GB).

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
    --upstream .deps/lookatmyquant --output build --http
```

The upstream checkout supplies pinned shader source at build time; MLX is not
required to build or run the standalone executable. Install the appropriate
Xcode Metal toolchain if `xcrun -sdk macosx metal` is unavailable.

Set the local checkpoint directory and start the server:

```sh
export CHECKPOINT=/absolute/path/to/Inkling-2-Mini-LookAtMyQuant-3.9GB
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
completion limit. See [Serving](docs/serving.md) for configuration and SSD use.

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
- [Benchmarking and quality gates](docs/validation.md)
- [Speculative draft models](docs/drafters.md)
- [Research results and limitations](docs/research.md)

Licensed under [MIT](LICENSE); upstream attribution is retained.
