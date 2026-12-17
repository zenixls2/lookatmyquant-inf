# Inference tests

Run commands from the repository root. The Python modules drive unit tests,
native binaries and offline Metal compilation. The native fixtures live
beside their drivers. Some checkpoint fixtures are also built by
[the layer builder](../build_native_layer_checkpoint.py) and
[the target builder](../build_native_target_checkpoint.py).

| Directory | Coverage |
|---|---|
| [shared](shared/) | Shared Metal operators and compact CPU matrix kernels |
| [inkling](inkling/) | Model traversal, checkpoints, convolution, KV storage and target roots |
| [runtime](runtime/) | HTTP, worker lifecycle, inference cache, configuration and validation tools |
| [ssd](ssd/) | SSD staging, attention, prefetch and ranking |
| [qwen4/attention](qwen4/attention/) | Full attention, gated delta network and recurrent state |
| [qwen4/experts](qwen4/experts/) | Routing, hot and cold experts, projections, staging and shared experts |
| [qwen4/layers](qwen4/layers/) | Embeddings, hyperconnections, PLE, vocabulary and head |
| [qwen4/runtime](qwen4/runtime/) | Decoder lifecycle, workspace, token cache and standalone benchmarks |
| [qwen4/parity](qwen4/parity/) | Reference math, bridges and parity harnesses |

## Run regression tests

Use the project Python environment on macOS with the Xcode Metal tools and
the native dependencies described in the [build instructions](../README.md).
If libarchive is outside the default Homebrew location, set
`LIBARCHIVE_PREFIX` to the directory containing its include and lib folders.

```sh
# Entire suite
python -m unittest discover -v

# One model, or one subsystem
python -m unittest discover -s tests/qwen4 -t . -v
python -m unittest discover -s tests/ssd -t . -v

# One module
python -m unittest -v tests.qwen4.experts.test_native_qwen4_routes
```

Some checks use local weights or an upstream source checkout. Review the
skip messages and set the relevant paths when available.

```sh
export INKLING_UPSTREAM="$PWD/.deps/lookatmyquant"
export INKLING_MODEL_PY="$INKLING_UPSTREAM/runtime_mlx/inkling/model.py"
export QWEN4_PROJECT_FIXTURES="$HOME/kv-cache-validation/qwen4-project"
export QWEN4_UPSTREAM="$HOME/qwen4-upstream-review"
export QWEN4_SPLIT_MODEL="$PWD/models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
```

The SSD async driver runs outside unittest discovery. The SSD attention
driver supports offline compilation and CPU staging without a device.

```sh
python -m tests.ssd.test_native_ssd_async
python -m tests.ssd.test_native_ssd_attention_metal_gpu
```

## Opt-in checks

Use Python module names so repository imports resolve. Run GPU checks one
at a time on an idle device. Offline compilation alone cannot establish
GPU numerical parity.

```sh
RUN_UPSTREAM_CONV_CPU=1 python -m unittest tests.inkling.test_conv_forward
python -m tests.shared.test_lamq_ops --gpu
python -m tests.inkling.test_native_conv_metal --gpu
# The Inkling KV driver always uses the GPU when run as a module.
python -m tests.inkling.test_native_kv_metal_gpu
python -m tests.inkling.test_native_target_roots_metal --gpu
```

The standalone compact CPU kernel test uses Apple Silicon and Clang.

```sh
xcrun clang++ -std=c++17 -O3 -fblocks -Wall -Wextra -Werror -I. \
  tests/shared/test_lamq_compact.cpp -o "$TMPDIR/lamq-compact-test"
"$TMPDIR/lamq-compact-test"
```

Tests for experimental MTP builds stay with their
[build recipes](../experimental/qwen4_simd/README.md). Those recipes
describe which exported bundles each integration check requires.
