# Contributing

Build using the instructions in the README. Keep generated shader headers and
compiled libraries under `build/`. The pinned upstream revision is checked
by the shader generator; do not silently substitute a different kernel source.

## Tests

Run the synthetic and native wiring suite from the repository root:

```sh
export INKLING_UPSTREAM="$PWD/.deps/lookatmyquant"
export INKLING_MODEL_PY="$INKLING_UPSTREAM/runtime_mlx/inkling/model.py"
python -m unittest discover -v
```

The checkout defaults to `~/src/lookatmyquant` if the environment
variables are unset. Check the unittest skip summary. GPU fixture execution is
explicit, for example `python test_native_target_roots_metal.py --gpu`.
Do not infer device numerical parity from successful offline compilation.

The export was built and tested on Apple Silicon using Xcode 26.3, with
74 test invocations (70 passed, four opt-in cases skipped). The local build
used an explicit `LIBARCHIVE_PREFIX` pointing to an existing libarchive
installation. A fresh Homebrew installation may instead use the prefix
shown in the README.

## Changes

- Keep the checkpoint immutable and preserve accepted-prefix cache ownership.
- Include numerical comparisons for shader arithmetic, reduction-order, or
  layout changes. Test partial commits and rejection across wrap boundaries.
- Put experimental kernel switches in `native_kernel_config.json`, disabled
  until reproducibly faster and quality-qualified.
- Report both wall and GPU execution time, exact token agreement, context,
  checkpoint identity, configuration, and hardware.
- Serialize GPU-heavy experiments on memory-constrained hosts.
- Keep model weights, local corpora, raw logits, and benchmark dumps outside
  version control.

Use focused commits and describe the specific measured benefit or regression.
