# Contributing

Build using the instructions in the README. Keep generated shader headers and
compiled libraries under `build/`. The pinned upstream revision is checked
by the shader generator; do not silently substitute a different kernel source.

## Tests

The [test guide](tests/README.md) groups checks by model and subsystem.
Run the full regression suite from the repository root with the Python
environment used for the build.

```sh
python -m unittest discover -v
```

Keep C, C++ and Objective-C fixtures beside the Python tests that build
them. Use the repository root from `tests` for source paths and include
that directory when compiling fixtures. GPU runs remain opt-in. Keep
experiment-specific tests beside their experiment.

## Tools and reports

Place new command-line tools in the [directory for their filename prefix](tools/README.md).
Keep native harnesses beside their drivers and use package imports across
directories. Put written findings under [docs/reports](docs/reports/README.md)
by topic and link them from the report index.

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
