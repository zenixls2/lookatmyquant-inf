# Contributing

Build using the instructions in the README. Keep generated shader headers and
compiled libraries under `build/`. The pinned upstream revision is checked
by the shader generator; do not silently substitute a different kernel source.

## Tests

Run the core synthetic and native wiring suite from the repository root:

```sh
export INKLING_UPSTREAM="$PWD/.deps/lookatmyquant"
export INKLING_MODEL_PY="$INKLING_UPSTREAM/runtime_mlx/inkling/model.py"
python -m unittest -v \
    test_kv_slab test_native_inference_cache test_native_conv_metal \
    test_native_model_schedule test_native_decoder_layer_metal \
    test_native_dense_window_shader test_native_owned_http_backend \
    test_native_ssd_slot test_native_ssd_attention_metal \
    test_native_target_roots_metal test_bench_native_target_checkpoint \
    test_verification_reference test_eval_standalone_logits
```

The checkout defaults to `~/src/lookatmyquant` if the environment
variables are unset. Check the unittest skip summary. GPU fixture execution is
explicit, for example `python test_native_target_roots_metal.py --gpu`.
Do not infer device numerical parity from successful offline compilation.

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
