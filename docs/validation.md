# Benchmarking and evaluation

Use an explicit kernel configuration for comparisons. Build once, keep the
same checkpoint, prompt, cache sharing, prefill width and capacity, then
interleave control and candidate runs (ABBA, followed by reverse order for
promising changes). Record GPU frequency and AC power where available.

```sh
mkdir -p results
python tools/benchmarks/bench_native_target_checkpoint.py --build-dir build --skip-build \
    --checkpoint "$CHECKPOINT" --kernel-config native_kernel_config.json \
    --preset 128 --output results/short.json
```

Use `--preset 1088` for the longer decode fixture. These defaults are not
necessarily the same as historical shared-loop records. For exact matched
experiments supply `--reference` with a JSON containing `prompt_ids`,
`output_ids`, and `shared_loop_kv` (and `decode_ids` for teacher forcing).
The report records the resolved configuration and output IDs.

The native benchmark executable also accepts a JSON specification directly:
`build/bench-native-target-checkpoint --checkpoint=CHECKPOINT --build-dir=build --spec=SPEC.json --kernel-config=PATH`.
It reads the default kernel configuration from the build directory and
merges the supplied override before loading the checkpoint. Omitting the
optional flag preserves environment-driven benchmark experiments.

For trained compatible DSpark weights, use `--width 8 --dspark-checkpoint
/path/to/drafter --kernel-config native_kernel_speculative_config.json`.
Alternatively use `--dflash2-checkpoint /path/to/drafter
--dflash2-backend metal-q4` with the same width/profile. Neither drafter is
bundled or used automatically in serial mode.

`--profile-decode-only` collects per-stage GPU timestamps;
`--profile-verification-regions` samples batched prefix/suffix and the first
recurrent row. Diagnostic timing changes command encoding; use unprofiled
runs for throughput comparisons.

## Quality qualification

Evaluate each corpus independently against pinned original Python MLX:

| Metric | Gate |
|---|---|
| Perplexity increase | ≤ 1.5% |
| Next-token accuracy drop | ≤ 1.5 percentage points |
| Top-1 agreement | ≥ 95% |
| Mean KL divergence | ≤ 0.02 nats |
| Cumulative perplexity change vs accepted configuration | ≤ 0% |

Use at least the historical 1088 positions per corpus for comparable
documentation, literature, and code evaluation. Reference generation requires
the upstream Python MLX environment (install the pinned upstream project's
dependencies, including MLX 0.32.5), and the `ReferenceLogits` format records
checkpoint hashes, upstream source hashes, environment, tokens, and per-row
logit witnesses.

Generate a reference for each locally supplied corpus:

```sh
python build_reference_logits.py --upstream .deps/lookatmyquant \
    --checkpoint "$CHECKPOINT" --corpus /path/to/corpus.txt \
    --positions 1088 --output results/reference
```

With a witnessed reference directory and matched accepted report:

```sh
python tools/benchmarks/bench_native_target_checkpoint.py --build-dir build --skip-build \
    --checkpoint "$CHECKPOINT" --kernel-config native_kernel_config.json \
    --reference-cache /path/to/reference --mode teacher --tokens 1088 \
    --context 1152 --full-logits results/candidate.npy \
    --output results/candidate.json
python tools/evaluation/eval_standalone_logits.py --report results/candidate.json \
    --logits results/candidate.npy --reference-cache /path/to/reference \
    --accepted-report /path/to/accepted.json --output results/quality.json
```

The evaluator checks every reference witness and device argmax, then applies
all gates. Inspect `summary.quality_gate_passed` and `full_corpus`. Raw logits
can consume hundreds of megabytes per corpus; do not commit them.

For an independent new research run without an existing accepted report,
qualify the initial serial baseline by replacing `--accepted-report ...`
with `--initialize-accepted` and using a new output path. This checks all
absolute gates on the complete corpus and refuses to overwrite an existing
baseline. Cumulative comparison is unavailable for that first run; keep
the resulting report immutable and use it for all later candidates.

The historical `tools/evaluation/eval_native_kv_accuracy.py` and
`tools/evaluation/eval_native_upstream_accuracy.py` commands require an external older
MLX-backed native API library. Use the standalone reference and logits
commands above for this repository's owned Metal runtime.
