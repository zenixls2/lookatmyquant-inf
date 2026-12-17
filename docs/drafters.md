# Speculative draft models

The standalone checkpoint benchmark supports two independently supplied
trained draft models. The HTTP server currently uses serial greedy decoding.

## DSpark

The native DSpark implementation follows Intuit's Inkling-compatible
multi-token prediction drafter. It consumes four target layer taps, maintains
its own committed context, runs a batched backbone, and then applies sequential
Markov conditioning and vocabulary picks. Original BF16 checkpoint weights
remain immutable.

```sh
python tools/benchmarks/bench_native_target_checkpoint.py --build-dir build --skip-build \
    --checkpoint "$CHECKPOINT" --reference /path/to/shared-reference.json \
    --preset 128 --width 8 --dspark-checkpoint /path/to/intuit-dspark \
    --kernel-config native_kernel_speculative_config.json \
    --output results/dspark.json
```

The optional Core ML backend uses native Objective-C Core ML calls;
Python is used only to export the model. See `tools/exporters/export_dspark_coreml.py`,
`tools/exporters/export_dspark_shortlist.py`, and `tools/exporters/export_dspark_markov.py` for CLI options.
The benchmark accepts `--dspark-coreml-backbone`, `--dspark-coreml-capacity`,
and `--dspark-coreml-markov`. These paths require compatible exported
models and are experimental. A Core ML device selection does not prove
physical ANE placement.

## DFlash2

The native implementation supports Inco's compatible DFlash2 checkpoint
with BF16 and group-64 affine Q4 Metal draft projections.

```sh
python tools/benchmarks/bench_native_target_checkpoint.py --build-dir build --skip-build \
    --checkpoint "$CHECKPOINT" --reference /path/to/shared-reference.json \
    --preset 128 --width 8 --dflash2-checkpoint /path/to/inco-dflash2 \
    --dflash2-backend metal-q4 \
    --kernel-config native_kernel_speculative_config.json \
    --output results/dflash2.json
```

The target is unchanged by the choice of drafter. Verify accepted proposals,
round counts, exact greedy outputs, and total end-to-end time, including
proposal generation. High acceptance alone does not establish acceleration.
Historical end-to-end experiments remained slower than standalone serial
decoding despite substantial acceptance.
