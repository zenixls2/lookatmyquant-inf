# Offline Qwen4 projection specialization

Run from the repository root on Apple Silicon with Xcode's Metal tools,
the pinned upstream Git objects used by the standalone builder, and a
local Qwen4 split directory. Use new output directories.

```sh
python3 -B experimental/qwen4_aot/build.py --model "$MODEL" --out "$OUT"
python3 -B -m unittest experimental.qwen4_aot.test_plan
```

Use the resulting native_qwen4, libqwen4_native.dylib and shaders
directory together. The standalone memory watchdog and LM5 runtime flag
still apply. To compare with a normal standalone build on AC power,
supply a 256-byte prompt of 64 little-endian token IDs.

```sh
python3 -B build_qwen4_native.py --model "$MODEL" --out "$BASE"
python3 -B experimental/qwen4_aot/compare.py "$MODEL" "$PROMPT" "$BASE" "$OUT" "$CHECK"
```

The planner checks 40 layers, expert geometry, hot and cold format
counts, shared projections and attention shapes. It computes the
nonempty subsets of each layer's possible routed formats, deduplicates
them across layers and adds the full model union as a fallback.
The standalone exporter emits each required projection specialization
once. The isolated runtime patch replaces the two stock mask literals
with generated masks. A valid group accumulates its format mask during
the existing buffer checks, then indexes the compiled pipeline table.
The routing decision itself still uses the current token. The runtime
loads the embedded Metal libraries by matching the supplied shader source
digest and mask. A mismatched source fails initialization. Metal still
creates device pipeline states at startup. Other shader families keep
their original initialization.

plan.json records the metadata fingerprint, layer dimensions, dispatch
masks, source and library hashes. Regenerate after changing the checkpoint
or toolchain. The fingerprint is for provenance. Shape checks and the
runtime format and buffer checks remain necessary. Supported expert
formats are RTR2/3 gate-up and RTR2/3/4 down. This path targets standalone
T=1. The experimental multi-row MTP verifier has its own shader ABI.

## M3 check on December 17

The 10.6 GB checkpoint emitted 34 embedded kernels including 10 routed
variants. The lab checkpoint with the final RTR4 rows recoded to RTR3
emitted 30 including six routed variants. Each matched its control across
248,320 first-token FP32 logits and 16 greedy IDs. The second control
used the original superset kernels with the recoded weights. Timings
for 15 decode intervals were 2.043 vs 2.246 seconds and 2.051 vs 1.952
seconds respectively, control first. These single pairs do not establish
a speedup. This is static specialization. No device timing search or
automatic choice of the fastest tile size has been implemented.
