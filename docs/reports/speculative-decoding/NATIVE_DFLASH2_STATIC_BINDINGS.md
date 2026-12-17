# DFlash2 native Metal static bindings

`native_dflash2_metal.m` resolves each layer's checkpoint names and retains its
weight and optional quantization-affine buffer handles during
`dflash2_metal_create`. Context pushes and proposal encoding use those fixed
handle tables; they do not format layer names or look up weights by name.
The existing setup loading/quantization and public API are unchanged.

Encode helpers bind buffers using fixed-size stack C arrays of non-owning
references rather than allocating temporary Objective-C `NSArray` literals.
The owning `DFMetal` instance keeps every referenced buffer alive. GPU weights,
work buffers, and both KV banks remain allocated at initialization and reused.
KV compaction still swaps the existing banks without creating replacements.
Shader sources, kernel selection, parameter layouts, dispatch dimensions, and
arithmetic are unchanged.

This removes application-side temporary binding arrays and formatted weight
names from each proposal/context push. **It does not make the full call
allocation-free:** Metal creates command buffers and compute/blit encoders at
runtime, and framework internals may allocate. Existing dictionary/array access
for pipelines, work buffers, and KV banks remains. No latency improvement is
claimed without measurement.

## Offline verification

```sh
python3 -m unittest -v tests.inkling.test_native_dflash2_metal_bindings
```

Source guards reject hot-path temporary arrays, name formatting, weight
dictionary lookups, and explicit heap/GPU-buffer allocation. They also pin the
slot-to-checkpoint-name mapping. On macOS the test compiles the implementation
with ARC and runs CPU-only fake command encoders, checking buffer indices,
quantized/unquantized and tiled/untiled projection selection, fallback dispatch,
normalization, RoPE parameter layout, convolution sides, and binary bindings.
It never creates an `MTLDevice`, loads a model, or submits GPU work. This is not
a GPU numerical-parity test or a framework-allocation profiler.

## Actual checkpoint screen

AC-gated interleaved short-context native Q4 DFlash2 runs, with identical
explicit speculative kernel configuration, measured 15.408906 tok/s before
and 15.395739 tok/s after (−0.085%). All 512 generated token IDs and complete
verification windows matched. This establishes no throughput benefit; the
change removes the specified binding/name allocations without changing
shader arithmetic. No framework allocation trace was collected.
Raw: `~/kv-cache-validation/dflash-static-short-*.json`.
