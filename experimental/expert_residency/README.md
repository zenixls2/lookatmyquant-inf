# Rebuilding expert residency for a checkpoint

This experimental kit separates calibration, plan generation and runtime
binding. No expert IDs are compiled into the engine. Rebuild the plan when
the archive changes. Repeat calibration for another workload or router.
Only the C++17 planner and C11 loader are model independent. The included
Apple adapter targets the adaptive Qwen4 split archive with 40 layers,
256 experts per layer, top eight and up to four verification positions.

## Integration

For current builds, follow the [native MTP guide](../qwen4_simd/README.md#expert-policies-and-verification-width). The adaptive builder already applies the cache changes and includes both headers. Use the guide’s CLI options to select a plan.

### Historical lab adapter

The patch targets the generated adaptive verifier sources used in lab
Build 80. Apply it to a disposable copy of those sources before compiling
all translation units, since the statistics struct changes. The loader
and adapter headers must be on the same include path.

```sh
kit="$PWD/experimental/expert_residency"
(cd "$ADAPTIVE_SRC" && git apply --check "$kit/adaptive.patch" && git apply "$kit/adaptive.patch")
(cd "$ADAPTIVE_SRC" && git apply --check "$kit/on_demand.patch" && git apply "$kit/on_demand.patch")
cp "$kit/residency.h" "$kit/qwen4_profile.h" "$ADAPTIVE_SRC/"
```

The commands below describe the historical adapter.
The lab's Build 84 runs the equivalent adapter. Keep the normal model
validation, memory guard and input limits on the calibration worker.

## Reprocessing

For each calibration prompt run the trace-enabled adaptive worker with
`LAMQ_EXPERT_TRACE` set to a **fresh** output file and the normal 32-slot
verifier enabled. Use one worker per trace. Select representative code,
conversation and prose prompts. Reserve separate evaluation prompts.
The trace contains archive keys and record sizes and can reveal usage
patterns. Keep traces and plans local.

From this directory, compile a plan from existing captures with an extra
384 MiB beyond the dynamic cache. The budget and filenames are examples.

```sh
python3 regenerate.py model.pins code.routes prose.routes --extra-bytes 402653184
```

Alternatively, supply repeated `--run` values. Each is a JSON array
containing the actual executable and arguments for one guarded calibration
run. The wrapper invokes it directly, sets a private temporary trace path
and removes inherited plan variables. The command must forward the trace
environment to its native worker. It must exit unsuccessfully on failed
inference. The old plan is replaced atomically only after all commands
and plan generation succeed. Python is optional for existing captures.

```sh
c++ -O2 -std=c++17 plan.cpp -o /tmp/lamq-plan
/tmp/lamq-plan 402653184 code.routes prose.routes > model-new.pins
```

When launching the historical worker directly, set `LAMQ_EXPERT_PLAN` to the plan path. Leave
`LAMQ_EXPERT_TRACE` unset. Set `LAMQ_EXPERT_LRU_ONLY=1` to allow eviction
from every slot at identical memory cost. Unset all three variables for
the baseline. To use on-demand promotion, set `LAMQ_EXPERT_ON_DEMAND=1`
with the plan and unset `LAMQ_EXPERT_LRU_ONLY`. These two modes are
mutually exclusive. The same plan works for all three enlarged-cache
policies without recalibration. A bad or stale plan fails initialization. Remove the plan
variable to use ordinary LRU while rebuilding.

## Contract for other model adapters

A trace starts with `LAMQ-ROUTES-1 ID L K R`. ID is a 64-character
lowercase hexadecimal checkpoint identity, L the layer count, K the number
of archive records, R the maximum simultaneous route count per layer.
Then write K rows in archive-key order, each containing the layer index,
record bytes and aligned slot stride for that layer. Each subsequent row
contains a count and that many key indices from a single layer. End with
`END`. The Qwen4 adapter hashes record geometry and local archive file
identities, sizes and timestamps. Copies or touched files require new
traces. This is a local invalidation mechanism, not weight authentication.
Use a trusted checkpoint digest when available in another adapter.

The planner ranks keys by repeated batch visits times payload bytes
divided by slot stride. Duplicate keys within a batch count once.
The plan stores the identity, geometry, reserve and ordered keys.
`lamq_residency_load` checks compatibility, duplicates, bounds and total
slab budget using the live model. Each layer reserves R ordinary slots
plus its selected fixed slots. Offsets count slots, not bytes. The Qwen4
reader fills a selected slot on first access and excludes it from eviction.
With on-demand promotion all slots are initially available for LRU.
Only a profile candidate seen in two distinct submitted batches is
protected for the remaining lifetime of that reader. A first visit may
be evicted before reuse. The second visit protects the current slot,
including a newly filled slot on a miss. Repeated keys inside one batch
are counted once. Each layer can protect at most its own candidate count,
leaving at least R ordinary slots. No calibration output overrides the live router or supplies weight data.

Run `python3 -B test_residency.py` with C11, C++17 and UBSan available.

On macOS, run `sh test_archive.sh "$ADAPTIVE_SRC"` after applying the
patch. The test creates two different synthetic archives of identical
geometry, rejects the first plan on the second archive, regenerates it
and checks weight bytes after eviction and reuse.

## Build 84 check

The adaptive verifier captured code and documentation and generated 355
pins under a 384 MiB extra budget. On a separate stock prompt only 81 of
those slots were used. The original cache averaged 23.51 tokens/s,
the same enlarged banks with ordinary LRU 22.34, and fixed pins 21.77.
Two runs per arm, one prompt. Keep ordinary cache defaults. Regeneration
makes experimentation repeatable and does not guarantee a faster plan.
