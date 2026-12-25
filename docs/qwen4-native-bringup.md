# Qwen4 native component checks

## Individual Metal kernel experiments

All seven switches default off. Set one to `1` before opening the native model.
Keep `NATIVE_QWEN4_LM5_T1=1` fixed for the reference and every variant.

| Variable | Scope |
| --- | --- |
| `NATIVE_QWEN4_FUSED_GDN` | Single-token recurrent update and normalization |
| `NATIVE_QWEN4_FUSE_EXPERT_MID` | Routed SwiGLU and signed 512-wide Hadamard transform |
| `NATIVE_QWEN4_GATHER_QMV` | Indexed resident projections, one token |
| `NATIVE_QWEN4_DEVICE_MV` | Standalone T1 resident projections and rotations using GPU router IDs |
| `NATIVE_QWEN4_GATHER_QMM` | Resident projections for 2–4 tokens; repeated expert pairs share decoding |
| `NATIVE_QWEN4_GQA_TILED` | Stage BF16 KV for eight queries, then merge 32 FP32 streams |
| `NATIVE_QWEN4_SDPA_2PASS` | Read KV directly, then merge the same 32 streams |

The two attention switches are mutually exclusive. Both use 528,384 bytes
of private scratch per encode. The grouped projection path requires multiple
rows; a serial T1 decode cannot exercise it. Use fresh output names:

```sh
py=../lookatmyquant/.venv/bin/python
$py -B ../kv-cache-lab/qwen4_kernel_check.py build/kernels-002 results/gdn-probe \
    --name FUSED_GDN --gpu-screen
$py -B ../kv-cache-lab/qwen4_kernel_check.py build/kernels-002 results/gdn-long \
    --name FUSED_GDN --gpu-confirm results/gdn-probe/candidate
NATIVE_QWEN4_GATHER_GPU_TEST=1 NATIVE_QWEN4_GATHER_QMM=1 \
    QWEN4_GATHER_RESULTS=results/qmm-probe $py -B -m unittest \
    tests.qwen4.experts.test_native_qwen4_project_gather.GatherTest.test_build_guarded_runner
```

The short diagnostic checks 16 complete FP32 rows before timing ABBA.
The long diagnostic compares 128 greedy outputs against its first native
control in ABBA/BAAB order and reports the first divergence from the
historical hybrid separately. It does not grant quality qualification.
The projection microbenchmark uses synthetic packed RTR data and seven
routes (three pairs and one singleton). Its GPU times exclude model traversal.

### Device-indexed resident experts

`DEVICE_MV` and `GATHER_QMV` are mutually exclusive. The former adapts
the indexed dispatch in llama.cpp `59b7165` (`ggml-metal/kernels/mul_mv.metal`)
to the native packed RTR tables. It queues resident work after router commit,
before reading the eight IDs on the host. The host still validates the IDs
and schedules cold loads. The last rotation writes resident slots directly
in top-k order. Cold scatter fills the other slots before reduction. An
all-resident batch needs a separate reduction because its command is already
committed. The sign buffer budget includes 9,216 extra bytes per nonempty
layer for the two projection maps and three rotation maps.

The experimental all-staged SIMD/MTP build rejects this switch. It has no
resident expert slabs. To test the standalone build with fresh paths:

```sh
$py -B build_qwen4_native.py --out build/device-mv-new
$py -B ../kv-cache-lab/qwen4_kernel_check.py build/device-mv-new \
    results/device-mv-new --name DEVICE_MV --gpu-screen
$py -B ../kv-cache-lab/qwen4_kernel_check.py build/device-mv-new \
    results/device-mv-long-new --name DEVICE_MV --gpu-confirm results/device-mv-new/candidate
```

On the M3, `results/device-mv-001` matched all 3,973,120 FP32 logits.
The short +11.27% estimate fell to +1.83% over eight 128-output runs
(`results/device-mv-long-001`, 8.3551 to 8.5076 tok/s). ABBA gained
4.26% and BAAB lost 0.38%, so leave the switch off by default. All eight
runs matched the native control's 128 IDs and first logit row. The first
difference from the historical hybrid remained at zero-based index 39.
All guards passed; peak sampled footprint was 4,215,246,424 bytes and
minimum reported free memory was 65%. Full-corpus quality remains unverified.

### M3 results, 0.8.14 integration

`build/kernels-002` matched the pre-integration native control for all
3,973,120 FP32 logits per single-token variant. The initial tiled GQA
experiment changed one prediction; the revised shader preserves the
interleaved reduction order. All switches remain experimental.

| Variant | Short ABBA decode change | 128-output ABBA/BAAB |
| --- | ---: | --- |
| Fused GDN | +4.13% | 8.41794 → 8.41817 tok/s (+0.003%) |
| Fused expert middle | −5.43% | — |
| Indexed QMV | +5.40% | 8.30361 → 8.35285 tok/s (+0.59%) |
| Tiled GQA | −2.61% | — |
| Two-pass SDPA | +0.11% | — |

Short times: `results/kernel-*-timing-001` (first build), except revised
GQA in `results/kernel-GQA_TILED-002`. Both `results/kernel-*-long-002`
comparisons matched all 1,024 native IDs each; the hybrid first differed
at zero-based index 39 in both. In `results/kernel-QMM-projection-001`,
grouped QMM matched 21,504 FP32 outputs and reduced mean GPU time per
gate/up projection from 215.00 to 115.87 µs and down from 105.66 to
67.37 µs. Actual savings depend on repeated routes in multi-row batches.

## Standalone short screen (experimental)

From the repository root, build with `python3 -B build_qwen4_native.py`.
The default shader source is the sibling `~/src/lookatmyquant` at 0.8.14.
Use `--upstream ~/qwen4-upstream-review` for the historical 0.6.2 build.
Keep separate output directories. The component oracle has its own revision
and MLX version, recorded as `parity_oracle` in benchmark reports.
The build uses the split metadata and pinned shader exporters offline. It
enables the T1 reduction tail in this executable only. The resulting program
links Foundation and Metal; neither MLX nor a Python interpreter traverses
the model. `native_qwen4_model.m` owns the device, serial queue, weight
banks, token state and scratch until the decoder and expert submissions drain.
The screen uses 80 positions of cache capacity. It rejects unsupervised setup
before acquiring the device.

Only after the quality workers have released the GPU, use fresh output paths:

```sh
export NATIVE_QWEN4_LM5_T1=1
../lookatmyquant/.venv/bin/python run_native_parity.py --gpu results/native-parity-001
../lookatmyquant/.venv/bin/python tools/benchmarks/bench_qwen4_standalone.py \
  build/qwen4/native_qwen4 models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \
  build/qwen4/shaders results/native-screen-001 \
  --parity-dir results/native-parity-001 --first-logits
```

For the experimental 0.8.14 prefill shortcut, add `--elide-prefill` and
choose a fresh screen directory. Positions 0–62 still update all attention
and recurrent state but omit the last MoE and readout. Position 63 produces
the first prediction. Compare `prompt_seconds` separately from `decode_tps`;
the lab quality worker follows the recorded mode for each independent window.
Leave this flag off for the SIMD bulk ingestion builds.

The wrapper checks the 12 recorded component results and watchdog reports
before launching. It requires AC, the exclusive lane, normal pressure, at
least 30% reported free memory, and the 10 GiB sampled stop under the 16 GiB
ceiling. Component agreement does not establish full-decoder parity.

The binary consumes 64 little-endian uint32 prompt IDs as consecutive T1
steps. The last prompt prediction is output 0. The monotonic timer measures
the following 15 greedy feedback steps through host token availability,
excluding setup, prompt ingestion, optional first-logit copy and file writes.
The optional dump is 248,320 FP32 values in vocabulary order. The wrapper
requires all 16 IDs to match the hybrid reference before reporting a rate.
Prompt execution here is sequential rather than batched; retain mismatches
for diagnosis. This short screen is neither HTTP latency nor a substitute
for repeated 128-output comparisons or cross-checkpoint quality tests.

### Shared gate regression and current limits

`qwen4_shared_gate.metal` must sum each half of the 2048-channel dot
exactly once. The old first SIMD group spanned both halves, duplicating
the second group's work. At prompt position 63, replaying each native
MLP input through the upstream model reproduced the double-counted gate
in 81,920/81,920 BF16 outputs (`results/native-experts-002`). With
disjoint spans, both shared and combined MoE outputs matched the correct
reference on all 81,920 values each (`results/native-experts-003`).
This is local parity on identical inputs, not whole-model logit parity.
For a new guarded replay use a separate dump-enabled build:

```sh
python3 -B build_qwen4_native.py --diagnostic-dump --out build/qwen4-replay
../lookatmyquant/.venv/bin/python tools/diagnostics/diag_qwen4_replay.py build/qwen4-replay \
  results/new-expert-replay --capture
```

The uninstrumented `build/qwen4-gate-001` screen (`results/native-screen-002`)
matched 16 IDs at 8.2784 tok/s. `results/tail-short-001` measured 7.7228
vs 8.1857 tok/s with identical first logits. Long confirmation stopped
in `results/tail-long-001/A0` at zero-based output 39 (12141 vs 3000).
No confirmed speedup. The 24-target native quality diagnostic
`~/kv-cache-validation/qwen4-native-short-001` failed agreement and KL.
Keep `NATIVE_QWEN4_LM5_T1=1` exported for the screens and quality worker.

Teacher forcing (`~/kv-cache-validation/qwen4-prefix-drift-002`, reusing
the guarded hybrid rows from `-001`) found identical native control and
candidate FP32 logits for all 40 × 248,320 values. Both differ from hybrid
at the first row (RMSE 0.12147). At output 39 the logit difference
`3000 − 12141` was +0.02127 hybrid vs −0.06471 native. The reduction tail
does not explain this flip. This comparison is diagnostic, not a timing run.

`qwen4_hc_replay_audit.py` found lower mixed-input RMSE with direct packed
HC than the MLX Q8 repack on all 18 eligible MLP layers at position 63
(pooled 0.000690 vs 0.003855). Disabling HC repacking in the hybrid only
(`~/kv-cache-validation/qwen4-hc-direct-001`) changed its index-39 choice
to 12141 but introduced a mismatch at index 11. Across the 40 teacher rows,
mean KL to native fell from 0.002116 to 0.001688 while mean per-row RMSE
rose from 0.12459 to 0.12871. Keep the pinned reference unchanged.

### Scoring the same decoder

Keep each executable beside its `@loader_path` library. The B executable
and the lab teacher-forcing worker both load `build/qwen4/libqwen4_native.dylib`.
The control and diagnostic use separate `_control` and `_profile` libraries.
The benchmark records the decoder SHA-256 and all shader hashes. A rebuild
requires a matching screen before the lab will score the new bundle.

After the exact 64+16 screen above, from this repository:

```sh
../lookatmyquant/.venv/bin/python ../kv-cache-lab/qwen4_native_quality.py \
  "$HOME/kv-cache-validation/qwen4-native-short-001" \
  --screen results/native-screen-001/report.json
```

The default diagnostic scores eight consecutive targets per corpus. Use
`--full` with a fresh directory for complete coverage. Reference and native
workers run separately under the watchdog. Python supplies teacher tokens and
scores FP32 logits; the native model performs all inference. For every new
64+128 window, `native_qwen4_model_reset` drains pending work and replaces
token and PLE state before position zero. A failed reset retires the decoder.
No throughput is inferred from these teacher-forced runs.

### Measuring the T1 reduction tail

`python3 -B build_qwen4_native.py --compare-tail` produces three binaries
from the same sources. A (`native_qwen4_control`) submits reduction separately.
B (`native_qwen4`) encodes it on the final eligible expert command. Both
exclude profiling. The third (`native_qwen4_profile`) includes host timers
for the B path. After component parity, with the GPU lane free:

```sh
model=models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB
py=../lookatmyquant/.venv/bin/python
$py tools/benchmarks/bench_qwen4_tail.py build/qwen4 "$model" results/native-parity-001 results/tail-short-001
# Only for a positive short screen:
$py tools/benchmarks/bench_qwen4_tail.py build/qwen4 "$model" results/native-parity-001 results/tail-long-001 \
  --confirm results/tail-short-001
$py tools/benchmarks/bench_qwen4_standalone.py build/qwen4/native_qwen4_profile "$model" \
  build/qwen4/shaders results/tail-profile-001 --profile --parity-dir results/native-parity-001 \
  2>results/tail-profile-001.log
```

The first pair measures 15 intervals per process. Confirmation runs ABBA
then BAAB serially with 127 intervals each. Both require exact greedy IDs
against the hybrid reference and bit-identical first-prediction FP32 logits
between arms. Confirmation rechecks the short-screen logits and fingerprints
of both binaries, shaders, parity summary and reference. A different build
requires a fresh screen. The profile excludes the 64 prompt positions; expect
600 router waits for 15 successful forwards. These are host elapsed times,
not GPU timestamps. Router submission includes the prefix and shared expert.
Cold staging includes its internal wait and may include reduction encoding;
do not sum overlapping timers. No instrumented rate enters the comparison.

## Single-token decoder integration (offline)

`native_qwen4_prefix_encode` is the routed-layer prefix callback. It embeds the
token once at layer 0, carries the preceding MLP residual onto each subsequent
router command, then runs the attention input binding, attention core, output
projection binding, residual and MLP input mixer binding. Call
`native_qwen4_prefix_final` on the final mixer/head command for layer 39's
pending residual. This scheduling avoids a separate residual submission;
there is still a CPU route fence. The projection and mixer callbacks require
concrete weight bindings before this is an executable decoder.

`native_qwen4_attention_encode` reserves state exactly once per layer in
`native_qwen4_token_cache`. The 30 GDN layers use the already-reserved chain
entry, and layers 3,7,...,39 write the current BF16 K/V row before reading
the prefix. The cache requests 131,727,360 + 20,480 × capacity bytes, excluding
driver overhead and model buffers. Finish after drain only; failed tokens
must discard and retry the same position, including any separate PLE state.

The full-attention path supports BF16 KV for 1–2,048 tokens only. In pinned
`_qsa_attention`, `end <= indexer_budget` uses all rows, so no indexer history
is created and extension beyond 2,048 is refused. `qwen4_full_attention.metal`
uses 16 query heads, two KV heads, 256 channels, 64-channel partial RoPE,
and 32 interleaved FP32 softmax streams. Test device rounding against MLX
before accepting it, particularly RMS reductions, vector SDPA and sigmoid.
Embedding produces the tiled BF16 hidden state directly. Vocabulary selection
requires all 248,320 FP32 bucket-order logits, including 33 special rows.
Neither the head projection nor end-to-end decoding is verified here.

```sh
QWEN4_SPLIT_MODEL="$PWD/models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB" \
python3 -B -m unittest tests.qwen4.attention.test_native_qwen4_attn_index tests.qwen4.layers.test_native_qwen4_embed \
  tests.qwen4.layers.test_native_qwen4_vocab tests.qwen4.runtime.test_native_qwen4_token_cache tests.qwen4.attention.test_native_qwen4_gdn_cache \
  tests.qwen4.attention.test_native_qwen4_full_attention tests.qwen4.layers.test_native_qwen4_hc_combine \
  tests.qwen4.layers.test_native_qwen4_prefix tests.qwen4.experts.test_native_qwen4_routed_moe
```

These checks use host mocks, checkpoint metadata and offline shader compilation.
They establish neither GPU parity nor throughput.

These are experimental components, not a Qwen4 decoder. Run offline and
CPU checks from this repository on macOS with the Metal toolchain:

```sh
python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_cold tests.qwen4.experts.test_native_qwen4_stage tests.qwen4.layers.test_native_qwen4_lm5
python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_routes tests.qwen4.experts.test_native_qwen4_route_stage tests.qwen4.experts.test_native_qwen4_route_layout
python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_route_project tests.qwen4.experts.test_native_qwen4_scatter tests.qwen4.experts.test_native_qwen4_reduce tests.qwen4.experts.test_native_qwen4_swiglu
python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_gu_input tests.qwen4.experts.test_native_qwen4_cold_encode tests.qwen4.experts.test_native_qwen4_cold_submit
QWEN4_UPSTREAM="$HOME/qwen4-upstream-review" python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_project
QWEN4_UPSTREAM="$HOME/qwen4-upstream-review" python3 -B -m unittest tests.qwen4.parity.test_parity_native_qwen4_project
QWEN4_SPLIT_MODEL="$PWD/models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB" python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_index
QWEN4_SPLIT_MODEL="$PWD/models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB" python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_hot_index tests.qwen4.experts.test_native_qwen4_hot_plan tests.qwen4.experts.test_native_qwen4_hot_store
python3 -B -m unittest tests.runtime.test_run_native_parity
python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_hot_encode tests.qwen4.experts.test_native_qwen4_moe_submit
../lookatmyquant/.venv/bin/python -B -m unittest tests.qwen4.parity.test_qwen4_router_oracle tests.qwen4.parity.test_qwen4_router_bridge tests.qwen4.parity.test_parity_native_qwen4_router tests.qwen4.experts.test_native_qwen4_router_store tests.qwen4.experts.test_native_qwen4_routed_moe tests.qwen4.parity.test_qwen4_routed_compare
../lookatmyquant/.venv/bin/python -B -m unittest tests.qwen4.parity.test_qwen4_moe_oracle tests.qwen4.parity.test_parity_native_qwen4_moe tests.qwen4.parity.test_qwen4_moe_bridge
```

The archive reader copies packed bytes with bounded, reusable storage. The
stager uses that reader with a shared Metal buffer. Its byte budget excludes
thread and index overhead. Submit one batch of up to eight keys, then wait
for its ranges. A successful wait establishes **CPU read completion only**.
Finish all GPU readers before another submit or destruction. Duplicate keys
can share weight storage; each token still needs its own projection result.

For a split checkpoint, use `native_qwen4_route_keys` with the index, an
explicit hot mask and the associated stage's stats. Pass the resulting keys
to `native_qwen4_route_stage_run`. Inside each emit callback, call
`native_qwen4_route_bind` with the original ranges and jobs. Its code offsets
count 32-bit words, scale offsets count FP16 elements and sign spans count
bytes. Use the job's token for input and scatter index for output, even when
multiple jobs share one staged range. Hot routes require separate execution.
Discard partial results on error; a failed fence must be retried before
reusing the slab or releasing its owner.

The separate LM5 input projection consumes one rotated FP16 row and packed
8192 × 2048 weights. `NATIVE_QWEN4_LM5_T1` defaults to `0`. The encoder
does not submit commands or wait for them. CPU mock tests and offline Metal
compilation check the binding contract, not GPU numerics.

## Hot weight lifetime

Create `native_qwen4_hot_store` once per loaded model. The plan validates
`fmt`, `hot_slot` and inverse `eids` for GU and DN before loading packed
weights. The 40-layer local plan requests 1,245,530,560 slab bytes plus
81,920 shared input-sign bytes. Budget for 1,245,612,480 bytes of buffers
plus CPU metadata, Metal overhead and other model resources separately.
These are planned sizes, not a measured GPU footprint.

After successful creation the index can close. Each job then borrows its
layer's immutable buffers; destruction requires all GPU readers to finish.
The synthetic CPU test closes the file and repeats 2,048 lookups without
additional reads or allocations. This checks application-level reuse and
does not guarantee OS page residency.

`native_qwen4_hot_encode` uses these retained buffers to record the hot
destinations of one to four top-eight rows. Each bit of the returned mask
corresponds to an original route position, even when different rows select
the same expert. Allocate two fresh projection metadata slots per eight hot
jobs (round up). An all-cold call returns zero without consuming slots.
On error discard the entire uncommitted command. The mock test checks
scatter destinations, resource reuse and failure handling; it does not
validate GPU arithmetic.

`native_qwen4_moe_submit_run` joins both paths for a caller-supplied layer,
BF16 input and gated shared branch, eight expert IDs per row and FP32 route
weights. Use the same checkpoint for the hot store and cold index. The
submitter checks membership and rotation masks before committing hot work,
then starts cold staging. This permits overlap with CPU reads. Both GPU
paths use the same serial queue and tracked scratch, with **separate**
projection metadata arenas. Reduction runs only after both paths succeed.
On failure discard results and drain before reusing or releasing any
resource. A failed drain retains ownership. Mock ordering tests do not
measure GPU overlap or speed.

To check that the native components link together independently of MLX:

```sh
build=$(mktemp -d)
xcrun clang -dynamiclib -O2 -fobjc-arc -fblocks -Wall -Wextra -Werror \
  -framework Foundation -framework Metal native_qwen4_*.[cm] -o "$build/qwen4.dylib"
otool -L "$build/qwen4.dylib"
```

## Stock router contract

The mixed fixture supplies explicit IDs; it cannot establish selection
parity. For single-token decode, compare 256 logits, 256 probabilities,
eight **ordered** IDs and eight normalized weights independently. The
pinned Qwen4 `runtime_mlx/qwen4/model.py:1028–1033` selects on full FP32
softmax probabilities. MLX 0.32.5 `backend/metal/sort.cpp:344–355` uses
GPU merge sort for argpartition. Preserve lower expert IDs on ties.
The split checkpoint specifies eight routes; `runtime_cuda/qwen4/codec.py`
defaults the omitted `norm_topk_prob` to true.

Boundary fixture: set only input feature 0 to one. Set router column 0
to one for IDs 0–6 and to 2⁻³⁰ for ID 8; all other weights are zero.
Raw logits select ID 8 last. Subtracting the maximum in FP32 rounds both
IDs 7 and 8 to −1, so probability selection must take ID 7 instead.
This distinguishes the stock rule from a logits-only shortcut.

`native_qwen4_router_encode` records two dispatches on a caller-owned
command: a BF16-input, FP32-accumulating matrix-vector product and a full
softmax with stable top-eight selection. Pass `norm_topk_prob=1` for this
checkpoint. The caller must fence before reading IDs for mixed submission.
The five single-token test cases cover stock weights, all-equal logits,
exact and rounded boundary ties, and the ID 7/8 witness. The suite checks
both the oracle and native IDs against known synthetic answers.

`native_qwen4_router_store_create` takes a layer bitmask and byte budget.
Each selected stock gate requires 1 MiB (40 MiB for all layers); lookup
borrows a tracked buffer without reopening the file. Fence before destruction.
`native_qwen4_routed_moe_run` drains earlier work, submits the router,
waits for completion and copies only the eight IDs (32 bytes) to the host.
The mixed submitter consumes the original device weights in selection order.
The shared expert output is still supplied by the caller.

The `--routed` MoE check uses two independently evaluated one-token
inputs in A,A,B,B order, comparing IDs, normalized weights, all unweighted
FP32 route rows and the BF16 final row. Each immediate replay must have
zero cold misses and loader bytes. Hot setup counters must stay constant.
The first input is shared with the separate stock-router check. These
are layer-zero checks; passing them cannot establish full-model quality.

## Qualification order

Use the suite instead of the individual commands below when checking all
components. The first command prints the plan. The second requires an idle
GPU lane and a fresh output directory. It stops at the first failed check.

```sh
../lookatmyquant/.venv/bin/python run_native_parity.py
../lookatmyquant/.venv/bin/python run_native_parity.py --gpu results/native-parity-001
```

The twelve planned checks cover GU input, two projection fixture pairs, the cold
chain, scatter/reduction, LM5, forced mixed MoE, the stock router and routed MoE,
then both MoE checks again with `--reduce-tail`, and GDN rollback/retry.
All eight GDN output fields must match bitwise at all five attempts.
The runner compares the
per-case results and cumulative cold counters against the separate-command runs.
They do not time a decoder.

`NATIVE_QWEN4_T1_REDUCE_TAIL` defaults to zero. With it enabled, a single-row
call with one cold batch appends the unchanged reduction after cold scatter;
an all-hot call appends it after hot scatter. Tracked buffers on one serial
queue order writes. The host still checks every submitted command and discards
the result on any error. Multi-batch and multi-row calls retain a separate
reduction command. CPU command mocks verify one fewer commit and wait on
eligible calls, including recovery from a pending command. GPU timing and
numerical equivalence remain unverified.

`native_qwen4_routed_moe_run_with_shared` accepts a caller encoder on the
router command before its existing wait. The new shared gate encoder consumes
the BF16 shared-down result. Supplying the complete shared projections remains
necessary; the routed fixture still supplies its gated shared input.

The installed split model's shared expert index covers 40 layers, 120
projections (64 LM8, 42 LM6, 11 RTR4, one each NVFP4R, RTR3 and LM5).
Summing all nonempty spans including rank-16 corrections, one gate per
layer and a separate LUT per projection gives 118,239,892 raw bytes;
the largest layer is 3,409,408 bytes. These are header-derived storage
sizes, excluding allocator padding, stage packing and execution scratch.
`python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_shared_index` checks file ranges,
formats and rejection of corrupt layouts without loading model payloads.

`native_qwen4_shared_store` keeps the encoded tensors resident and shares
identical LUTs. Its requested-buffer budget excludes driver overhead and
separate dense packing. `native_qwen4_shared_chain_encode` records two
caller-provided projections around the native SwiGLU and shared gate.
For T1 gate/up, `native_qwen4_shared_input_encode` rotates one BF16 row
with each projection's own signs into FP16 slots 0 and 1. For shared down,
compile the same shader with `native_qwen4_shared_down_input_create` for
512 columns, slot 0 only. Do not use this whole-row rotation for NVFP4R.
The offline tests compile both widths and check the butterfly against
signed sparse inputs. This does not verify the M3's floating-point results.

For LM6/LM8 and RTR3/4 layers, build the packed gate/up and down stages once with
`native_qwen4_shared_pack_create` using preconverted half LUTs. Bind both
with `native_qwen4_shared_pair_bind`. Supply `native_qwen4_shared_block_encode`
to the routed shared callback; it selects the requested layer's immutable
gate and applies rank-16 corrections using the original BF16 inputs and
separate gate/up offsets 0/512. The 16-element FP32 scratch is reused in
encoder order. The installed split has 29 layers entirely in LM6/LM8.
Including RTR3/4 covers 38 layers. Finish the GPU LUT conversion successfully
before the CPU copies half tables into packs. For layer 1 (NVFP4R gate)
and layer 8 (LM5 up), install `pair.special` before binding a one-matrix
pack for the ordinary partner. Both branches write the same FP32 scratch
at offset zero, with a post encoder consuming each result before reuse.
BF16 destinations remain gate at 0 and up at 512. These operations stay
on the router command. `native_qwen4_shared_bind` selects both callbacks
from the persistent bank and publishes the bindings only after every layer
passes. Keep the bank, store, pipelines and both callback contexts alive
through drain. Layer 8 needs `NATIVE_QWEN4_LM5_T1=1` and the separate
512-row `qwen4_shared_lm5_t1.metal` library. Offline tests check ordering, offsets and failure
propagation; numerical parity and timing still require a guarded device run.

```sh
python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_shared_store tests.qwen4.experts.test_native_qwen4_shared_chain tests.qwen4.experts.test_native_qwen4_gu_input
python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_shared_linear tests.qwen4.experts.test_native_qwen4_shared_apply tests.qwen4.experts.test_native_qwen4_shared_pack tests.qwen4.experts.test_native_qwen4_shared_post
python3 -B -m unittest tests.qwen4.experts.test_native_qwen4_shared_bank tests.qwen4.experts.test_native_qwen4_shared_nv tests.qwen4.experts.test_native_qwen4_shared_lm5
```
`native_qwen4_shared_runtime_create` owns the bank, specialized pipelines and
scratch, borrowing a prepared store and consuming fenced LUTs during setup.
Pass `native_qwen4_shared_runtime_encode` and the runtime to
`native_qwen4_routed_moe_layer`. Its prefix callback writes the dedicated
BF16 MLP input before routing. The prefix, stock router and shared expert
use one command and one route fence; cold staging still needs the eight IDs.
The mock tests exercise ordering and failure before commit, not device time.

### T1 recurrent attention

`native_qwen4_gdn_index_open` checks the six steering tensors per recurrent
layer. `native_qwen4_gdn_chain_encode` records convolution and normalization,
delta recurrence and gated normalization on a borrowed command. The
`native_qwen4_gdn_chain_bf16_encode` variant folds the final cast into
the gate store. QKV, Z and A/B projections must supply widened BF16-exact
values. The caller must prepare transposed FP32 convolution weights,
negative exponentials of A_log, bias and norm weights.

The cache requests 131,727,360 bytes for two banks of 30 layers, each
with FP32 `[3,8192]` history and `[32,128,128]` recurrent state. Use model
layer numbers, skipping every fourth layer. After all commands drain,
call `native_qwen4_gdn_cache_finish` with the accepted position and `1`
only if the whole token succeeded; `0` discards pending state. No per-layer
state copy or host readback is required. This is a single-token transaction,
not a multi-token speculative verifier.

`parity_native_qwen4_gdn.m` is a diagnostic bridge compiled with
`-DNATIVE_QWEN4_GDN_PARITY=1` to enable history snapshots. It replays
the oracle's five zero-start steps at positions 0,1,2,2,3, discarding
the first attempt at position 2. All 30 recurrent layers receive identical
synthetic projections. Layer 0 provides history snapshots and FP32 core;
the final recurrent layer provides normalized QKV, recurrence output and
BF16 core. The per-step waits and host copies are for parity only.

```sh
QWEN4_SPLIT_MODEL="$PWD/models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB" \
python3 -B -m unittest tests.qwen4.attention.test_native_qwen4_gdn_cache tests.qwen4.attention.test_native_qwen4_gdn_index \
  tests.qwen4.attention.test_native_qwen4_gdn_pre tests.qwen4.attention.test_native_qwen4_gdn_step tests.qwen4.attention.test_native_qwen4_gdn_post \
  tests.qwen4.experts.test_native_qwen4_shared_runtime tests.qwen4.experts.test_native_qwen4_routed_moe
```

These are offline checks. Full attention, input/output projections, mixers,
embedding and vocabulary traversal still need end-to-end integration.

The installed split checkpoint's headers
account for 1,345 hot and 8,895 cold experts across 40 layers. Membership
alone does not determine a hot expert's format-local slot.

For the separate mixed-route check, `qwen4_moe_oracle.references` targets
layer 0 using one row each of hot, cold and alternating routes, then four
rows with the same mixed set in different slot orders. Selection is forced
for coverage. The upstream reducer receives the router weights for those
IDs and the gated shared branch. Check the **unweighted** FP32 routes
before comparing the reduced BF16 result: rounding can hide route errors.
These fixtures cover 56 route destinations plus a warm repeat of 32, not
natural routing accuracy or corpus quality. With at least eight cold slots,
the pinned first eight cold IDs require 6,868,480 logical payload bytes.
All later cases reuse the first four, so the runner requires 12 deduplicated
hits, eight misses, and unchanged hot payload counters. These are acceptance
criteria, not measured physical I/O. The CPU tests use mocks; generating
real references requires a fresh supervised worker.

To isolate this check on an idle GPU lane, with a fresh output path:

```sh
../lookatmyquant/.venv/bin/python parity_native_qwen4_moe.py --gpu \
  "$HOME/qwen4-upstream-review" models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \
  results/mixed-moe-001
```

The layer-0 bridge reuses one queue and limits hot buffers to 128 MiB and
the cold slab to 16 MiB. These are component budgets inside the supervised
process, separate from the 8 GiB MLX allocator limit.

For the cold projection check, use the pinned fixture directories from the
lab exporter. Each `fixture.json` references an absolute archive path. When
the GPU lane is free, run these separately on AC with fresh output paths:

```sh
fixtures="$HOME/kv-cache-validation/qwen4-project"
python3 parity_native_qwen4_project.py --gpu "$HOME/qwen4-upstream-review" \
  "$fixtures/gu" "$fixtures/dn" results/project-parity-001
python3 parity_native_qwen4_project.py --gpu "$HOME/qwen4-upstream-review" \
  "$fixtures/layer3-gu" "$fixtures/layer39-dn" results/project-parity-002
```

Each pair checks 110,592 active FP32 results **per path** over route counts
1–8 plus inactive-row sentinels. Both the direct encoder and the routed
encoder must match the same fixture independently. The metadata arena
cannot recycle dispatch slots until the completion fence. These checks end
at the projection output, before rotation and scatter. The scatter kernel
copies 2,048 words per job to the original route slot, leaving other slots
for separate jobs or hot experts. Fixture validation alone does not execute
either shader.

Only encode `native_qwen4_reduce_encode` after **all eight slots per token**
have been populated in router order. It consumes FP32 routes and router
weights, rounds the sum to BF16, then adds the gated BF16 shared branch.
Reducing each staged chunk separately would change the rounding order.
The implementation follows MLX 0.32.5's small column reduction for this
shape; device parity must be checked independently of projection parity.

Use matching `mlx` and `mlx-metal` versions (0.33.0 or historical 0.32.5)
for the test oracle. Keep one version across the complete suite.
These commands assume a sibling `lookatmyquant` virtual environment:

```sh
QWEN4_UPSTREAM="$HOME/qwen4-upstream-review" ../lookatmyquant/.venv/bin/python -B -m unittest tests.qwen4.parity.test_parity_native_qwen4_scatter_reduce tests.qwen4.experts.test_native_qwen4_rotate
../lookatmyquant/.venv/bin/python parity_native_qwen4_scatter_reduce.py --gpu \
  "$HOME/qwen4-upstream-review" results/scatter-reduce-001
```

The guarded device check uses synthetic post-rotation inputs. It checks
every FP32 route slot and BF16 output for one through four rows, including
mixed hot/cold slots. It does not exercise the rotation kernels themselves.

## Cold expert activation boundaries

`native_qwen4_cold_submit_run` combines staging, input preparation and the
cold chain. It commits once per batch of staged weights, even when shared
weights generate several job chunks. Use tracked buffers and reserve up to
eight metadata slots for four chunks of eight jobs. The all-hot case skips
submission. Success fills cold destinations only; it does not authorize a
reduction until the hot destinations are ready too.

On failure discard the route results for the entire run. If the arena
remains in use, retain it and its resources through a successful drain on
retry or destroy. A terminal Metal error invalidates results even though
the buffers can be released after completion.

Call `native_qwen4_gu_input_encode` first with BF16 `[rows,2048]` and the
layer's `exp.gu.s_in` I8 `[2048]` tensor. Its FP16 output takes 4,096 bytes
per job. Within one chunk it rotates each referenced token once and writes
the result to each corresponding job row. Pass the same ordered job list
to the subsequent projections. Repeated experts can share weight addresses
but distinct tokens must still use their own rotated inputs.

Check this boundary separately because the layer-0 projection fixtures
start with already rotated inputs. The synthetic cases include repeated
tokens, sparse jobs and untouched FP16 output tails.

```sh
QWEN4_UPSTREAM="$HOME/qwen4-upstream-review" ../lookatmyquant/.venv/bin/python -B -m unittest tests.qwen4.parity.test_parity_native_qwen4_gu_input tests.qwen4.experts.test_native_qwen4_gu_input
# Device check only when the GPU lane is free:
../lookatmyquant/.venv/bin/python parity_native_qwen4_gu_input.py --gpu \
  "$HOME/qwen4-upstream-review" results/gu-input-001
```

`native_qwen4_cold_encode` records the six operations below and scatter
on one caller-owned command buffer. Reserve two projection metadata slots
per outstanding chunk. Its six scratch buffers require 24,576 bytes per
job (192 KiB for eight), excluding GU input, route slots, LUTs, metadata
and staged weights. A nonzero return requires discarding the entire
unsubmitted command. Do not rewind slots consumed by a partial encode
while previously submitted commands still have readers.

For each job, compare intermediate buffers in this order to isolate the
first rounding difference before comparing reduced outputs:

| Operation | Input per job | Output per job |
| --- | --- | --- |
| GU projection | 2048 rotated FP16 | 1024 FP32 |
| GU output rotation or bypass | 1024 FP32 | 1024 BF16 |
| SwiGLU | 512 gate + 512 up, BF16 | 512 BF16 |
| DN input rotation | 512 BF16 | 512 FP16 |
| DN projection | 512 FP16 | 2048 FP32 |
| DN output rotation or bypass | 2048 FP32 | 2048 FP32 |

The BF16 activation path is inferred from the pinned source. Confirm the
actual decode dtype before accepting device comparisons. The GU bypass
still needs the BF16 cast. DN input signs are mandatory.

Read the GU and DN disabled masks for each layer with
`native_qwen4_index_rotation_masks`. Check the return value before using
either mask. Bits are indexed by packed format ID, not expert ID. Pass
the corresponding mask only to output rotations, and zero to DN input.
The local 40-layer split checkpoint has zero disabled masks on both sides;
individual absent output signs can still require bypass.

For the layer-0 composed check, use both matching projection fixtures.
Only the GU fixture supplies input activations. The MLX oracle computes
its own DN input from the GU output. The one-job case checks untouched
rows as well as the active job; the eight-job case permutes scatter order.

```sh
QWEN4_UPSTREAM="$HOME/qwen4-upstream-review" QWEN4_PROJECT_FIXTURES="$HOME/kv-cache-validation/qwen4-project" \
  ../lookatmyquant/.venv/bin/python -B -m unittest tests.qwen4.parity.test_parity_native_qwen4_cold_encode
# Device check only when the GPU lane is free:
../lookatmyquant/.venv/bin/python parity_native_qwen4_cold_encode.py --gpu \
  "$HOME/qwen4-upstream-review" results/cold-chain-001
```

1. Validate device output against the pinned reference before decoder use.
2. Screen a stock-router control and candidate serially with the same 64
   prompt IDs and 16 outputs. Count 15 post-prefill availability intervals.
3. Confirm promising changes with 128 outputs in both ABBA and BAAB order.
   Report setup, prefill, decode, and client delivery separately.
4. Check longer contexts and full-corpus quality against the same Unsloth
   checkpoint. Same-weight bit agreement alone cannot establish quality
   across quantizations.

Run only one GPU workload at a time. On the 24 GiB M3, use the 16 GiB total
benchmark ceiling with an earlier stop at 10 GiB sampled footprint, below
30% reported free memory, or non-normal memory pressure. Sampling does not
enforce an OS-level cap.
## T1 packed attention and tail integration (offline)

`native_qwen4_attn_block_bind` supplies all three prefix callbacks. Bind one
immutable attention view per layer from `native_qwen4_attn_store` (904,891,776
bytes for 130 projections including deduplicated LUTs and full-attention norms).
Count separate DenseStage packs, pipelines and scratch in addition. Use
`native_qwen4_attn_pack_create` and `tools/exporters/export_qwen4_shared.py --attn-rows M
--columns N --fids ID` for each non-LM5 projection. LM5 consumes its own
raw codes. The output projection needs a 4096-wide input rotation.

GDN encodes Z before QKV to reuse raw scratch, then `qwen4_attn_bridge.metal`
computes A/B and converts QKV and Z to widened BF16. Full attention binds
BF16 Q/gate, K and V directly. The two HC blocks retain separate contexts.
Layer 1 requires a PLE callback; `native_qwen4_ple_ids` covers only transactional
row selection. HC packed up/down and PLE arithmetic still need concrete runtime
bindings. `native_qwen4_tail_bind_head` selects the 12-bucket GPU projection
(190,945,902 requested bytes) before permutation and token selection.

Mocks verify ordering and error propagation, not GPU parity or throughput.
None of these encoders owns submission, waits or token publication.

# T1 decoder assembly — offline validation only

`native_qwen4_decode_step` walks all 40 routed prefixes, then submits the
final residual, dense mixer, packed vocabulary and greedy pick together.
The token becomes visible only after completion and successful cache and
PLE publication. A failed route drain keeps the transaction pending; retry
`native_qwen4_decode_drain` before reuse or destruction. A failed PLE
publication invariant retires the session. This loop still uses the stock
per-layer router fence. Only short diagnostic throughput is established.

Setup order (all buffers tracked on one device, serialized sequence):

1. Create `native_qwen4_workspace` (68 buffers, 2,591,708 requested bytes).
   It shares scratch in command order. Bind cache, embed, residual combine,
   MoE chain, GU input, reduction, router store, routed and shared runtimes,
   queue, capacity, final mixer pipeline, vocabulary and packed head.
2. Bind `native_qwen4_ple_runtime` before workspace binding. The 17,218,488
   requested bytes include SHA-256-checked final mixer and PLE steering.
   ID lookup, GPU row decode, KV projection, gate and convolution run in
   the layer-1 prefix; rejection before layer 1 cancels only the ID reservation.
3. Record `native_qwen4_rope_encode` and GDN steering preparation on a setup
   command, fence success and finish the GDN store. Supply the 130-projection
   attention bank and pipelines to `native_qwen4_attention_setup_bind`.
   Bind the 80 residual mixer pairs with separate injection and `inject_raw`.
4. `native_qwen4_workspace_bind` publishes all 40 callbacks together.
   Create the decoder, call step at consecutive positions, destroy after
   drain. Borrowed buffers, weights, pipelines and callback contexts must
   survive destruction. The byte counts above exclude the other banks,
   driver overhead and caches; they are not total process memory.

Offline checks from this directory's parent:

```sh
QWEN4_SPLIT_MODEL=$PWD/models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \
  ../kv-cache-lab/.venv/bin/python -B -m unittest tests.qwen4.runtime.test_native_qwen4_decode \
  tests.qwen4.runtime.test_native_qwen4_workspace tests.qwen4.layers.test_native_qwen4_ple_runtime tests.qwen4.layers.test_native_qwen4_ple_ids \
  tests.qwen4.layers.test_native_qwen4_ple_lookup tests.qwen4.layers.test_native_qwen4_ple_project tests.qwen4.layers.test_native_qwen4_ple_conv \
  tests.qwen4.attention.test_native_qwen4_attn_bank tests.qwen4.attention.test_native_qwen4_gdn_store tests.qwen4.runtime.test_native_qwen4_token_cache
```

Failure injection covers each routed layer, tail encoding, failed command,
invalid pick, cache rejection and blocked drain. Direct packed HC projections
and the pinned runtime's optional Q8 repack differ in isolated replay;
the impact on longer greedy sequences remains unresolved.

