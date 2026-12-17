# Config-controlled SSD and native drafter backport

This ports the native C/Objective-C/Metal SSD work from `kv-cache-lab`.
No model weights or Python inference implementations are included.
Existing dense and sink/recent inference defaults are preserved. Experimental
policies are **not enabled by default** and are not a new performance claim.

## Compile-time: disable debug (default enabled)

`native_build_config.json`:

```json
{"disable_debug": true}
```

Build the native runtime and optional HTTP server:

```sh
python3 build_native_target_checkpoint.py --output build/native --http
```

This compiles with `NATIVE_DISABLE_DEBUG=1` and `-g0`. It removes Metal stage
counter instrumentation and disables allocating visit traces. Requests for
those diagnostics fail explicitly. Routine kernel-config success logging is
also omitted. Error reporting, argument/resource validation, barriers,
transaction checks, full-logit export, and ordinary benchmark timing remain.
It does **not** define `NDEBUG` or remove safety assertions.

To restore instrumentation, create a separate file:

```json
{"disable_debug": false}
```

```sh
python3 build_native_target_checkpoint.py --output build/diagnostic \
  --build-config debug-build.json
```

The same setting reaches the model, target, DSpark, DFlash2, benchmark, and HTTP
host compilations. Independent build scripts accept the `NATIVE_BUILD_CONFIG`
environment variable. The build directory records `native_build_features.json`;
changing the JSON does not change an already compiled binary—rebuild it.
External C/Objective-C builders can pass `-DNATIVE_DISABLE_DEBUG=0`.

## Runtime policy config

Runtime settings are separate from `native_kernel_config.json`, which still
controls arithmetic/kernel choices. `native_runtime_config.json` supplies safe
defaults; `--runtime-config` loads a partial override of those defaults.
Explicit runtime config overrides the corresponding inherited SSD environment
and fixture switches. Without it, existing CLI/environment behavior is retained.
Unknown keys, wrong types, and unsupported combinations fail before model load.

| Option | Default | Meaning |
|---|---|---|
| `ssd_directory` | `""` | Empty disables SSD offload; otherwise an existing local directory |
| `ssd_policy` | `"sink_recent"` | `"sink_recent"`, `"actual_query_ranked"`, or `"stream_all"` |
| `ssd_prefetch` | `"none"` | `"none"`, `"window"`, or `"feature"` |
| `ssd_sink_tokens` | `32` | Sink budget |
| `ssd_recent_pages` | `128` | Recent budget; for ranked/stream policies, predictor top-page budget |
| `ssd_read_workers` | `4` | CPU read workers, 1–64 |
| `ssd_resident_recent` | `false` | Existing resident-recent ring policy |
| `ssd_retain_sink` | `false` | Existing retained-sink mode |
| `ssd_stream_chunk_pages` | `32` | Bounded streaming payload slab, 1–256 pages |
| `draft_background` | `false` | Persistent C drafter worker with a separate Metal queue |

`window` and `feature` need native DSpark or DFlash2. `window` is supported
only with sink/recent selection. Ranked/stream modes cannot combine with
resident-recent or retained-sink modes. Nonresident ranked/stream mode currently
requires a predictor budget of 1–16 pages; that is **not a limit on the total
number of pages consumed by `stream_all`**.

### Qualified-policy window preloading

Copy `native_runtime_prefetch_config.json`, replace the example directory, then:

```sh
python3 tools/benchmarks/bench_native_target_checkpoint.py --build-dir build/native --skip-build \
  --reference reference.json --preset 128 --width 8 \
  --dspark-checkpoint /path/to/Inkling-2-Mini-dspark \
  --runtime-config my-prefetch.json --output prefetch-report.json
```

For DFlash2, replace the drafter argument with:

```text
--dflash2-checkpoint /path/to/Inkling-2-Mini-DFlash2 --dflash2-backend metal-q4
```

Window loading preserves the sink/recent consumer. Do not combine runtime
policy selection with conflicting legacy SSD experiment CLI flags.

### Experimental full-history bounded streaming

Copy `native_runtime_stream_config.json` and replace its example directory:

```sh
python3 tools/benchmarks/bench_native_target_checkpoint.py --build-dir build/native --skip-build \
  --reference reference.json --preset 128 --width 8 \
  --dspark-checkpoint /path/to/Inkling-2-Mini-dspark \
  --runtime-config my-stream.json --output stream-report.json
```

`stream_all` consumes **every historical page**, using persistent bounded
payload/normalization slabs. Omission tolerance remains zero. There is no
certified score-based early stop in the model path yet. Set `ssd_prefetch` to
`"feature"` to test advisory draft-feature preload with the same actual-Q
consumer and correct demand fallback.

Both ranked modes use an explicitly synchronous split-command readiness
boundary. They are marked `production_throughput_valid: false`. This is not
MiniMax's GPU-driven NVMe transport or proof of asynchronous latency hiding.
Fixed top-k `actual_query_ranked` failed the lab's full-corpus quality gates;
do not substitute it for a qualified attention policy. The streaming
zero-omission path has separate qualification evidence and is not promoted
by this source backport. See the linked research records below for scope.

When the configured resident budget fits KV, SSD, feature, and stream setup
return before allocating their resources or starting readers. The imported
lab tests cover zero SSD slots/bytes/feature activity and exact outputs. This
is not a claim that loading the model, Metal, or Objective-C allocates nothing.

### HTTP serving

The standalone serial HTTP server accepts:

```sh
build/native/native-owned-http --checkpoint=/path/to/packed-checkpoint \
  --runtime-config=/path/to/my-serial-ssd-config.json
```

It supports sink/recent SSD configuration only. It rejects ranked/stream
policies, draft preload, and background drafting rather than silently ignoring
them. These speculative features currently belong to the native drafter
benchmark/API, not the serial HTTP backend.

## Imported implementation and evidence

- Async window staging, persistent advisory feature worker and bounded cache.
- Native static DFlash2 bindings and fixed C draft executor.
- Actual-Q layer/model/target readiness with drained transactional cancellation.
- Native adaptive bound planner and optional mean/radius index.
- Bounded Metal online-attention consumer, currently zero omission.
- Demand-only hit accounting, complete preload + demand + archive byte accounting,
  frozen-query replay, strict comparison and qualification tools.

Research records preserve the distinction between lab evidence and this public
build: [window/feature experiments](reports/ssd/SPECULATIVE_SSD_PREFETCH.md),
[streaming](reports/ssd/NATIVE_SSD_ADAPTIVE.md),
[fixed ranked quality failures](reports/ssd/NATIVE_SSD_RANKED_QUALITY_DIAGNOSIS.md),
[split ownership](reports/ssd/NATIVE_SSD_SPLIT_READINESS.md), and
[MiniMax comparison](reports/ssd/MFLASHKV_ENGINEERING_COMPARISON.md).
Paths under `~/kv-cache-validation` in those records are local lab artifacts,
not bundled datasets or public benchmark results.

### Backport verification

The public tree was built with `disable_debug=true` and `false`, including
the HTTP binary and streaming metallib. A 48-test native/configuration suite
passed, including 10,058 model split/rollback cases in **each** build mode,
10,200 layer split cases, and 56 completed-stream continuation/cancellation
cases. A further 12-test HTTP/config/fixture run passed (some config tests
overlap the first suite). Native async SSD archive/payload/lifetime tests passed.
The release binary rejected a profiling fixture before model/GPU creation.

On the development machine, libarchive is supplied with
`LIBARCHIVE_PREFIX=/opt/homebrew/anaconda3`; the portable Homebrew default was
not replaced with that machine-specific path.
Logs: `~/kv-cache-validation/public-ssd-backport-{release,debug}-build.log`,
`public-ssd-backport-tests.log`, and `public-ssd-backport-config-http-tests.log`.
These were CPU/mock/build checks, **not new public-build GPU quality or
throughput measurements**; the lab qualification GPU job was kept isolated.
