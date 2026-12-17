# Engineering reports

These reports record specific experiments and their limitations. For current
usage, see [benchmarking and quality gates](../validation.md) and
[developer tools](../../tools/README.md). Run commands from the repository root.

## SSD attention and KV prefetch

- [Speculative prefetch](ssd/SPECULATIVE_SSD_PREFETCH.md) covers window and feature prefetch experiments.
- [Actual-query ranking](ssd/NATIVE_SSD_ACTUAL_QUERY_RANKED.md) describes asynchronous preload and its accounting.
- [Ranked quality diagnosis](ssd/NATIVE_SSD_RANKED_QUALITY_DIAGNOSIS.md) investigates accuracy failures.
- [Adaptive page selection](ssd/NATIVE_SSD_ADAPTIVE.md) covers bounded streaming attention.
- [Frozen-query replay](ssd/NATIVE_SSD_FROZEN_QUERY_REPLAY.md) isolates page selection from changes in the query.
- [Split readiness](ssd/NATIVE_SSD_SPLIT_READINESS.md) describes ownership across layer, model and target boundaries.
- [MFlashKV comparison](ssd/MFLASHKV_ENGINEERING_COMPARISON.md) compares storage and scheduling designs.

## Speculative decoding

- [DFlash2 static bindings](speculative-decoding/NATIVE_DFLASH2_STATIC_BINDINGS.md) describes the native Metal bindings.
- [Draft worker](speculative-decoding/NATIVE_DRAFT_WORKER.md) covers the single-slot executor.
