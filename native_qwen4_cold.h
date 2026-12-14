#ifndef NATIVE_QWEN4_COLD_H
#define NATIVE_QWEN4_COLD_H
#include <stddef.h>
#include <stdint.h>

/* Immutable, already-open archive descriptors. The store duplicates each fd;
 * the caller may close originals after create. keys are indices into records.
 * Payloads remain packed and byte-exact; no CPU weight decompression occurs. */
typedef struct {
    uint32_t file;
    uint64_t offset;
    size_t bytes;
} native_qwen4_cold_record;
typedef struct native_qwen4_cold native_qwen4_cold;
typedef struct {
    const void *data;
    size_t bytes;
} native_qwen4_cold_view;
typedef struct {
    uint64_t hits, misses, read_bytes;
    size_t slab_bytes, slot_bytes, slots;
} native_qwen4_cold_stats;

/* Single-owner API with a persistent parallel pread pool (1..32 workers).
 * Budget bounds the packed payload slab, not index/thread bookkeeping.
 * Every slot is page-aligned and holds the largest archive record.
 * No model file is modified. NULL on failure with errno set. */
native_qwen4_cold *native_qwen4_cold_create(const int *fds, size_t files,
    const native_qwen4_cold_record *records, size_t count,
    size_t budget_bytes, unsigned workers);
/* Same cache, but read directly into caller-owned storage (for example a
 * persistent shared Metal buffer). Storage must be 4096-byte aligned and live
 * through destroy. No payload slab is allocated/freed by this variant. */
native_qwen4_cold *native_qwen4_cold_create_inplace(const int *fds, size_t files,
    const native_qwen4_cold_record *records, size_t count,
    void *storage, size_t storage_bytes, unsigned workers);
void native_qwen4_cold_destroy(native_qwen4_cold *store);

/* Submit returns after scheduling, permitting independent GPU work to overlap.
 * One outstanding batch; wait must precede another submit.
 * Duplicate keys share a slot. An oversized unique batch fails with ENOSPC.
 * After successful wait, views are ordered like submitted keys and valid until
 * next submit/destroy. Complete GPU readers before either operation.
 * On wait failure no views are published; failed reads are never cached.
 * API calls return 1 on success, otherwise 0 and errno. */
int native_qwen4_cold_submit(native_qwen4_cold *store,
    const uint32_t *keys, size_t count);
int native_qwen4_cold_wait(native_qwen4_cold *store,
    native_qwen4_cold_view *views, size_t count);
int native_qwen4_cold_get_stats(native_qwen4_cold *store,
    native_qwen4_cold_stats *stats);
#endif
