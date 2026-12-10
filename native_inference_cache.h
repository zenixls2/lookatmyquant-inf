#ifndef NATIVE_INFERENCE_CACHE_H
#define NATIVE_INFERENCE_CACHE_H

#include "kv_slab.h"
#include <stdint.h>

/* CPU sliding slab, with a bounded per-call chunk size. Like kv_slab,
 * owning structs are zero-initialized, non-copyable and single-threaded.
 * Sources and outputs must not alias owned storage or one another. */
typedef struct {
    unsigned char *data, *transient;
    size_t heads, head_dim, window, max_chunk;
    size_t start, len, capacity;
    kv_storage storage;
} sliding_kv;

typedef struct {
    const unsigned char *data;
    size_t start, len, capacity;
} sliding_kv_view;

kv_slab_status sliding_kv_init(sliding_kv *slot, size_t heads, size_t head_dim,
                              size_t window, size_t max_chunk);
/* Opt-in storage; sliding_kv_init defaults to FP16. */
kv_slab_status sliding_kv_init_storage(sliding_kv *slot, size_t heads, size_t head_dim,
                                      size_t window, size_t max_chunk, kv_storage storage);
/* Packed [2, heads, tokens, packed row] in the configured format. The returned attention view
 * retains the old window and entire new chunk when compaction is needed.
 * Transient writes leave committed bytes and metadata intact. Views expire
 * on the next successful append, trim, reset or free. Failure changes neither
 * the slot nor the output view. */
kv_slab_status sliding_kv_append(sliding_kv *slot, const void *src,
                                size_t src_bytes, size_t tokens, int commit,
                                sliding_kv_view *view);
kv_slab_status sliding_kv_trim(sliding_kv *slot);
void sliding_kv_reset(sliding_kv *slot);
void sliding_kv_free(sliding_kv *slot);

/* CPU float32 [batch, time, channels] causal convolution history. The
 * returned full context consists of kernel-1 prior rows (initially zero)
 * followed by the entire chunk. No history is retained for kernel size 1. */
typedef struct {
    unsigned char *history, *full;
    size_t batch, channels, kernel, max_chunk;
} conv_history;

typedef struct {
    const unsigned char *data;
    size_t tokens;
} conv_history_view;

kv_slab_status conv_history_init(conv_history *slot, size_t batch,
                                size_t channels, size_t kernel, size_t max_chunk);
/* Same ownership/aliasing/failure contract as sliding_kv_append. */
kv_slab_status conv_history_append(conv_history *slot, const void *src,
                                  size_t src_bytes, size_t tokens, int commit,
                                  conv_history_view *view);
void conv_history_reset(conv_history *slot);
void conv_history_free(conv_history *slot);

/* Request owns independent physical-layer/loop-pass slots. Four conv
 * histories always belong to the visit's own slot. Global loop KV may be
 * redirected to the last pass, with transient writes from earlier passes. */
typedef struct {
    kv_slab global;
    sliding_kv sliding;
    conv_history conv[4];
} inference_cache_slot;

typedef struct {
    inference_cache_slot *slots;
    size_t layers, loop_start, loop_end, loop_passes, slot_count;
    int shared_loop_kv;
    /* Unique append-only lineage, changed on rollback/reset/clone. Zero disables reuse.
     * Configured slots must only append/trim until the next request reset; do not
     * independently reset or replace a slot when using a trusted mirror. */
    uint64_t lineage;
} inference_cache;

typedef struct {
    size_t conv_slot, kv_slot;
    int kv_commit;
} inference_cache_mapping;

kv_slab_status inference_cache_init(inference_cache *cache, size_t layers,
                                    size_t loop_start, size_t loop_end,
                                    size_t loop_passes, int shared_loop_kv);
/* pass=0 for layers outside the loop. Slots are initialized by the caller
 * with the relevant primitive init; request reset releases their contents
 * (including configuration), retaining only the slot mapping. */
kv_slab_status inference_cache_map(const inference_cache *cache, size_t layer,
                                   size_t pass, int is_sliding,
                                   inference_cache_mapping *mapping);
void inference_cache_reset(inference_cache *cache);
void inference_cache_free(inference_cache *cache);

/* Deep copy committed history, preserving capacity and mapping, discarding
 * scratch views. Limit covers allocated cache payload and slot metadata.
 * Failure preserves dst and bytes; both caches must be externally serialized. */
int inference_cache_clone(inference_cache *dst, const inference_cache *src,
    size_t limit, size_t *bytes);

/* Undo record for at most one ordinary single-token decoder forward.
 * Global KV tails are discarded by length; convolution history and sliding
 * slabs that will compact or grow retain their prior contents. Scratch views expire.
 * Begin failure preserves the cache. End either commits or rolls back. */
typedef struct inference_cache_undo inference_cache_undo;
inference_cache_undo *inference_cache_undo_begin(const inference_cache *cache);
/* Undo one forward of exactly tokens (or a failed partial forward).
 * Limit bounds undo metadata and copied history, independent of global
 * prefix length. Global capacity may grow, but committed rows are restored.
 * Scratch views expire. The cache must not be reset, trimmed or otherwise
 * changed outside the forward while the undo record exists. */
inference_cache_undo *inference_cache_undo_begin_chunk(
    const inference_cache *cache, size_t tokens, size_t limit);
void inference_cache_undo_end(inference_cache *cache, inference_cache_undo *undo,
                             int commit);
/* Optional reusable bounded single-forward scratch. Begin consumes *scratch
 * on failure (leaves NULL), otherwise refreshes it for the requested forward.
 * Finish restores or commits while retaining reusable allocations. Destroy
 * idle scratch with inference_cache_undo_end(NULL, scratch, 1). */
int inference_cache_undo_refresh(const inference_cache *cache,
    inference_cache_undo **scratch, size_t limit);
void inference_cache_undo_finish(inference_cache *cache,
    inference_cache_undo *scratch, int commit);

#endif
