#ifndef NATIVE_KV_METAL_H
#define NATIVE_KV_METAL_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>

/* Head-major FP16 prefix, token-major FP16 tail. Chronological prefix
 * starts at physical origin; absolute tail position is position0. */
typedef struct {
    uint32_t tokens, heads, kv_heads, dim;
    uint32_t capacity, origin, old, position0;
    uint32_t window, rel_extent, rel_dim;
    float scale;
    uint32_t align_rows;
} native_kv_config;

/* Exclusive append-only transaction on a decoder-owned cache slab.
 * Rejected rows remain physically present but cannot enter a live prefix.
 * The owner must not evict, relocate, or reuse the slab while in flight. */
typedef struct {
    native_kv_config committed;
    uint32_t staged;
    int active;
} native_kv_transaction;

static inline int native_kv_begin(native_kv_transaction *tx) {
    if (!tx || tx->active || tx->committed.old > tx->committed.capacity ||
        tx->committed.position0 > INT32_MAX) return 0;
    tx->staged = 0;
    tx->active = 1;
    return 1;
}

/* Counts are bytes, in buffer-index order. 0 relative dimensions disable bias. */
static inline int native_kv_sizes(native_kv_config *c, int commit, size_t bytes[9]) {
    if (!c || !bytes || !c->tokens || !c->heads || !c->kv_heads ||
        c->heads % c->kv_heads || (c->dim != 64 && c->dim != 128) ||
        !c->capacity || c->origin >= c->capacity || c->old > c->capacity ||
        c->old > c->position0 || c->position0 > INT32_MAX ||
        c->tokens - 1 > INT32_MAX - c->position0 ||
        c->window > INT32_MAX || (!!c->rel_extent != !!c->rel_dim) ||
        (commit && c->tokens > c->capacity - c->old)) return 0;
    uint64_t rows = (uint64_t)c->tokens*c->heads;
    uint64_t cache = (uint64_t)c->capacity*c->kv_heads;
    uint64_t tail = (uint64_t)c->tokens*c->kv_heads;
    /* All shader indices are uint. Bound before multiplying further. */
    if (rows > UINT32_MAX/c->dim || cache > UINT32_MAX/c->dim ||
        tail > UINT32_MAX/c->dim ||
        (c->rel_dim && (rows > UINT32_MAX/c->rel_dim ||
        c->rel_extent > UINT32_MAX/c->rel_dim))) return 0;
    bytes[0] = rows*c->dim*4;
    bytes[1] = bytes[2] = cache*c->dim*2;
    bytes[3] = bytes[4] = tail*c->dim*2;
    bytes[5] = rows*4;
    bytes[6] = c->rel_dim ? rows*c->rel_dim*4 : 4;
    bytes[7] = c->rel_dim ? (uint64_t)c->rel_extent*c->rel_dim*4 : 4;
    bytes[8] = bytes[0];
    c->scale = (float)(1.0/sqrt((double)c->dim));
    return 1;
}

/* A read-only sliding view drops the prefix outside every current query's
 * window. Append must still use the original transaction's physical view. */
static inline native_kv_config native_kv_compact_view(native_kv_config c) {
    if (c.window && c.old>=c.window) {
        uint32_t drop=c.old-(c.window-1);
        uint32_t remaining=c.capacity-c.origin;
        c.origin=drop<remaining?c.origin+drop:drop-remaining;
        c.old-=drop;
    }
    return c;
}

static inline uint32_t native_kv_ordered_splits(native_kv_config c) {
    c=native_kv_compact_view(c);
    if (c.align_rows && c.window && c.window<=64) return 0;
    return (uint64_t)c.old+c.tokens>64 ? 4 : 0;
}

static inline int native_kv_ordered_has_compact_rows(native_kv_config c) {
    c=native_kv_compact_view(c);
    return c.old<64 || (c.window && c.window<=64);
}

/* The matched graph geometry uses three query heads per KV load. */
static inline uint32_t native_kv_ordered_partition(native_kv_config c) {
    return c.kv_heads && c.heads/c.kv_heads==3 ? 3 : 1;
}

static inline size_t native_kv_ordered_bytes(native_kv_config c) {
    size_t bytes[9];
    if (!native_kv_sizes(&c,0,bytes)) return 0;
    uint64_t count=(uint64_t)c.tokens*c.heads*(c.dim+2)*4;
    return count<=UINT32_MAX && count<=SIZE_MAX/sizeof(float) ?
        (size_t)count*sizeof(float) : 0;
}

/* Obtain the next visit's view. Noncommitting loop visits do not advance it.
 * Call native_kv_stage only after successfully encoding the matching append. */
static inline int native_kv_visit(const native_kv_transaction *tx,
    uint32_t tokens, int commit, native_kv_config *view) {
    if (!tx || !tx->active || !view ||
        tx->staged > tx->committed.capacity - tx->committed.old ||
        tx->staged > INT32_MAX - tx->committed.position0) return 0;
    native_kv_config next = tx->committed;
    next.old += tx->staged;
    next.position0 += tx->staged;
    next.tokens = tokens;
    size_t bytes[9];
    if (!native_kv_sizes(&next, commit, bytes)) return 0;
    *view = next;
    return 1;
}

static inline int native_kv_stage(native_kv_transaction *tx, uint32_t tokens) {
    native_kv_config view;
    if (!native_kv_visit(tx, tokens, 1, &view) ||
        tokens > INT32_MAX - view.position0) return 0;
    tx->staged += tokens;
    return 1;
}

/* Publish only after all encoded work has completed successfully.
 * Passing zero discards the speculative suffix, including on GPU failure. */
static inline int native_kv_finish(native_kv_transaction *tx, uint32_t accepted) {
    if (!tx || !tx->active || accepted > tx->staged) return 0;
    tx->committed.old += accepted;
    tx->committed.position0 += accepted;
    tx->staged = 0;
    tx->active = 0;
    return 1;
}

/* A decoder owns one transaction per physical cache slot, not per
 * recurrent visit. Preflight every slot before mutating any metadata.
 * The decoder must hold exclusive ownership through GPU completion. */
static inline int native_kv_group_begin(native_kv_transaction *slots,
    size_t count, uint32_t width) {
    if (!slots || !count || !width) return 0;
    uint32_t position = slots[0].committed.position0;
    for (size_t i = 0; i < count; ++i) {
        native_kv_transaction *slot = &slots[i];
        native_kv_config view = slot->committed;
        size_t bytes[9];
        view.tokens = width;
        if (slot->active || view.position0 != position ||
            !native_kv_sizes(&view, 1, bytes) ||
            width > INT32_MAX - view.position0) return 0;
    }
    for (size_t i = 0; i < count; ++i) native_kv_begin(&slots[i]);
    return 1;
}

/* Publish the same accepted prefix in every physical slot. A zero
 * prefix can cancel even a partially encoded decoder region. */
static inline int native_kv_group_finish(native_kv_transaction *slots,
    size_t count, uint32_t accepted) {
    if (!slots || !count) return 0;
    uint32_t position = slots[0].committed.position0;
    for (size_t i = 0; i < count; ++i) {
        if (!slots[i].active || slots[i].committed.position0 != position ||
            accepted > slots[i].staged) return 0;
    }
    for (size_t i = 0; i < count; ++i) native_kv_finish(&slots[i], accepted);
    return 1;
}

/* Experimental global-only tier geometry. Cold bytes are written alongside
 * each staged FP16 row; visibility is derived solely from committed length.
 * The ring retains every potentially live hot row even after cancellation. */
typedef struct {
    uint32_t recent, hot_capacity, cold_capacity, cold_len;
} native_kv_tiers;

static inline int native_kv_tiers_init(native_kv_config c, uint32_t recent,
    native_kv_tiers *tiers) {
    size_t bytes[9];
    if (!tiers || !recent || recent%256 || c.window || c.origin ||
        c.old || c.position0 || !native_kv_sizes(&c,1,bytes)) return 0;
    uint64_t hot=(uint64_t)recent+255+c.tokens;
    uint32_t cold=c.capacity>recent?(c.capacity-recent)/256*256:0;
    *tiers=(native_kv_tiers){recent, hot<c.capacity?(uint32_t)hot:c.capacity,
        cold?cold:1, 0};
    return 1;
}

static inline int native_kv_tiers_visit(native_kv_tiers *tiers,
    native_kv_config view, uint32_t committed) {
    if (!tiers || !tiers->recent || tiers->recent%256 || !tiers->hot_capacity ||
        !tiers->cold_capacity || view.window || view.origin || view.old!=view.position0 ||
        committed>view.old || view.old>view.capacity || view.tokens>view.capacity-view.old ||
        tiers->hot_capacity>view.capacity || tiers->cold_capacity>view.capacity) return 0;
    uint32_t cold=committed>tiers->recent?(committed-tiers->recent)/256*256:0;
    if (cold>tiers->cold_capacity || (uint64_t)view.old-cold+view.tokens>tiers->hot_capacity) return 0;
    tiers->cold_len=cold;
    return 1;
}

#ifdef __OBJC__
#import <Metal/Metal.h>
/* Caller compiles the shader into two pipelines. Encode attention, then
 * optional append, on one ordinary serial compute encoder. All nine
 * buffers must be distinct, at offset zero. No allocation or readback. */
int native_kv_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> attention, id<MTLComputePipelineState> append,
    native_kv_config config, int commit, id<MTLBuffer> const buffers[9]);
int native_kv_encode_ordered(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> compact, id<MTLComputePipelineState> partial, id<MTLComputePipelineState> reduce,
    id<MTLComputePipelineState> append, native_kv_config config, int commit,
    id<MTLBuffer> const buffers[9], id<MTLBuffer> scratch);
int native_kv_encode_tiered(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> attention, id<MTLComputePipelineState> append,
    native_kv_config config, native_kv_tiers tiers, int commit,
    id<MTLBuffer> const buffers[9], id<MTLBuffer> const cold[2]);
int native_kv_encode_tiered_ordered(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> attention, id<MTLComputePipelineState> append,
    id<MTLComputePipelineState> partial, id<MTLComputePipelineState> reduce,
    native_kv_config config, native_kv_tiers tiers, int commit,
    id<MTLBuffer> const buffers[9], id<MTLBuffer> const cold[2], id<MTLBuffer> scratch);
#endif
#endif
