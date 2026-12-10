#ifndef NATIVE_CONV_METAL_H
#define NATIVE_CONV_METAL_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

static inline int native_conv_project_mode(const char *setting) {
    if (!setting) return 0;
    if (!strcmp(setting,"1")) return 1;
    if (!strcmp(setting,"2")) return 2;
    if (!strcmp(setting,"3")) return 3;
    return 0;
}

static inline unsigned native_conv_project_threads(int mode) {
    return mode==3 ? 256 : 32;
}

/* Token-major FP32 raw input history. Static weights are oldest-first;
 * dynamic weights are newest-first, with one additional tap per KV head.
 * heads=hidden=0 selects static convolution. */
typedef struct {
    uint32_t tokens, channels, kernel, capacity, old;
    uint32_t heads, hidden, residual;
    float scale;
    uint32_t ring_rows; /* zero selects linear history */
} native_conv_config;

enum native_conv_buffer {
    NC_INPUT, NC_HISTORY, NC_WEIGHT, NC_DYN_INPUT, NC_DYN_WEIGHT,
    NC_DYN_TAPS, NC_RESIDUAL, NC_OUTPUT, NC_BUFFER_COUNT
};

static inline int native_conv_sizes(native_conv_config *c, int commit,
                                     size_t bytes[NC_BUFFER_COUNT]) {
    if (!c || !bytes || (commit != 0 && commit != 1) ||
        !c->tokens || !c->channels || !c->kernel || !c->capacity ||
        c->old > c->capacity || c->tokens > UINT32_MAX-c->old ||
        (commit && c->tokens > c->capacity-c->old) ||
        c->residual > 1 || (!!c->heads != !!c->hidden) ||
        (c->heads && (c->channels%c->heads || c->residual)) ||
        c->tokens > UINT32_MAX/c->channels ||
        c->kernel > UINT32_MAX/c->channels ||
        c->capacity > UINT32_MAX/c->channels ||
        (c->ring_rows && (c->ring_rows>c->capacity ||
            (uint64_t)c->kernel-1+c->tokens>c->ring_rows))) return 0;
    bytes[NC_INPUT] = bytes[NC_OUTPUT] = (size_t)c->tokens*c->channels*4;
    bytes[NC_HISTORY] = (size_t)(c->ring_rows?c->ring_rows:c->capacity)*c->channels*4;
    bytes[NC_WEIGHT] = (size_t)c->kernel*c->channels*4;
    bytes[NC_DYN_INPUT] = bytes[NC_DYN_WEIGHT] = bytes[NC_DYN_TAPS] = 0;
    if (c->heads) {
        uint64_t rows = (uint64_t)c->heads*c->kernel;
        if (rows > UINT32_MAX/c->hidden || rows > UINT32_MAX/c->tokens ||
            c->tokens > UINT32_MAX/c->hidden) return 0;
        bytes[NC_DYN_INPUT] = (size_t)c->tokens*c->hidden*4;
        bytes[NC_DYN_WEIGHT] = (size_t)rows*c->hidden*4;
        bytes[NC_DYN_TAPS] = (size_t)rows*c->tokens*4;
    }
    bytes[NC_RESIDUAL] = c->residual ? bytes[NC_INPUT] : 0;
    c->scale = (float)(1.0/sqrt((c->heads ? 2.0 : 1.0)*c->kernel+1.0));
    return 1;
}

/* One transaction per physical convolution slot (K, V, post-attention,
 * post-MLP). A ring retains kernel-1 preceding rows plus an entire
 * speculative window, so rejected writes never overwrite live inputs.
 * Exclusive ownership is required until GPU completion. */
typedef struct {
    native_conv_config committed;
    uint32_t staged;
    int active;
} native_conv_transaction;

static inline int native_conv_group_begin(native_conv_transaction *slots,
                                           size_t count, uint32_t width) {
    if (!slots || !count || !width) return 0;
    for (size_t i=0; i<count; ++i) {
        native_conv_config c = slots[i].committed;
        size_t bytes[NC_BUFFER_COUNT];
        c.tokens = width;
        if (slots[i].active || c.old != slots[0].committed.old ||
            !native_conv_sizes(&c,1,bytes)) return 0;
    }
    for (size_t i=0; i<count; ++i) {
        slots[i].active = 1;
        slots[i].staged = 0;
    }
    return 1;
}

static inline int native_conv_visit(const native_conv_transaction *tx,
    uint32_t tokens, int commit, native_conv_config *view) {
    if (!tx || !view || !tx->active ||
        tx->committed.old > tx->committed.capacity ||
        tx->staged > tx->committed.capacity-tx->committed.old) return 0;
    native_conv_config c = tx->committed;
    size_t bytes[NC_BUFFER_COUNT];
    c.old += tx->staged;
    c.tokens = tokens;
    if (c.ring_rows && (uint64_t)c.kernel-1+tx->staged+tokens>c.ring_rows) return 0;
    if (!native_conv_sizes(&c,commit,bytes)) return 0;
    *view = c;
    return 1;
}

/* Call after successful encoding of the corresponding committing visit. */
static inline int native_conv_stage(native_conv_transaction *tx, uint32_t tokens) {
    native_conv_config c;
    if (!native_conv_visit(tx,tokens,1,&c)) return 0;
    tx->staged += tokens;
    return 1;
}

/* Publish only on successful GPU completion. Zero cancels even a
 * partially encoded group. Rejected rows are invisible in later visits. */
static inline int native_conv_group_finish(native_conv_transaction *slots,
                                            size_t count, uint32_t accepted) {
    if (!slots || !count) return 0;
    for (size_t i=0; i<count; ++i)
        if (!slots[i].active || accepted > slots[i].staged ||
            slots[i].committed.old != slots[0].committed.old ||
            slots[i].committed.old > slots[i].committed.capacity ||
            accepted > slots[i].committed.capacity-slots[i].committed.old)
            return 0;
    for (size_t i=0; i<count; ++i) {
        slots[i].committed.old += accepted;
        slots[i].staged = 0;
        slots[i].active = 0;
    }
    return 1;
}

static inline int native_conv_begin(native_conv_transaction *tx, uint32_t width) {
    return native_conv_group_begin(tx,1,width);
}

static inline int native_conv_finish(native_conv_transaction *tx, uint32_t accepted) {
    return native_conv_group_finish(tx,1,accepted);
}

#ifdef __OBJC__
#import <Metal/Metal.h>
/* Caller owns offset-zero buffers and pipelines. Unused slots may be nil.
 * Active buffers must be distinct. Serial encoder, no submission/readback.
 * Dynamic projection -> convolution -> optional raw-input append.
 * NATIVE_METAL_CONV_FUSED_APPEND=1 allows committing convolution to append
 * directly into the disjoint raw history suffix, without an append dispatch. */
int native_conv_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> convolution, id<MTLComputePipelineState> dynamic,
    id<MTLComputePipelineState> append, native_conv_config config, int commit,
    id<MTLBuffer> const buffers[NC_BUFFER_COUNT]);
/* Pass the matching dynamic pipeline: 1=strided SIMD, 2=chunk4 tree,
 * 3=split8 tree. Each group projects one tap; mode 3 uses 256 lanes. */
int native_conv_encode_with_simd(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> convolution, id<MTLComputePipelineState> dynamic,
    id<MTLComputePipelineState> append, native_conv_config config, int commit, int simd,
    id<MTLBuffer> const buffers[NC_BUFFER_COUNT]);
#endif
#endif
