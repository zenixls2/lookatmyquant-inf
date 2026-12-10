#ifndef NATIVE_ATTENTION_PREP_METAL_H
#define NATIVE_ATTENTION_PREP_METAL_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>

typedef struct {
    uint32_t tokens, heads, kv_heads, dim, rel_dim, hidden;
    uint32_t position0, log_floor; /* zero floor disables log scaling (sliding) */
    float qk_clip, rel_clip, eps, log_alpha;
} native_attention_prep_config;

/* Input projections Q, convolved K/V, REL, normalized Q input,
 * Q/REL scale, sink weights; output Q, half K/V, REL, sinks.
 * Outputs map directly to native_kv_encode slots 0,3,4,6,5. */
enum native_attention_prep_buffer {
    NAP_Q, NAP_K, NAP_V, NAP_REL, NAP_INPUT, NAP_Q_SCALE, NAP_REL_SCALE,
    NAP_SINK_WEIGHT, NAP_OUT_Q, NAP_OUT_K, NAP_OUT_V, NAP_OUT_REL,
    NAP_OUT_SINK, NAP_BUFFER_COUNT
};

static inline int native_attention_prep_sizes(native_attention_prep_config c,
    size_t bytes[NAP_BUFFER_COUNT]) {
    if (!bytes || !c.tokens || !c.heads || !c.kv_heads || c.heads%c.kv_heads ||
        (c.dim!=64 && c.dim!=128) || !c.rel_dim || !c.hidden ||
        c.rel_dim>UINT32_MAX-31 || c.hidden>UINT32_MAX-31 ||
        c.position0>INT32_MAX || c.tokens-1>INT32_MAX-c.position0 ||
        c.log_floor>INT32_MAX || !isfinite(c.log_alpha) ||
        !isfinite(c.qk_clip) || c.qk_clip<0 || !isfinite(c.rel_clip) || c.rel_clip<0 ||
        !isfinite(c.eps) || c.eps<=0) return 0;
    uint64_t rows=(uint64_t)c.tokens*c.heads, kv=(uint64_t)c.tokens*c.kv_heads;
    if (rows>UINT32_MAX/c.dim || rows>UINT32_MAX/c.rel_dim ||
        kv>UINT32_MAX/c.dim || c.tokens>UINT32_MAX/c.hidden ||
        c.heads>UINT32_MAX/c.hidden) return 0;
    bytes[NAP_Q]=bytes[NAP_OUT_Q]=rows*c.dim*4;
    bytes[NAP_K]=bytes[NAP_V]=kv*c.dim*4;
    bytes[NAP_OUT_K]=bytes[NAP_OUT_V]=kv*c.dim*2;
    bytes[NAP_REL]=bytes[NAP_OUT_REL]=rows*c.rel_dim*4;
    bytes[NAP_INPUT]=(uint64_t)c.tokens*c.hidden*4;
    bytes[NAP_Q_SCALE]=(uint64_t)c.heads*c.dim*4;
    bytes[NAP_REL_SCALE]=(uint64_t)c.heads*c.rel_dim*4;
    bytes[NAP_SINK_WEIGHT]=(uint64_t)c.heads*c.hidden*4;
    bytes[NAP_OUT_SINK]=rows*4;
    return 1;
}

#ifdef __OBJC__
#import <Metal/Metal.h>
/* Caller owns pipelines and all distinct offset-zero buffers. Encode on an
 * ordinary serial compute encoder; inputs are already projected/convolved.
 * No allocation, submission or readback. Returns zero before encoding on error.
 * NATIVE_METAL_ATTENTION_PREP_REGISTER_CACHE=1 caches per-lane fragments
 * across clip/normalization and output for widths up to 128. */
int native_attention_prep_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_attention_prep_config config,
    id<MTLBuffer> const buffers[NAP_BUFFER_COUNT]);
/* FP32 gate logits and attention output -> FP32 input of output projection. */
int native_attention_gate_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, uint32_t count,
    id<MTLBuffer> attention, id<MTLBuffer> gate, id<MTLBuffer> output);
#endif
#endif
