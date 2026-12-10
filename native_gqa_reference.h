#ifndef NATIVE_GQA_REFERENCE_H
#define NATIVE_GQA_REFERENCE_H

#include <stddef.h>
#include <stdint.h>

/* Batch-one FP32 fallback grouped-query attention. Shapes in C order:
 * q/output       [query_tokens, query_heads, head_dim]
 * k/v            [kv_heads, kv_stride, head_dim] (first kv_tokens live)
 * relative_logits[query_tokens, query_heads, rel_extent]
 * sink_logits    [query_tokens, query_heads]
 * query_positions[query_tokens], absolute nonnegative positions
 *
 * Key positions are kv_start + key index. window=0 is global causal;
 * otherwise only distances in [0, window) are allowed. Bias is zero
 * outside [0, rel_extent). The sink has a logit but no value vector.
 * Q/K/V, relative and sink logits must already be prepared by the caller.
 *
 * All values must be finite, with representable FP32 dot products, scores
 * and outputs. For FP16 cache views convert with tensor_f16_to_f32 first,
 * preserving the head stride (or packing live tokens per head).
 * No buffers may overlap. Returns 1 on success, 0 on invalid arguments
 * or allocation failure, before modifying output. No cache mutation.
 *
 * CPU opt-in: NATIVE_SHORT_GQA=1 shares K/V reads across pairs of query
 * heads for single-token decode with at most 128 live keys and an even
 * query/kv head ratio. Other shapes use the normal scalar path. Builds
 * with NATIVE_MLX_ATTENTION retain their existing GPU dispatch.
 */
int native_gqa_attention(const float *q, const float *k, const float *v,
    const float *relative_logits, const float *sink_logits,
    const int32_t *query_positions, size_t query_tokens, size_t query_heads,
    size_t kv_tokens, size_t kv_heads, size_t kv_stride, size_t head_dim,
    size_t rel_extent, int32_t kv_start, size_t window, float *output);

#endif
