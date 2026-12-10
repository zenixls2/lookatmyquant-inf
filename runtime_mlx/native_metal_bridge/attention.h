#ifndef NATIVE_MLX_ATTENTION_H
#define NATIVE_MLX_ATTENTION_H

#include <stddef.h>
#include <stdint.h>

/* A linked GPU build defaults to GPU; NATIVE_MLX_ATTENTION=0 selects CPU. */
int native_mlx_attention_enabled(void);
int native_mlx_attention_segment_enabled(void);

/* Internal GPU implementation of the validated native_gqa_attention inputs.
 * All arrays stay FP32 except integer positions. No cache ownership changes. */
int native_mlx_gqa_attention(const float *q, const float *k, const float *v,
    const float *relative_logits, const float *sink_logits,
    const int32_t *query_positions, size_t query_tokens, size_t query_heads,
    size_t kv_tokens, size_t kv_heads, size_t kv_stride, size_t head_dim,
    size_t rel_extent, int32_t kv_start, size_t window, float *output);


struct native_mlx_device_kv;

/* Resident post-convolution segment. Q is the unscaled projection; q_scale
 * is head-major and q_tau contains the reference log-scale factor per token
 * (one for local attention). Tail buffers are token-major and remain
 * caller-owned; prefix buffers are head-major. On success, normalized tails
 * and gated attention are written back. No cache mutation occurs here. */
int native_mlx_attention_segment(const float *q, const float *q_scale,
    const float *q_tau, float *k, float *v,
    const float *prefix_k, const float *prefix_v, size_t old,
    const float *relative, const float *rel_weight, const float *hidden,
    const float *sink_weight, const float *gate, const int32_t *positions,
    size_t tokens, size_t heads, size_t kv_heads, size_t dim, size_t rel_dim,
    size_t extent, size_t hidden_dim, int32_t start, size_t window,
    float clip, float eps, float *output);

/* As above, optionally borrowing a session-owned historical KV mirror. */
int native_mlx_attention_segment_cached(const float *q, const float *q_scale,
    const float *q_tau, float *k, float *v,
    const float *prefix_k, const float *prefix_v, size_t old,
    const float *relative, const float *rel_weight, const float *hidden,
    const float *sink_weight, const float *gate, const int32_t *positions,
    size_t tokens, size_t heads, size_t kv_heads, size_t dim, size_t rel_dim,
    size_t extent, size_t hidden_dim, int32_t start, size_t window,
    float clip, float eps, float *output, struct native_mlx_device_kv *cache);

/* Optional owned, flat FP32 gated attention graph instead of host output.
 * Caller destroys the handle; normalized KV tails still return on success. */
struct lamq_mlx_array;
int native_mlx_attention_segment_cached_array(const float *q, const float *q_scale,
    const float *q_tau, float *k, float *v,
    const float *prefix_k, const float *prefix_v, size_t old,
    const float *relative, const float *rel_weight, const float *hidden,
    const float *sink_weight, const float *gate, const int32_t *positions,
    size_t tokens, size_t heads, size_t kv_heads, size_t dim, size_t rel_dim,
    size_t extent, size_t hidden_dim, int32_t start, size_t window,
    float clip, float eps, float *output, struct native_mlx_device_kv *cache,
    struct lamq_mlx_array **resident_output);

/* Borrow flat or token-major FP32 Q and gate projection roots. Host Q/gate
 * are unused when the matching root is supplied. */
int native_mlx_attention_segment_projected(const float *q, const float *q_scale,
    const float *q_tau, float *k, float *v,
    const float *prefix_k, const float *prefix_v, size_t old,
    const float *relative, const float *rel_weight, const float *hidden,
    const float *sink_weight, const float *gate, const int32_t *positions,
    size_t tokens, size_t heads, size_t kv_heads, size_t dim, size_t rel_dim,
    size_t extent, size_t hidden_dim, int32_t start, size_t window,
    float clip, float eps, float *output, struct native_mlx_device_kv *cache,
    struct lamq_mlx_array **resident_output,
    const struct lamq_mlx_array *q_root, const struct lamq_mlx_array *gate_root);

/* Borrow a raw projection and produce an owned convolution root. Optional
 * next_history receives only the last kernel-1 raw rows, on success. */
int native_mlx_short_conv_root(const struct lamq_mlx_array *input, const float *weights,
    const float *history, size_t tokens, size_t channels, size_t kernel,
    float *next_history, struct lamq_mlx_array **result);

/* Also borrow already-convolved K and V roots; host tails are output only
 * when a corresponding root is supplied. */
int native_mlx_attention_segment_convolved(const float *q, const float *q_scale,
    const float *q_tau, float *k, float *v,
    const float *prefix_k, const float *prefix_v, size_t old,
    const float *relative, const float *rel_weight, const float *hidden,
    const float *sink_weight, const float *gate, const int32_t *positions,
    size_t tokens, size_t heads, size_t kv_heads, size_t dim, size_t rel_dim,
    size_t extent, size_t hidden_dim, int32_t start, size_t window,
    float clip, float eps, float *output, struct native_mlx_device_kv *cache,
    struct lamq_mlx_array **resident_output,
    const struct lamq_mlx_array *q_root, const struct lamq_mlx_array *gate_root,
    const struct lamq_mlx_array *k_root, const struct lamq_mlx_array *v_root);

#endif
