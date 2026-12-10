#ifndef NATIVE_ATTENTION_FORWARD_H
#define NATIVE_ATTENTION_FORWARD_H

#include "attention_init.h"
#include "conv_init.h"
#include "decoder_init.h"
#include "linear_init.h"
#include "message_gate_init.h"
#include "native_inference_cache.h"
#include "native_model_schedule.h"
#include <stdint.h>

typedef struct {
    size_t hidden, heads, kv_heads, head_dim, d_rel, rel_extent, window;
    float eps, qk_clip, rel_clip, log_alpha;
    int32_t log_floor;
} native_attention_config;

/* Prepared FP32 fallback attention, batch one, ordinary contiguous positions.
 * q/k/v_hidden are [tokens, hidden] after optional BlockAttnRes, before
 * message gating and input norm. For sliding layers pass the same hidden
 * pointer three times. Optional messages are three [tokens,hidden] arrays,
 * all present or all absent. The caller supplies matching initialized weights.
 *
 * Prefix K/V are caller-owned FP32 [kv_heads, prefix_tokens, head_dim],
 * chronological and ending immediately before position0; NULL when empty.
 * Sliding prefix is at most window tokens. New K/V are returned in the
 * same head-major layout [kv_heads,tokens,head_dim] for the caller to append
 * (and trim to window on sliding). This avoids FP16 rounding versus upstream
 * non-fast cache. Caller controls KV commit, including shared loop KV.
 * K/V convolution histories are independent of KV prefix and advance only
 * when commit_conv=1. Both histories must already be configured for batch=1.
 * Output [tokens,hidden] is after O projection, before post-attention conv
 * and residual. No tree masks, post-attention residual or MLP assembly.
 * Inputs/outputs must not overlap (except hidden/message inputs may alias).
 * Finite inputs, weights and representable FP32 intermediates required.
 * Returns 1 on success; 0 leaves outputs and committed histories unchanged.
 */
int native_attention_forward(const native_attention_config *cfg,
    const decoder_linears *linears, const attention_steering *steering,
    const initialized_conv_layer *conv, const message_gate_state *gates,
    const float *const hidden[3], const float *const messages[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t prefix_tokens,
    conv_history *k_history, conv_history *v_history, int commit_conv,
    float *new_k, float *new_v, float *output);
/* Identical KV, history and output contract, but qkv already contains
 * separately message-gated and RMS-normalized inputs (e.g. from the packed
 * decoder callback). No input norm weights or message gates are read. */
int native_attention_forward_normalized(const native_attention_config *cfg,
    const decoder_linears *linears, const attention_steering *steering,
    const initialized_conv_layer *conv, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t prefix_tokens,
    conv_history *k_history, conv_history *v_history, int commit_conv,
    float *new_k, float *new_v, float *output);
struct lamq_packed_linear_gpu;
struct native_mlx_device_kv;
#ifdef NATIVE_MLX_LINEAR
int native_attention_forward_normalized_gpu(const native_attention_config *cfg,
    const decoder_linears *linears, const attention_steering *steering,
    const initialized_conv_layer *conv, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t prefix_tokens,
    conv_history *k_history, conv_history *v_history, int commit_conv,
    float *new_k, float *new_v, float *output,
    const struct lamq_packed_linear_gpu *gpu);
#endif
#ifdef NATIVE_MLX_ATTENTION
/* Both prefix pointers may be NULL for nonempty history only after successful
 * synchronization of the exact current session/physical-slot lineage. */
int native_attention_forward_normalized_cached(const native_attention_config *cfg,
    const decoder_linears *linears, const attention_steering *steering,
    const initialized_conv_layer *conv, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t prefix_tokens,
    conv_history *k_history, conv_history *v_history, int commit_conv,
    float *new_k, float *new_v, float *output,
    const struct lamq_packed_linear_gpu *gpu, struct native_mlx_device_kv *device_kv);
#if defined(NATIVE_MLX_LINEAR) && !defined(NATIVE_RMS_PAIRWISE)
int native_attention_forward_cohort_cached(const native_attention_config *cfg,
    const decoder_linears *linears, const attention_steering *steering,
    const initialized_conv_layer *conv, const decoder_norms *norms, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t prefix_tokens,
    conv_history *k_history, conv_history *v_history, int commit_conv,
    float *new_k, float *new_v, float *output,
    const struct lamq_packed_linear_gpu *gpu, struct native_mlx_device_kv *device_kv,
    native_model_root_stage root_stage);
/* Post-message, pre-normalization inputs, with decoder-owned RMS weights. */
int native_attention_forward_input_rms_cached(const native_attention_config *cfg,
    const decoder_linears *linears, const attention_steering *steering,
    const initialized_conv_layer *conv, const decoder_norms *norms, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t prefix_tokens,
    conv_history *k_history, conv_history *v_history, int commit_conv,
    float *new_k, float *new_v, float *output,
    const struct lamq_packed_linear_gpu *gpu, struct native_mlx_device_kv *device_kv);
#endif
#endif
#endif
