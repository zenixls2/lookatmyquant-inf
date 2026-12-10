#ifndef MOE_ROUTER_FORWARD_H
#define MOE_ROUTER_FORWARD_H

#include "moe_router_init.h"
#include <stdint.h>

/* CPU FP32 reference for PackedMoE fallback routing. hidden is contiguous
 * [tokens, router->hidden_size]; ids and weights are [tokens, router->top_k].
 * Bias affects selection only; weights use the original sigmoid scores,
 * normalized with 1e-20 and multiplied by route_scale. Results are ordered
 * by descending biased score, then ascending expert ID for ties (upstream
 * argpartition does not specify either order or tie resolution).
 *
 * Buffers must have the stated sizes and must not overlap each other or
 * router storage. Only router_w, router_bias and routing dimensions/scale
 * are used. Returns 1 on success, 0 for invalid metadata, nonfinite inputs
 * or intermediate logits, size overflow or allocation failure. On failure
 * both output buffers are unchanged. No MLX or checkpoint access occurs.
 */
int moe_router_forward(const moe_router_init *router, const float *hidden,
                       size_t tokens, uint32_t *ids, float *weights);

/* Optional diagnostic buffers [tokens,experts]; may be partial on failure. */
int moe_router_forward_trace(const moe_router_init *router, const float *hidden,
                             size_t tokens, uint32_t *ids, float *weights,
                             float *logits_trace, float *scores_trace, float *biased_trace);

#endif
