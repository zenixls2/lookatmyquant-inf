#ifndef PACKED_EXPERT_METAL_H
#define PACKED_EXPERT_METAL_H
#include "packed_expert_forward.h"

/* Model-owned native Metal packed projection snapshot. No MLX lazy cache.
 * Source arrays are borrowed during creation; GPU storage is independently
 * owned. NULL binding or unsupported shape/format permits CPU fallback.
 * A dispatched command failure must be propagated, never retried on CPU. */
typedef struct packed_expert_metal packed_expert_metal;
int packed_expert_metal_create(packed_expert_metal **out, const expert_init *experts,
    const expert_fallback_view *view, const moe_router_init *router);
void packed_expert_metal_free(packed_expert_metal *binding);
/* 1 success; 0 unsupported before dispatch; -1 execution failure. */
int packed_expert_metal_forward(const packed_expert_metal *binding, int down,
    const expert_init *experts, const moe_router_init *router, const float *x,
    const uint32_t *ids, size_t tokens, float *output);
/* Optional caller-owned rotation scratch, disjoint from input and output. */
int packed_expert_metal_forward_scratch(const packed_expert_metal *binding, int down,
    const expert_init *experts, const moe_router_init *router, const float *x,
    const uint32_t *ids, size_t tokens, float *output, float *scratch, size_t capacity);
/* Optional resident single-token MoE, with the same return convention. */
int packed_expert_metal_resident(const packed_expert_metal *binding,
    const expert_init *experts, const moe_router_init *router, const float *hidden,
    const uint32_t *ids, const float *weights, size_t tokens,
    float gate_cap, float up_cap, float *output);
#endif
