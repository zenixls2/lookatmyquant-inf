#ifndef PACKED_MOE_FORWARD_H
#define PACKED_MOE_FORWARD_H

#include "packed_expert_forward.h"

typedef enum {
    PACKED_MOE_ERROR = 0,
    PACKED_MOE_SUCCESS = 1,
    PACKED_MOE_UNSUPPORTED_NVFP4 = 2
} packed_moe_status;

/* CPU FP32 PackedMoE fallback, excluding decoder normalization/residuals.
 * Hidden and output are contiguous [tokens,H], non-overlapping. Caps must
 * be positive and finite. Sources are borrowed, alive and unchanged.
 * Selected NVFP4 on either side is explicitly unsupported; unselected
 * NVFP4 is allowed. Output is unchanged on any unsuccessful return.
 * Check the result against PACKED_MOE_SUCCESS, not merely nonzero. */
packed_moe_status packed_moe_forward(const expert_init *experts,
    const expert_fallback_view *view, const moe_router_init *router,
    const float *hidden, size_t tokens, float gate_cap, float up_cap,
    float *output);

#ifdef NATIVE_PACKED_EXPERT_METAL
#include "packed_expert_metal.h"
packed_moe_status packed_moe_forward_metal(const expert_init *experts,
    const expert_fallback_view *view, const moe_router_init *router,
    const float *hidden, size_t tokens, float gate_cap, float up_cap, float *output,
    const packed_expert_metal *metal);
#endif

#endif
