#ifndef PACKED_EXPERT_FORWARD_H
#define PACKED_EXPERT_FORWARD_H

#include "expert_init.h"
#include "moe_router_init.h"

/* CPU FP32 PackedMoE fallback projections, contiguous non-overlapping buffers.
 * GU: hidden [tokens,H], ids [tokens,top_k], output [tokens,top_k,2*I].
 * DN: activated [tokens,top_k,I], same ids, output [tokens,top_k,H].
 * GU row order is gate then up; activation and weighted reduction are separate.
 * Each slot uses the selected expert's whole-expert or row-group mapping.
 * Supports all seven trellis formats, including mixed formats. Selected NVFP4
 * experts/groups are unsupported and return 0; unselected NVFP4 is allowed.
 * Only temporary rotated input, one decoded row and small LUTs are allocated.
 * Returns 1 on success, 0 on invalid layout or allocation failure. Output may
 * be partially written on failure. Sources must remain alive and unchanged. */
int packed_expert_gu_forward(const expert_init *experts, const expert_fallback_view *view,
                             const moe_router_init *router, const float *hidden,
                             const uint32_t *ids, size_t tokens, float *output);
int packed_expert_dn_forward(const expert_init *experts, const expert_fallback_view *view,
                             const moe_router_init *router, const float *activated,
                             const uint32_t *ids, size_t tokens, float *output);
#endif
