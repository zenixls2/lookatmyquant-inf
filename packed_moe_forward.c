#include "packed_moe_forward.h"
#include "moe_router_forward.h"
#include "native_norm_reference.h"
#include "native_gpu_lane.h"
#ifdef NATIVE_PACKED_EXPERT_METAL
#include "packed_expert_metal.h"
#endif

#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static packed_moe_status check_selected(const expert_side *side,
    size_t experts, const uint32_t *ids, size_t slots) {
    if (side->experts != experts || !side->fid || !side->loc || !side->groups ||
        (side->has_row_groups && (!side->row_groups ||
         experts > SIZE_MAX / 2 / side->groups)) ||
        (!side->has_row_groups && side->groups != 1))
        return PACKED_MOE_ERROR;
    for (size_t slot = 0; slot < slots; ++slot) {
        size_t eid = ids[slot];
        for (size_t group = 0; group < side->groups; ++group) {
            int32_t fid = side->has_row_groups ?
                side->row_groups[2 * (eid * side->groups + group)] : side->fid[eid];
            if (fid == 7) return PACKED_MOE_UNSUPPORTED_NVFP4;
            if (fid < 0 || fid > 7) return PACKED_MOE_ERROR;
        }
    }
    return PACKED_MOE_SUCCESS;
}

static packed_moe_status forward(const expert_init *experts,
    const expert_fallback_view *view, const moe_router_init *router,
    const float *hidden, size_t tokens, float gate_cap, float up_cap,
    float *output
#ifdef NATIVE_PACKED_EXPERT_METAL
    , const packed_expert_metal *metal
#endif
    ) {
    if (!experts || !view || !router || !hidden || !output || !tokens ||
        !isfinite(gate_cap) || gate_cap <= 0 || !isfinite(up_cap) || up_cap <= 0)
        return PACKED_MOE_ERROR;
    size_t h = router->hidden_size, i = router->intermediate_size, k = router->top_k;
    if (!h || !i || !k || tokens > SIZE_MAX / k)
        return PACKED_MOE_ERROR;
    size_t slots = tokens * k;
    if (slots > SIZE_MAX / sizeof(float) / h ||
        slots > SIZE_MAX / sizeof(float) / 2 / i ||
        slots > SIZE_MAX / sizeof(uint32_t))
        return PACKED_MOE_ERROR;

#if defined(__aarch64__)
    const char *mode = getenv("NATIVE_ARM_CPU_OPT");
    int arm = mode && !strcmp(mode,"1");
#endif
    uint32_t *ids = NATIVE_PROFILE_MALLOC(slots * sizeof(*ids));
    float *weights = NATIVE_PROFILE_MALLOC(slots * sizeof(*weights));
    float *gu = NULL, *act = NULL, *dn = NULL;
    packed_moe_status status = PACKED_MOE_ERROR;
    if (!ids || !weights || !moe_router_forward(router, hidden, tokens, ids, weights))
        goto done;
    status = check_selected(&experts->gu, router->experts, ids, slots);
    if (status != PACKED_MOE_SUCCESS) goto done;
    status = check_selected(&experts->dn, router->experts, ids, slots);
    if (status != PACKED_MOE_SUCCESS) goto done;
    status = PACKED_MOE_ERROR;
#ifdef NATIVE_PACKED_EXPERT_METAL
    int resident = packed_expert_metal_resident(metal, experts, router,
        hidden, ids, weights, tokens, gate_cap, up_cap, output);
    if (resident < 0) goto done;
    if (resident) {
        status = PACKED_MOE_SUCCESS;
        goto done;
    }
#endif
    gu = NATIVE_PROFILE_MALLOC(slots * 2 * i * sizeof(*gu));
    act = NATIVE_PROFILE_MALLOC(slots * i * sizeof(*act));
    dn = NATIVE_PROFILE_MALLOC(slots * h * sizeof(*dn));
    if (!gu || !act || !dn) goto done;
#ifdef NATIVE_PACKED_EXPERT_METAL
    int projected = packed_expert_metal_forward_scratch(metal, 0, experts, router,
        hidden, ids, tokens, gu, dn, slots*h);
    if (projected < 0) goto done;
    if (!projected)
#endif
    if (!packed_expert_gu_forward(experts, view, router, hidden, ids, tokens, gu)) goto done;
    for (size_t slot = 0; slot < slots; ++slot) {
        float *gate = gu + slot * 2 * i, *up = gate + i;
        float *activated = act + slot * i;
        /* Sigmoid uses the original gate, not the softcapped gate. */
        for (size_t j = 0; j < i; ++j) {
            float g = gate[j];
            float e = expf(-fabsf(g));
            activated[j] = g >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
        }
        if (!native_softcap(gate, i, gate_cap, gate) ||
            !native_softcap(up, i, up_cap, up)) goto done;
        size_t j = 0;
#if defined(__aarch64__)
        if (arm)
            for (; j+4 <= i; j += 4)
                vst1q_f32(activated+j,vmulq_f32(
                    vmulq_f32(vld1q_f32(gate+j),vld1q_f32(activated+j)),
                    vld1q_f32(up+j)));
#endif
        for (; j < i; ++j)
            activated[j] = gate[j] * activated[j] * up[j];
    }

#ifdef NATIVE_PACKED_EXPERT_METAL
    projected = packed_expert_metal_forward_scratch(metal, 1, experts, router,
        act, ids, tokens, dn, gu, slots*2*i);
    if (projected < 0) goto done;
    if (!projected)
#endif
    if (!packed_expert_dn_forward(experts, view, router, act, ids, tokens, dn))
        goto done;
    /* Stage reduction in the first slot of each token so failure is atomic. */
    for (size_t t = 0; t < tokens; ++t) {
        size_t j = 0;
#if defined(__aarch64__)
        if (arm) {
            for (; j+4 <= h; j += 4) {
                float32x4_t sum = vdupq_n_f32(0);
                for (size_t s = 0; s < k; ++s)
                    sum = vaddq_f32(sum,vmulq_n_f32(
                        vld1q_f32(dn+(t*k+s)*h+j),weights[t*k+s]));
                if (vminvq_u32(vcleq_f32(vabsq_f32(sum),vdupq_n_f32(FLT_MAX))) != UINT32_MAX)
                    goto done;
                vst1q_f32(dn+t*k*h+j,sum);
            }
        }
#endif
        for (; j < h; ++j) {
            float sum = 0;
            for (size_t s = 0; s < k; ++s)
                sum += dn[(t * k + s) * h + j] * weights[t * k + s];
            if (!isfinite(sum)) goto done;
            dn[t * k * h + j] = sum;
        }
    }
    for (size_t t = 0; t < tokens; ++t)
        for (size_t j = 0; j < h; ++j)
            output[t * h + j] = dn[t * k * h + j];
    status = PACKED_MOE_SUCCESS;
done:
    free(ids);
    free(weights);
    free(gu);
    free(act);
    free(dn);
    return status;
}

packed_moe_status packed_moe_forward(const expert_init *experts,
    const expert_fallback_view *view, const moe_router_init *router,
    const float *hidden, size_t tokens, float gate_cap, float up_cap, float *output) {
    return forward(experts, view, router, hidden, tokens, gate_cap, up_cap, output
#ifdef NATIVE_PACKED_EXPERT_METAL
        , NULL
#endif
        );
}

#ifdef NATIVE_PACKED_EXPERT_METAL
packed_moe_status packed_moe_forward_metal(const expert_init *experts,
    const expert_fallback_view *view, const moe_router_init *router,
    const float *hidden, size_t tokens, float gate_cap, float up_cap, float *output,
    const packed_expert_metal *metal) {
    return forward(experts, view, router, hidden, tokens, gate_cap, up_cap, output, metal);
}
#endif
