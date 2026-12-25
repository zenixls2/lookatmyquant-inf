#ifndef NATIVE_QWEN4_SWIGLU_H
#define NATIVE_QWEN4_SWIGLU_H
#include <stddef.h>
#include "native_qwen4_route_layout.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_swiglu native_qwen4_swiglu;
native_qwen4_swiglu *native_qwen4_swiglu_create(void *device, const char *source,
    char *error, size_t error_bytes);
void native_qwen4_swiglu_destroy(native_qwen4_swiglu *state);

/* Pinned BF16 decode path: GU_OUT -> SwiGLU -> DN_IN.
 * 1..8 contiguous packed jobs at offset zero, same order on both sides:
 * gu BF16[count,1024] = gate[512] then up[512]; mid BF16[count,512].
 * Caller owns the command buffer and disjoint MTLBuffers (including heap
 * aliases); retain through completion. Returns 1 if encoded, 0 on failure.
 * Does not submit or synchronize. */
int native_qwen4_swiglu_encode(native_qwen4_swiglu *state, void *command,
    void *gu, void *mid, size_t count);

/* Internal cold-chain dispatch. Caller has validated buffer sizes, devices,
 * disjointness and GU_OUT job identities. DN_IN signs are always required.
 * BF16 GU_OUT -> BF16 SwiGLU -> signed Hadamard512 -> FP16 DN_IN. */
int native_qwen4_swiglu_fused(const native_qwen4_swiglu *state);
int native_qwen4_swiglu_dn_encode(native_qwen4_swiglu *state, void *command,
    const native_qwen4_route_job *jobs, size_t count, void *gu, void *slab, void *dn);
#ifdef __cplusplus
}
#endif
#endif
