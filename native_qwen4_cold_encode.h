#ifndef NATIVE_QWEN4_COLD_ENCODE_H
#define NATIVE_QWEN4_COLD_ENCODE_H
#include "native_qwen4_route_project.h"
#include "native_qwen4_rotate.h"
#include "native_qwen4_swiglu.h"
#include "native_qwen4_scatter.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    native_qwen4_project *gu, *dn;
    native_qwen4_rotate *rotate;
    native_qwen4_swiglu *swiglu;
    native_qwen4_scatter *scatter;
    void *gu_luts[7], *dn_luts[7]; /* project bindings 6..12 */
    unsigned groups;
} native_qwen4_cold_chain;

typedef struct {
    void *gu_raw, *gu_rot; /* FP32 then BF16 [count,1024] */
    void *mid, *dn_in;     /* BF16 then FP16 [count,512] */
    void *dn_raw, *dn_rot; /* FP32 [count,2048] each */
} native_qwen4_cold_scratch;

/* Encode one route_bind chunk (1..8 jobs) into a serial command buffer.
 * gu_in: already rotated FP16[count,2048] in job order, no broadcast.
 * routes: FP32[rows*8,2048], rows=1..4. Masks disable output rotation
 * per format ID (1u << id). Supply an initialized single-owner arena.
 * Dedicated, disjoint scratch, routes and arena; caller excludes hidden
 * backing aliases, retains resources and fences before host reuse.
 * 0 = recorded, positive errno = discard the ENTIRE unsubmitted command.
 * Partial encoding can consume slots. Never rewind: fence all submitted
 * readers before project_after_fence or slab reuse, even on error.
 * Caller supplies unique destinations across chunks and orders reduction
 * after all cold chunks and hot routes. No submission, wait or reduction. */
int native_qwen4_cold_encode(const native_qwen4_cold_chain *chain,
    native_qwen4_project_arena *arena, void *command,
    const native_qwen4_route_job *jobs, size_t count, size_t rows,
    void *gu_in, void *slab, const native_qwen4_cold_scratch *scratch,
    void *routes, uint32_t gu_disabled, uint32_t dn_disabled);
#ifdef __cplusplus
}
#endif
#endif
