#ifndef NATIVE_QWEN4_SHARED_LM5_H
#define NATIVE_QWEN4_SHARED_LM5_H
#include "native_qwen4_gu_input.h"
#include "native_qwen4_shared_store.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_lm5 native_qwen4_shared_lm5;

/* Borrow id<MTLLibrary> built from qwen4_shared_lm5_t1.metal with
 * -std=metal3.1 -fno-fast-math. Requires NATIVE_QWEN4_LM5_T1=1.
 * Keep the 2048-wide GU rotation pipeline alive for the stage lifetime. */
native_qwen4_shared_lm5 *native_qwen4_shared_lm5_create(void *library,
    native_qwen4_gu_input *rotation,char *error,size_t error_bytes);
void native_qwen4_shared_lm5_destroy(native_qwen4_shared_lm5 *stage);

/* Layer 8 shared up, T=1. Use the store's original F32 LUT and F16 scales.
 * BF16 x[2048] -> signed normalized RHT -> FP16 rotated[2048] scratch
 * -> FP32 raw[512] before BF16 rounding / LoRA. raw_offset counts floats:
 * 0 for standalone output, 512 for the second half of a GU pair.
 * Borrowed tracked buffers, disjoint including hidden aliases. Keep alive
 * through completion. Returns 1 on encode; discard command on 0. No submit. */
int native_qwen4_shared_lm5_encode(native_qwen4_shared_lm5 *stage,void *command,
    const native_qwen4_shared_projection_view *up,void *x,void *rotated,
    void *raw,size_t raw_offset);
typedef struct {
    native_qwen4_shared_lm5 *stage;
    void *rotated; /* tracked FP16[2048] */
} native_qwen4_shared_lm5_context;
int native_qwen4_shared_lm5_special(void *context,void *command,
    const native_qwen4_shared_projection_view *up,void *x,void *raw);
#ifdef __cplusplus
}
#endif
#endif
