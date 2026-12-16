#ifndef NATIVE_QWEN4_ATTN_LM5_H
#define NATIVE_QWEN4_ATTN_LM5_H
#include "native_qwen4_shared_store.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_attn_lm5 native_qwen4_attn_lm5;

/* Borrow id<MTLLibrary> built from qwen4_attn_lm5.metal with
 * -std=metal3.1 -fno-fast-math. */
native_qwen4_attn_lm5 *native_qwen4_attn_lm5_create(void *library,
    char *error,size_t error_bytes);
void native_qwen4_attn_lm5_destroy(native_qwen4_attn_lm5 *s);

/* T=1 LM5 (n,m): (2048,8192), (2048,4096), (4096,2048).
 * FP16 rotated[n] -> FP32 raw[m] before rounding and LoRA. Reads only
 * codes, F32 lut and F16 scales. All five buffers must be tracked, disjoint
 * and live through completion. Returns 1 on encode; discard command on 0.
 * Does not submit or wait. */
int native_qwen4_attn_lm5_encode(native_qwen4_attn_lm5 *s,void *command,
    const native_qwen4_shared_projection_view *p,void *rotated,void *raw);
#ifdef __cplusplus
}
#endif
#endif
