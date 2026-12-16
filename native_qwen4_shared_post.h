#ifndef NATIVE_QWEN4_SHARED_POST_H
#define NATIVE_QWEN4_SHARED_POST_H
#include "native_qwen4_shared_store.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_post native_qwen4_shared_post;
native_qwen4_shared_post *native_qwen4_shared_post_create(void *device,
    const char *source,char *error,size_t error_bytes);
void native_qwen4_shared_post_destroy(native_qwen4_shared_post *state);

/* T=1, (m,n)=(512,2048) or (2048,512); unscaled attention also permits
 * (4096,2048), (8192,2048), (2048,4096). Only m,n,lora_rank=16,
 * F16 lora_a[16,n], lora_b[m,16] and optional row_scale[m] are used.
 * x: original BF16[n], base: FP32 projection, dx: persistent FP32[16]
 * scratch, out: BF16 result. Offsets are in elements, 0 or 512 for
 * gate/up, 0 for down. Other bindings start at zero. All buffers must
 * be tracked, shared/private and disjoint (including hidden aliases).
 * Retain until completion; serialize scratch reuse on the same queue.
 * Returns 1 on encode, 0 to discard command. No submission or waits.
 * Targets MLX 0.32.5 non-TF32 Metal GEMM; bit parity unverified, especially
 * across compiler/device changes or different MLX dispatch paths. */
int native_qwen4_shared_post_encode(native_qwen4_shared_post *state,void *command,
    const native_qwen4_shared_projection_view *p,void *x,void *base,
    size_t base_offset,void *dx,void *out,size_t out_offset);
#ifdef __cplusplus
}
#endif
#endif
