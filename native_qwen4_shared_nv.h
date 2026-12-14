#ifndef NATIVE_QWEN4_SHARED_NV_H
#define NATIVE_QWEN4_SHARED_NV_H
#include "native_qwen4_shared_store.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_nv native_qwen4_shared_nv;
native_qwen4_shared_nv *native_qwen4_shared_nv_create(void *device,
    const char *source,char *error,size_t error_bytes);
void native_qwen4_shared_nv_destroy(native_qwen4_shared_nv *state);

/* T=1, layer 1 shared gate projection (NVFP4R 512x2048). Pass the store's
 * gate view, original BF16 x[2048], persistent FP32 rotated[2048] scratch
 * and FP32 base[512] for shared_post (which handles BF16 rounding, scale
 * and LoRA). All buffers at offset zero, tracked shared/private, disjoint
 * including hidden aliases. Caller retains resources through completion.
 * Returns 1 on encode, 0 to discard command. No submission or waits.
 * Targets MLX 0.32.5 non-TF32 Metal; offline checks cannot prove bit parity. */
int native_qwen4_shared_nv_encode(native_qwen4_shared_nv *state,void *command,
    const native_qwen4_shared_projection_view *gate,void *x,void *rotated,void *base);
/* Borrowed native_qwen4_shared_pair.special_context, retained through drain. */
typedef struct {
    native_qwen4_shared_nv *state;
    void *rotated; /* FP32[2048], independent of the ordinary partner */
} native_qwen4_shared_nv_context;
int native_qwen4_shared_nv_special(void *context,void *command,
    const native_qwen4_shared_projection_view *gate,void *x,void *base);
#ifdef __cplusplus
}
#endif
#endif
