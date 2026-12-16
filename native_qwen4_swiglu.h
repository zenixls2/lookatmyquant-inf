#ifndef NATIVE_QWEN4_SWIGLU_H
#define NATIVE_QWEN4_SWIGLU_H
#include <stddef.h>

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
#ifdef __cplusplus
}
#endif
#endif
