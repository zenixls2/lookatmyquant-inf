#ifndef NATIVE_QWEN4_GDN_POST_H
#define NATIVE_QWEN4_GDN_POST_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_gdn_post native_qwen4_gdn_post;
native_qwen4_gdn_post *native_qwen4_gdn_post_create(void *device,
    const char *source, char *error, size_t error_bytes);
void native_qwen4_gdn_post_destroy(native_qwen4_gdn_post *state);

/* Qwen4-35B-A3B T=1: BF16 activation rounding, eps=1e-6, sigmoid gate.
 * y, z, out: FP32[32][128]; w: FP32[128] shared across heads.
 * out is core_f, before the caller's BF16 cast. Four disjoint tracked
 * shared/private MTLBuffers at offset zero, retained by the caller through
 * command completion. Returns 1 if encoded, 0 on failure. No submit or wait. */
int native_qwen4_gdn_post_encode(native_qwen4_gdn_post *state, void *command,
    void *y, void *z, void *w, void *out);
/* Same inputs and dispatch, storing BF16[4096] after the FP32 gate product. */
int native_qwen4_gdn_post_bf16_encode(native_qwen4_gdn_post *state, void *command,
    void *y, void *z, void *w, void *out);
#ifdef __cplusplus
}
#endif
#endif
