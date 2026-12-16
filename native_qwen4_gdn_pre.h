#ifndef NATIVE_QWEN4_GDN_PRE_H
#define NATIVE_QWEN4_GDN_PRE_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_gdn_pre native_qwen4_gdn_pre;
native_qwen4_gdn_pre *native_qwen4_gdn_pre_create(void *device,
    const char *source, char *error, size_t error_bytes);
void native_qwen4_gdn_pre_destroy(native_qwen4_gdn_pre *state);

/* B=T=1, Q/K/V = 16/16/32 heads of 128 channels. Offset-zero contiguous
 * FP32 buffers: qkv[8192], history_in[3][8192], conv_w[4][8192] (tap-major),
 * out[8192], history_out[3][8192]. qkv and both FP32 histories carry original
 * BF16-exact projection values widened to FP32, oldest history row first.
 * Start with zero history. Publish history_out only after successful completion.
 * Five disjoint tracked shared/private MTLBuffers retained by the caller through
 * completion. Returns 1 if encoded, 0 on failure. Does not submit or wait. */
int native_qwen4_gdn_pre_encode(native_qwen4_gdn_pre *state, void *command,
    void *qkv, void *history_in, void *conv_w, void *out, void *history_out);
#ifdef __cplusplus
}
#endif
#endif
