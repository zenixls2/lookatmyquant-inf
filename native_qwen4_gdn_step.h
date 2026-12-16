#ifndef NATIVE_QWEN4_GDN_STEP_H
#define NATIVE_QWEN4_GDN_STEP_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_gdn_step native_qwen4_gdn_step;
native_qwen4_gdn_step *native_qwen4_gdn_step_create(void *device,
    const char *source, char *error, size_t error_bytes);
void native_qwen4_gdn_step_destroy(native_qwen4_gdn_step *step);

/* B=T=1, contiguous FP32 at offset zero in disjoint tracked shared/private
 * MTLBuffers. x = preprocessed Q[16,128], K[16,128], V[32,128] concatenated.
 * a_p, b_p, A_exp_neg (-exp(A_log)), dt_bias: [32] each. y: [32,128].
 * state_in and state_out: [32,128,128] (value head, value dim, key dim).
 * Caller retains resources and promotes state_out only after successful
 * completion and token acceptance. Returns 1 if encoded, 0 on failure. */
int native_qwen4_gdn_step_encode(native_qwen4_gdn_step *step, void *command,
    void *x, void *a_p, void *b_p, void *A_exp_neg, void *dt_bias,
    void *state_in, void *y, void *state_out);
#ifdef __cplusplus
}
#endif
#endif
