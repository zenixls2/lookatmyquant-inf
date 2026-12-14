#ifndef NATIVE_QWEN4_HC_COMBINE_H
#define NATIVE_QWEN4_HC_COMBINE_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_hc_combine native_qwen4_hc_combine;
native_qwen4_hc_combine *native_qwen4_hc_combine_create(void *device,
    const char *source,char *error,size_t error_bytes);
void native_qwen4_hc_combine_destroy(native_qwen4_hc_combine *state);

/* T=1. BF16 contiguous buffers at offset zero. All hyper states and outputs
 * are [4,2048]. Use disjoint tracked shared/private buffers (including hidden
 * aliases); retain through completion. Returns 1 on encode, 0 to discard
 * command. Caller owns submission and synchronization. */
int native_qwen4_hc_tile_encode(native_qwen4_hc_combine *state,void *command,
    void *embedding,void *out); /* embedding[2048] */
/* PLE: add(gv,conv_out,tmp), then add(hidden,tmp,out), all [4,2048]. */
int native_qwen4_hc_add_encode(native_qwen4_hc_combine *state,void *command,
    void *lhs,void *rhs,void *out);
/* Attention or MLP: delta[2048], already computed injection weights inj[4]. */
int native_qwen4_hc_combine_encode(native_qwen4_hc_combine *state,void *command,
    void *hyper_in,void *delta,void *inj,void *out);
#ifdef __cplusplus
}
#endif
#endif
