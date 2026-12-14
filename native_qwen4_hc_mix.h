#ifndef NATIVE_QWEN4_HC_MIX_H
#define NATIVE_QWEN4_HC_MIX_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_hc_mix native_qwen4_hc_mix;
native_qwen4_hc_mix *native_qwen4_hc_mix_create(void *device,const char *source,
    char *error,size_t error_bytes);
void native_qwen4_hc_mix_destroy(native_qwen4_hc_mix *state);

/* T=1 split interface. All buffers contiguous BF16 from offset zero, tracked,
 * shared/private, disjoint (including hidden aliases), retained by caller
 * through completion. Return 1 on encode, 0 to discard command. Keep original
 * hyper for residual combine. No allocation of buffers, submission or waits.
 *
 * 1. Normalize hyper[4,2048] with weight[8192] -> norm[8192].
 * 2. Caller projects norm -> down[256] or fused Q8 down[260].
 * 3. Activate first 256 -> mix_w[256]. Caller projects mix_w -> up[8192].
 * 4. Finish -> mixed[2048]. Both external projections include any post-ops.
 * 5. Except final mixer: inject from fused down at element offset 256,
 *    or from dense block_inject(norm) -> raw[4] at offset 0, into inj[4].
 */
int native_qwen4_hc_mix_norm_encode(native_qwen4_hc_mix *state,void *command,
    void *hyper,void *weight,void *norm);
int native_qwen4_hc_mix_activate_encode(native_qwen4_hc_mix *state,void *command,
    void *down,void *mix_w);
int native_qwen4_hc_mix_finish_encode(native_qwen4_hc_mix *state,void *command,
    void *norm,void *up,void *mixed);
int native_qwen4_hc_mix_inject_encode(native_qwen4_hc_mix *state,void *command,
    void *raw,size_t element_offset,void *inj);

/* Non-packed steering matrices only, row-major weight[out,in]. */
typedef enum {
    NATIVE_QWEN4_HC_BLOCK_INJECT, /* [4,8192] */
    NATIVE_QWEN4_HC_FINAL_DOWN,   /* [256,8192] */
    NATIVE_QWEN4_HC_FINAL_UP      /* [8192,256] */
} native_qwen4_hc_dense_kind;
int native_qwen4_hc_mix_dense_encode(native_qwen4_hc_mix *state,void *command,
    native_qwen4_hc_dense_kind kind,void *x,void *weight,void *out);
#ifdef __cplusplus
}
#endif
#endif
