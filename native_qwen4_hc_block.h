#ifndef NATIVE_QWEN4_HC_BLOCK_H
#define NATIVE_QWEN4_HC_BLOCK_H
#include "native_qwen4_hc_mix.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Packed T=1 projections including post-ops. Encode on command, return 1 on
 * success. Read only input and write BF16 output, with dedicated scratch. */
typedef int (*native_qwen4_hc_block_project)(void *context,void *command,
    unsigned layer,void *input,void *output,unsigned rows);

typedef struct {
    native_qwen4_hc_mix *mix;
    void *project_context;
    native_qwen4_hc_block_project down_project,up_project;
    unsigned down_rows; /* 260: fused injection; 256: separate dense injection */
    void *weight;       /* RMS weight[8192] */
    void *inject_weight,*raw; /* separate only: [4,8192], [4]; NULL for fused */
    void *norm,*down,*mix_w,*up; /* [8192], [down_rows], [256], [8192] */
} native_qwen4_hc_block;

/* native_qwen4_prefix_layer.mixer. Use a per-layer block as context or as
 * the first member of a shared input/output/mixer context. Copies hidden
 * [8192] to hyper[8192] for residual combine; writes x[2048], inj[4].
 * All buffers disjoint tracked BF16 at offset zero; caller excludes hidden
 * heap aliases and retains resources through completion. Encode only, no
 * submission or wait. On failure (0), discard the command. */
int native_qwen4_hc_block_encode(void *context,void *command,unsigned layer,
    void *hidden,void *x,void *hyper,void *inj);
#ifdef __cplusplus
}
#endif
#endif
