#ifndef NATIVE_QWEN4_GDN_INDEX_H
#define NATIVE_QWEN4_GDN_INDEX_H
#include "native_qwen4_index.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_gdn_index native_qwen4_gdn_index;
typedef struct {
    int steering_fd;
    /* Absolute file spans, all BF16 in checkpoint order. */
    native_qwen4_part in_proj_a,in_proj_b; /* [32,2048] each */
    native_qwen4_part conv1d;              /* [8192,1,4], before squeeze + transpose */
    native_qwen4_part A_log,dt_bias;       /* [32] each, before -exp(A_log) */
    native_qwen4_part gdn_norm_w;          /* [128] */
} native_qwen4_gdn_layer;

/* Header only. Validate all 30 GDN layers of the immutable 10.6GB split.
 * Lookup by original model layer (0..39); NULL for full attention or invalid.
 * Layer pointers and the shared read-only descriptor are borrowed until destroy. */
native_qwen4_gdn_index *native_qwen4_gdn_index_open(const char *root);
const native_qwen4_gdn_layer *native_qwen4_gdn_index_layer(
    const native_qwen4_gdn_index *index,uint32_t layer);
void native_qwen4_gdn_index_destroy(native_qwen4_gdn_index *index);
#ifdef __cplusplus
}
#endif
#endif
