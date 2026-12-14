#ifndef NATIVE_QWEN4_ATTN_INDEX_H
#define NATIVE_QWEN4_ATTN_INDEX_H
#include "native_qwen4_shared_index.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_attn_index native_qwen4_attn_index;
/* Same on-disk format IDs and absolute spans as shared experts. Only
 * LM5/6/8 and RTR3/4; no row scale or output rotation. QKV has no LoRA. */
typedef native_qwen4_shared_projection native_qwen4_attn_projection;
typedef struct {
    int fd,steering_fd,luts_fd;
    uint32_t full_attention; /* every fourth layer; unused fields zero */
    native_qwen4_attn_projection in_proj_qkv,in_proj_z,out_proj;
    native_qwen4_attn_projection q_proj,k_proj,v_proj,o_proj;
    /* Full attention BF16 steering; linear steering in native_qwen4_gdn_index. */
    native_qwen4_part q_norm,k_norm,idx_qk_w,idx_q_norm,idx_k_norm;
} native_qwen4_attn_layer;

/* Read only JSON and safetensors headers for layers [0,layers), 1..40.
 * NULL on failure. Layer pointers and read-only fds borrowed until destroy. */
native_qwen4_attn_index *native_qwen4_attn_index_open(const char *root,size_t layers);
const native_qwen4_attn_layer *native_qwen4_attn_index_layer(
    const native_qwen4_attn_index *index,uint32_t layer);
void native_qwen4_attn_index_destroy(native_qwen4_attn_index *index);
#ifdef __cplusplus
}
#endif
#endif
