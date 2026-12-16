#ifndef NATIVE_QWEN4_ATTN_BLOCK_H
#define NATIVE_QWEN4_ATTN_BLOCK_H
#include "native_qwen4_prefix.h"
#include "native_qwen4_attn_bridge.h"
#include "native_qwen4_attn_store.h"
#include "native_qwen4_hc_block.h"
#include "native_qwen4_shared_pack.h"
#include "native_qwen4_shared_dense.h"
#include "native_qwen4_shared_post.h"
#include "native_qwen4_gu_input.h"
#include "native_qwen4_attn_lm5.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    native_qwen4_shared_dense *dense;
    const native_qwen4_shared_pack_view *pack;
} native_qwen4_attn_stage;
typedef struct {
    unsigned layer;
    native_qwen4_hc_block attn,mlp;
    const native_qwen4_attn_view *view;
    native_qwen4_attn_stage stage[4]; /* Q,K,V,O or QKV,Z,out; empty for LM5 */
    native_qwen4_gu_input *rotation,*out_rotation;
    native_qwen4_shared_post *post;
    native_qwen4_attn_lm5 *lm5;
    native_qwen4_attn_bridge *bridge;
    const native_qwen4_gdn_inputs *linear;
    const native_qwen4_full_io *full;
    void *wa,*wb; /* BF16 GDN steering */
    /* Distinct tracked scratch: BF16[2048], half[4096], float[8192],
     * float[16], BF16[4096]. Encode Z before QKV so raw is live at bridge. */
    void *x,*rotated,*raw,*dx,*z;
    void *ple_context;
    int (*ple)(void *,void *command,unsigned position,void *hidden);
} native_qwen4_attn_block;
/* Borrow immutable bindings and exclusive scratch until drained. */
int native_qwen4_attn_block_bind(native_qwen4_prefix_layer *dst,native_qwen4_attn_block *s);
#ifdef __cplusplus
}
#endif
#endif
