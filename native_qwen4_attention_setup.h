#ifndef NATIVE_QWEN4_ATTENTION_SETUP_H
#define NATIVE_QWEN4_ATTENTION_SETUP_H
#include "native_qwen4_workspace.h"
#include "native_qwen4_attn_bank.h"
#include "native_qwen4_gdn_store.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    const native_qwen4_attn_bank *bank;
    const native_qwen4_gdn_store *gdn;
    native_qwen4_gu_input *rotation,*out_rotation;
    native_qwen4_attn_bridge *bridge;
    native_qwen4_attn_lm5 *lm5;
    native_qwen4_shared_post *post;
    native_qwen4_gdn_pre *pre;
    native_qwen4_gdn_step *step;
    native_qwen4_gdn_post *gdn_post;
    native_qwen4_full_attention *full;
    void *cosine,*sine;
} native_qwen4_attention_setup;
/* Borrow completed setup buffers through drain. Discard workspace on failure. */
int native_qwen4_attention_setup_bind(native_qwen4_workspace *w,
    const native_qwen4_attention_setup *s);
/* Once on the GDN setup command, before committing it. Supply a pipeline
 * compiled from qwen4_rope.metal and tracked BF16[capacity,64] tables. */
int native_qwen4_rope_encode(void *pipeline,void *command,unsigned capacity,
                             void *cosine,void *sine);
#ifdef __cplusplus
}
#endif
#endif
