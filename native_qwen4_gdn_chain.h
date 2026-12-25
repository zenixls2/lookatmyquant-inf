#ifndef NATIVE_QWEN4_GDN_CHAIN_H
#define NATIVE_QWEN4_GDN_CHAIN_H
#include "native_qwen4_gdn_cache.h"
#include "native_qwen4_gdn_pre.h"
#include "native_qwen4_gdn_step.h"
#include "native_qwen4_gdn_post.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    native_qwen4_gdn_cache *cache;
    native_qwen4_gdn_pre *pre;
    native_qwen4_gdn_step *step;
    native_qwen4_gdn_post *post;
    void *normalized,*y; /* dedicated FP32[8192], FP32[4096] scratch */
} native_qwen4_gdn_chain;

typedef struct {
    void *qkv,*z,*a,*b; /* widened BF16: 8192,4096,32,32 */
    void *conv,*a_exp_neg,*dt_bias,*norm; /* FP32: [4,8192],32,32,128 */
} native_qwen4_gdn_inputs;

#if defined(NATIVE_QWEN4_STANDALONE) && NATIVE_QWEN4_STANDALONE
/* Optional BF16 path. The step owns its pipeline; state is already reserved. */
int native_qwen4_gdn_fused_enabled(const native_qwen4_gdn_step *step);
int native_qwen4_gdn_fused_encode(const native_qwen4_gdn_step *step,void *command,
    const native_qwen4_gdn_buffers *state,const native_qwen4_gdn_inputs *inputs,void *core);
#endif

/* Encoder only. Distinct tracked buffers retained through completion.
 * core is FP32[4096] before the BF16 cast for out_proj. No state publication.
 * On failure discard command, drain, then discard the token via cache_finish. */
int native_qwen4_gdn_chain_encode(const native_qwen4_gdn_chain *chain,
    void *command,uint64_t position,unsigned layer,
    const native_qwen4_gdn_inputs *inputs,void *core);
/* Same transaction, directly stores the BF16[4096] out_proj input. */
int native_qwen4_gdn_chain_bf16_encode(const native_qwen4_gdn_chain *chain,
    void *command,uint64_t position,unsigned layer,
    const native_qwen4_gdn_inputs *inputs,void *core);
/* Combined decoder transaction already reserved the state. Never advance twice. */
int native_qwen4_gdn_chain_reserved_encode(const native_qwen4_gdn_chain *chain,
    void *command,const native_qwen4_gdn_buffers *state,
    const native_qwen4_gdn_inputs *inputs,void *core);
#ifdef __cplusplus
}
#endif
#endif
