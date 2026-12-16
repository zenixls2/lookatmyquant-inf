#ifndef NATIVE_QWEN4_ATTENTION_H
#define NATIVE_QWEN4_ATTENTION_H
#include "native_qwen4_token_cache.h"
#include "native_qwen4_gdn_chain.h"
#include "native_qwen4_full_attention.h"
#ifdef __cplusplus
extern "C" {
#endif
/* T1 attention inside the routed-layer prefix, after input projections.
 * Exactly one input pointer is present. The combined cache owns all state;
 * leave full->keys/values/output and chain->cache NULL. core is a dedicated
 * BF16[4096] buffer consumed by the layer's out_proj or o_proj.
 * Failure requires discard, drain and token_cache_finish(...,1,0). */
int native_qwen4_attention_encode(native_qwen4_token_cache *cache,
    const native_qwen4_gdn_chain *chain,native_qwen4_full_attention *attention,
    void *command,unsigned position,unsigned layer,
    const native_qwen4_gdn_inputs *linear,const native_qwen4_full_io *full,void *core);
#ifdef __cplusplus
}
#endif
#endif
