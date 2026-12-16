#ifndef NATIVE_QWEN4_PREFIX_H
#define NATIVE_QWEN4_PREFIX_H
#include "native_qwen4_attention.h"
#include "native_qwen4_embed.h"
#include "native_qwen4_hc_combine.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Per-layer encoder bindings. No callback submits or waits. input must
 * include PLE where configured, then attention HC and input projections.
 * output projects core to delta. mixer writes the MLP input and replaces
 * hyper/inj only after the attention residual has consumed them. */
typedef struct {
    void *context;
    int (*input)(void *,void *command,unsigned layer,unsigned position,
                 void *hidden,void *hyper,void *inj);
    int (*output)(void *,void *command,unsigned layer,void *core,void *delta);
    int (*mixer)(void *,void *command,unsigned layer,void *hidden,
                 void *x,void *hyper,void *inj);
    const native_qwen4_gdn_inputs *linear;
    const native_qwen4_full_io *full;
} native_qwen4_prefix_layer;
typedef struct {
    native_qwen4_token_cache *cache;
    native_qwen4_embed *embed;
    native_qwen4_hc_combine *hc;
    const native_qwen4_gdn_chain *chain;
    native_qwen4_full_attention *attention;
    native_qwen4_prefix_layer layers[40];
    unsigned position,token;
    /* Dedicated BF16 scratch. moe_output is the routed batch->output. */
    void *hidden,*hyper,*inj,*core,*delta,*moe_output;
} native_qwen4_prefix;
/* native_qwen4_routed_moe_layer prefix callback. Single serial queue. */
int native_qwen4_prefix_encode(void *context,void *command,uint32_t layer,void *x);
/* Run once on the final mixer/head command after layer 39 succeeds. */
int native_qwen4_prefix_final(native_qwen4_prefix *p,void *command);
#ifdef __cplusplus
}
#endif
#endif
