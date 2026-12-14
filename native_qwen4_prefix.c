#include "native_qwen4_prefix.h"

int native_qwen4_prefix_final(native_qwen4_prefix *p,void *command) {
    return p && command && native_qwen4_hc_combine_encode(p->hc,command,p->hyper,
        p->moe_output,p->inj,p->hidden);
}

int native_qwen4_prefix_encode(void *context,void *cmd,uint32_t layer,void *x) {
    native_qwen4_prefix *p=context;
    if (!p || !cmd || layer>=40 || p->position>=2048 ||
        p->token>=NATIVE_QWEN4_EMBED_VOCAB) return 0;
    const native_qwen4_prefix_layer *l=&p->layers[layer];
    if (!l->input || !l->output || !l->mixer) return 0;
    void *scratch[]={p->hidden,p->hyper,p->inj,p->core,p->delta,p->moe_output,x};
    for (unsigned i=0;i<sizeof(scratch)/sizeof(*scratch);i++) {
        if (!scratch[i]) return 0;
        for (unsigned j=0;j<i;j++) if (scratch[i]==scratch[j]) return 0;
    }
    /* Carry the preceding MLP combine onto this router command. No separate
     * submission or host fence between routed output and the next prefix. */
    if (layer) {
        if (!native_qwen4_prefix_final(p,cmd)) return 0;
    } else if (!native_qwen4_embed_encode(p->embed,cmd,p->token,p->hidden)) return 0;
    return l->input(l->context,cmd,layer,p->position,p->hidden,p->hyper,p->inj) &&
        native_qwen4_attention_encode(p->cache,p->chain,p->attention,cmd,p->position,
                                      layer,l->linear,l->full,p->core) &&
        l->output(l->context,cmd,layer,p->core,p->delta) &&
        native_qwen4_hc_combine_encode(p->hc,cmd,p->hyper,p->delta,p->inj,p->hidden) &&
        l->mixer(l->context,cmd,layer,p->hidden,x,p->hyper,p->inj);
}
