#include "native_qwen4_tail.h"

int native_qwen4_tail_encode(const native_qwen4_tail *t,native_qwen4_prefix *p,void *cmd) {
    if (!t || !p || !cmd || !t->head || !t->mix || !t->vocab) return 0;
    void *buffers[]={p->hidden,p->hyper,p->inj,p->moe_output,t->norm_weight,
        t->down_weight,t->up_weight,t->norm,t->down,t->activation,t->up,t->mixed,
        t->packed,t->logits,t->token};
    for (unsigned i=0;i<sizeof(buffers)/sizeof(*buffers);i++) {
        if (!buffers[i]) return 0;
        for (unsigned j=0;j<i;j++) if (buffers[j]==buffers[i]) return 0;
    }
    return native_qwen4_prefix_final(p,cmd) &&
        native_qwen4_hc_mix_norm_encode(t->mix,cmd,p->hidden,t->norm_weight,t->norm) &&
        native_qwen4_hc_mix_dense_encode(t->mix,cmd,NATIVE_QWEN4_HC_FINAL_DOWN,
                                         t->norm,t->down_weight,t->down) &&
        native_qwen4_hc_mix_activate_encode(t->mix,cmd,t->down,t->activation) &&
        native_qwen4_hc_mix_dense_encode(t->mix,cmd,NATIVE_QWEN4_HC_FINAL_UP,
                                         t->activation,t->up_weight,t->up) &&
        native_qwen4_hc_mix_finish_encode(t->mix,cmd,t->norm,t->up,t->mixed) &&
        t->head(t->context,cmd,t->mixed,t->packed) &&
        native_qwen4_vocab_encode(t->vocab,cmd,t->packed,t->logits,t->token);
}
