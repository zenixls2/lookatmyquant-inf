#include "native_qwen4_gdn_chain.h"

static int encode(const native_qwen4_gdn_chain *c,
    void *command,uint64_t position,unsigned layer,
    const native_qwen4_gdn_inputs *p,void *core,int bf16,const native_qwen4_gdn_buffers *reserved) {
    if (!c || !c->pre || !c->step || !c->post || !p || !command) return 0;
    void *buffers[]={p->qkv,p->z,p->a,p->b,p->conv,p->a_exp_neg,p->dt_bias,p->norm,
                     c->normalized,c->y,core,NULL,NULL,NULL,NULL};
    if (reserved) {
        buffers[11]=reserved->conv_in; buffers[12]=reserved->conv_out;
        buffers[13]=reserved->rec_in; buffers[14]=reserved->rec_out;
    }
    for (unsigned i=0;i<(reserved?15u:11u);++i) {
        if (!buffers[i]) return 0;
        for (unsigned j=0;j<i;++j) if (buffers[i]==buffers[j]) return 0;
    }
    native_qwen4_gdn_buffers s;
    if (reserved) s=*reserved;
    else if (!native_qwen4_gdn_cache_next(c->cache,position,layer,&s)) return 0;
#if defined(NATIVE_QWEN4_STANDALONE) && NATIVE_QWEN4_STANDALONE
    if (bf16 && native_qwen4_gdn_fused_enabled(c->step))
        return native_qwen4_gdn_fused_encode(c->step,command,&s,p,core);
#endif
    return native_qwen4_gdn_pre_encode(c->pre,command,p->qkv,s.conv_in,p->conv,
                                        c->normalized,s.conv_out) &&
           native_qwen4_gdn_step_encode(c->step,command,c->normalized,p->a,p->b,
                                         p->a_exp_neg,p->dt_bias,s.rec_in,c->y,s.rec_out) &&
           (bf16?native_qwen4_gdn_post_bf16_encode:native_qwen4_gdn_post_encode)
               (c->post,command,c->y,p->z,p->norm,core);
}

int native_qwen4_gdn_chain_encode(const native_qwen4_gdn_chain *c,
    void *command,uint64_t position,unsigned layer,
    const native_qwen4_gdn_inputs *p,void *core) {
    return encode(c,command,position,layer,p,core,0,NULL);
}

int native_qwen4_gdn_chain_bf16_encode(const native_qwen4_gdn_chain *c,
    void *command,uint64_t position,unsigned layer,
    const native_qwen4_gdn_inputs *p,void *core) {
    return encode(c,command,position,layer,p,core,1,NULL);
}

int native_qwen4_gdn_chain_reserved_encode(const native_qwen4_gdn_chain *c,
    void *command,const native_qwen4_gdn_buffers *state,
    const native_qwen4_gdn_inputs *p,void *core) {
    return state && encode(c,command,0,0,p,core,1,state);
}
