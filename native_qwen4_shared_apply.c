#include "native_qwen4_shared_apply.h"
#include <string.h>

int native_qwen4_shared_pair_bind(native_qwen4_shared_pair *pair,
    const native_qwen4_shared_pack *gu_pack,const native_qwen4_shared_pack *down_pack) {
    if (!pair || !gu_pack || !down_pack || gu_pack==down_pack) return 0;
    const native_qwen4_shared_pack_view *gu=native_qwen4_shared_pack_get(gu_pack);
    const native_qwen4_shared_pack_view *dn=native_qwen4_shared_pack_get(down_pack);
    unsigned matrices=pair->special?1:2;
    if (!gu || !dn || gu->columns!=2048 || gu->n_mats!=matrices || gu->total_out!=512*matrices ||
        dn->columns!=512 || dn->n_mats!=1 || dn->total_out!=2048) return 0;
    for (unsigned i=1;i<13;++i)
        if (!gu->inputs[i] || !dn->inputs[i]) return 0;
    memcpy(pair->gu.packed,gu->inputs+1,sizeof(pair->gu.packed));
    memcpy(pair->down.packed,dn->inputs+1,sizeof(pair->down.packed));
    return 1;
}

static int project(void *ctx,void *cb,uint32_t layer,void *x,void *out,int down) {
    const native_qwen4_shared_apply *a=ctx;
    const native_qwen4_shared_view *v=native_qwen4_shared_store_layer(a->store,layer);
    const native_qwen4_shared_pair *pair=&a->pairs[layer];
    const native_qwen4_shared_linear *stage=down?&pair->down:&pair->gu;
    if (!v) return 0;
    if (!down && pair->special) {
        int gate=v->gate.format==NATIVE_QWEN4_SHARED_NVFP4R;
        int up=v->up.format==NATIVE_QWEN4_SHARED_LM5;
        if (gate==up || !stage->raw || stage->raw==x || stage->raw==out) return 0;
        // Serial tracked encoders consume each raw result before reusing it.
        for (unsigned i=0;i<2;++i) {
            const native_qwen4_shared_projection_view *p=i?&v->up:&v->gate;
            int ok=(i?up:gate)?pair->special(pair->special_context,cb,p,x,stage->raw):
                                native_qwen4_shared_single_encode(stage,cb,p,x);
            if (!ok || !native_qwen4_shared_post_encode(a->post,cb,p,x,stage->raw,0,
                                                        a->dx,out,512*i)) return 0;
        }
        return 1;
    }
    if (!native_qwen4_shared_linear_encode(stage,cb,v,down,x)) return 0;
    if (!native_qwen4_shared_post_encode(a->post,cb,down?&v->down:&v->gate,
                                         x,stage->raw,0,a->dx,out,0)) return 0;
    return down || native_qwen4_shared_post_encode(a->post,cb,&v->up,
                                                    x,stage->raw,512,a->dx,out,512);
}

static int gu(void *ctx,void *cb,uint32_t layer,void *x,void *out) {
    return project(ctx,cb,layer,x,out,0);
}

static int dn(void *ctx,void *cb,uint32_t layer,void *x,void *out) {
    return project(ctx,cb,layer,x,out,1);
}

int native_qwen4_shared_block_encode(void *context,void *command,uint32_t layer,
    void *x,void *shared) {
    native_qwen4_shared_block *b=context;
    if (!b || !command || !x || !shared) return 0;
    native_qwen4_shared_apply *a=&b->apply;
    if (!a->store || !a->pairs || !a->post || !a->dx || layer>=a->count || a->count>40)
        return 0;
    const native_qwen4_shared_view *v=native_qwen4_shared_store_layer(a->store,layer);
    if (!v || !v->shared_gate_w) return 0;
    void *weights[40]={0};
    weights[layer]=v->shared_gate_w;
    native_qwen4_shared_chain chain=b->chain;
    chain.layers=a->count;
    chain.shared_gate_w=weights;
    chain.project_context=a;
    chain.encode_gu=gu;
    chain.encode_dn=dn;
    return native_qwen4_shared_chain_encode(&chain,command,layer,x,shared);
}
