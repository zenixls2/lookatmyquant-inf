#import <Metal/Metal.h>
#include "native_qwen4_attention_setup.h"

int native_qwen4_rope_encode(void *pipeline,void *command,unsigned capacity,
                             void *cosine,void *sine) {
    id<MTLComputePipelineState> p=(__bridge id<MTLComputePipelineState>)pipeline;
    id<MTLCommandBuffer> cmd=(__bridge id<MTLCommandBuffer>)command;
    if (!cmd || !p || p.device!=cmd.device || !capacity || capacity>2048 ||
        p.maxTotalThreadsPerThreadgroup<32 || cosine==sine) return 0;
    id<MTLBuffer> tables[]={(__bridge id<MTLBuffer>)cosine,(__bridge id<MTLBuffer>)sine};
    for (unsigned i=0;i<2;i++) {
        id<MTLBuffer> b=tables[i];
        if (!b || b.device!=cmd.device || b.length<128*capacity ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked ||
            (b.storageMode!=MTLStorageModeShared && b.storageMode!=MTLStorageModePrivate)) return 0;
    }
    id<MTLComputeCommandEncoder> e=[cmd computeCommandEncoder];
    if (!e) return 0;
    [e setComputePipelineState:p];
    for (unsigned i=0;i<2;i++) [e setBuffer:tables[i] offset:0 atIndex:i];
    [e dispatchThreadgroups:MTLSizeMake(capacity,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e endEncoding];
    return 1;
}

int native_qwen4_attention_setup_bind(native_qwen4_workspace *w,
    const native_qwen4_attention_setup *s) {
    if (!w || !s || !s->bank || !s->gdn || !s->rotation || !s->out_rotation ||
        !s->bridge || !s->lm5 || !s->post || !s->pre || !s->step || !s->gdn_post ||
        !s->full || !s->cosine || !s->sine || s->cosine==s->sine) return 0;
    for (unsigned i=0,j=0;i<40;i++) {
        native_qwen4_attn_block *b=&w->blocks[i];
        if (b->layer!=i || !native_qwen4_attn_bank_bind(s->bank,b)) return 0;
        b->rotation=s->rotation; b->out_rotation=s->out_rotation;
        b->post=s->post; b->lm5=s->lm5; b->bridge=s->bridge;
        if (i%4==3) {
            native_qwen4_full_io *f=&w->full[i/4];
            f->cosine=s->cosine; f->sine=s->sine;
            f->q_norm=b->view->q_norm; f->k_norm=b->view->k_norm;
        } else if (!native_qwen4_gdn_store_bind(s->gdn,b,&w->linear[j++])) return 0;
    }
    w->chain.pre=s->pre; w->chain.step=s->step; w->chain.post=s->gdn_post;
    w->prefix.attention=s->full;
    return 1;
}
