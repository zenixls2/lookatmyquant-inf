#include "native_qwen4_attn_block.h"
#include <string.h>

static int project(native_qwen4_attn_block *s,void *cmd,unsigned slot,
                   const native_qwen4_attn_projection_view *p,void *x,void *out) {
    if (!x || x==s->raw || x==s->rotated || out==x || out==s->rotated ||
        out==s->raw || p->lora_rank!=(out?16u:0u) || p->row_scale ||
        !native_qwen4_shared_input_encode(p->n==2048?s->rotation:s->out_rotation,
                                          cmd,p->n,0,x,p->s_in,s->rotated)) return 0;
    const native_qwen4_attn_stage *t=&s->stage[slot];
    if (p->format==NATIVE_QWEN4_SHARED_LM5) {
        if (t->pack || t->dense ||
            !native_qwen4_attn_lm5_encode(s->lm5,cmd,p,s->rotated,s->raw)) return 0;
    } else {
        const unsigned ids[]={0,10,11,5,6};
        if ((unsigned)p->format>=sizeof(ids)/sizeof(*ids) || !t->pack ||
            t->pack->fid_mask!=(1u<<ids[p->format]) || t->pack->columns!=p->n ||
            t->pack->total_out!=p->m || t->pack->n_mats!=1) return 0;
        void *args[13];
        memcpy(args,t->pack->inputs,sizeof(args));
        args[0]=s->rotated;
        if (!native_qwen4_shared_dense_encode(t->dense,cmd,args,s->raw)) return 0;
    }
    return !out || native_qwen4_shared_post_encode(s->post,cmd,p,x,s->raw,0,s->dx,out,0);
}

static int input(void *ctx,void *cmd,unsigned layer,unsigned pos,
                 void *hidden,void *hyper,void *inj) {
    native_qwen4_attn_block *s=ctx;
    if (!s || layer!=s->layer || !cmd || !hidden ||
        (layer==1 && !s->ple(s->ple_context,cmd,pos,hidden)) ||
        !native_qwen4_hc_block_encode(&s->attn,cmd,layer,hidden,s->x,hyper,inj)) return 0;
    const native_qwen4_attn_view *v=s->view;
    if (s->full)
        return project(s,cmd,0,&v->q_proj,s->x,s->full->q_gate) &&
               project(s,cmd,1,&v->k_proj,s->x,s->full->k) &&
               project(s,cmd,2,&v->v_proj,s->x,s->full->v);
    return project(s,cmd,1,&v->in_proj_z,s->x,s->z) &&
           project(s,cmd,0,&v->in_proj_qkv,s->x,NULL) &&
           native_qwen4_attn_bridge_encode(s->bridge,cmd,s->x,s->wa,s->wb,s->raw,s->z,s->linear);
}
static int output(void *ctx,void *cmd,unsigned layer,void *core,void *delta) {
    native_qwen4_attn_block *s=ctx;
    return s && layer==s->layer && delta && cmd &&
        project(s,cmd,s->full?3:2,s->full?&s->view->o_proj:&s->view->out_proj,core,delta);
}
static int mixer(void *ctx,void *cmd,unsigned layer,void *hidden,void *x,void *hyper,void *inj) {
    native_qwen4_attn_block *s=ctx;
    return s && layer==s->layer &&
        native_qwen4_hc_block_encode(&s->mlp,cmd,layer,hidden,x,hyper,inj);
}
int native_qwen4_attn_block_bind(native_qwen4_prefix_layer *dst,native_qwen4_attn_block *s) {
    if (!dst || !s || s->layer>=40 || !s->view || !s->post ||
        !s->rotation || !s->out_rotation || !s->dx || !s->raw || !s->rotated ||
        !s->x || !!s->ple!=(s->layer==1) || s->view->full_attention!=(s->layer%4==3) ||
        !!s->full!=s->view->full_attention || !!s->linear==!!s->full) return 0;
    if (s->full) {
        if (!s->full->q_gate || !s->full->k || !s->full->v ||
            !s->full->q_norm || !s->full->k_norm ||
            s->full->q_norm!=s->view->q_norm || s->full->k_norm!=s->view->k_norm) return 0;
    } else if (!s->bridge || !s->wa || !s->wb || !s->z || s->z==s->dx) return 0;
    *dst=(native_qwen4_prefix_layer){s,input,output,mixer,s->linear,s->full};
    return 1;
}
