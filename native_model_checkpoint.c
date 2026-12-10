#include "native_model_checkpoint.h"
#include <stdlib.h>

void native_model_checkpoint_plan_free(native_model_checkpoint_plan *p) {
    if (!p) return;
    inference_cache_free(&p->cache);
    free(p->flags); free(p->layers); free(p->visit_layers); free(p->visit_kv); free(p->kv_used);
    *p=(native_model_checkpoint_plan){0};
}

static int config_size(json_object *cfg, const char *key, size_t *out) {
    json_object *v=json_object_object_get(cfg,key);
    if (!json_object_is_type(v,json_type_int) || json_object_get_int64(v)<0) return 0;
    *out=(size_t)json_object_get_int64(v);
    return 1;
}
static int vector(const initialized_tensor *t, size_t count) {
    return t->data && t->rank==1 && t->shape[0]==count && t->count==count;
}
static int gate(const message_gate_weights *g, uint32_t *max_rank) {
    size_t r=g->down_proj.shape[0];
    if (!r || r>UINT32_MAX/4608 || !g->down_proj.data || !g->forget_proj.data || !g->message_proj.data ||
        g->down_proj.shape[1]!=4608 || g->down_proj.count!=r*4608 ||
        g->forget_proj.shape[0]!=2304 || g->forget_proj.shape[1]!=r || g->forget_proj.count!=r*2304 ||
        g->message_proj.shape[0]!=2304 || g->message_proj.shape[1]!=r || g->message_proj.count!=r*2304) return 0;
    if (r>*max_rank) *max_rank=(uint32_t)r;
    return 1;
}
static int record(void *ctx, const native_model_event *e) {
    native_model_checkpoint_plan *p=ctx;
    if (e->kind!=NATIVE_MODEL_LAYER) return 1;
    size_t c=e->mapping.conv_slot,k=e->mapping.kv_slot;
    p->visit_layers[c]=e->layer; p->visit_kv[c]=k; p->kv_used[k]=1;
    return 1;
}
int native_model_checkpoint_plan_init(native_model_checkpoint_plan *dst, const initialized_model *m,
    uint32_t rows, uint32_t capacity, int shared) {
    if (!dst || !m || !m->weights.config || !m->weights.layers || !m->attention || !m->norms ||
        !m->message_gates || !rows || rows>8 || capacity<rows || (shared!=0 && shared!=1)) return 0;
    native_model_checkpoint_plan p={.rows=rows,.capacity=capacity,.max_rank=1};
    size_t start,end,count,width;
    json_object *cfg=m->weights.config;
    if (!config_size(cfg,"num_hidden_layers",&count) || count!=m->count || count!=m->weights.count || !count ||
        count>UINT32_MAX/(rows*2304u) || !config_size(cfg,"hidden_size",&width) || width!=2304 ||
        !config_size(cfg,"loop_start",&start) || !config_size(cfg,"loop_end",&end) || start>end || end>count ||
        !config_size(cfg,"loop_passes",&p.passes) || p.passes==SIZE_MAX) return 0;
    p.eps=json_object_get_double(json_object_object_get(cfg,"rms_norm_eps"));
    const initialized_tensor *mq=&m->global.message_in_q;
    if (!isfinite(p.eps) || p.eps<=0 || !vector(&m->global.final_in_q,width) ||
        !vector(&m->global.final_norm_w,width) || mq->rank!=3 || mq->shape[0]!=end-start ||
        mq->shape[1]!=4 || mq->shape[2]!=width || mq->count!=(end-start)*4*width || (mq->count && !mq->data)) return 0;
    if (inference_cache_init(&p.cache,count,start,end,start!=end && p.passes?p.passes:1,shared)!=KV_SLAB_OK) goto fail;
    p.flags=calloc(count,sizeof(*p.flags)); p.layers=calloc(count,sizeof(*p.layers));
    p.visit_layers=calloc(p.cache.slot_count,sizeof(*p.visit_layers));
    p.visit_kv=calloc(p.cache.slot_count,sizeof(*p.visit_kv)); p.kv_used=calloc(p.cache.slot_count,1);
    if (!p.flags || !p.layers || !p.visit_layers || !p.visit_kv || !p.kv_used) goto fail;
    for (size_t i=0;i<count;++i) {
        const model_layer_weights *lw=&m->weights.layers[i];
        const decoder_norms *n=&m->norms[i]; const attention_steering *a=&m->attention[i];
        const message_gate_state *g=&m->message_gates[i];
        int local=lw->is_local,loop=i>=start && i<end;
        if ((local!=0 && local!=1) || lw->is_loop!=loop || n->layer_idx!=i || n->is_sliding!=local ||
            g->layer_idx!=i || g->is_loop!=loop || !vector(&n->post_attn_ln,width) || !vector(&a->mlp_in_q,width) ||
            (local?!vector(&n->in_ln,width):(!vector(&n->q_in_ln,width)||!vector(&n->k_in_ln,width)||!vector(&n->v_in_ln,width)))) goto fail;
        if (a->has_attn_in_q && (local?!vector(&a->attn_in_q,width):
            (!a->attn_in_q.data || a->attn_in_q.rank!=2 || a->attn_in_q.shape[0]!=3 ||
             a->attn_in_q.shape[1]!=width || a->attn_in_q.count!=3*width))) goto fail;
        if (loop && (!gate(&g->q,&p.max_rank)||!gate(&g->k,&p.max_rank)||!gate(&g->v,&p.max_rank)||!gate(&g->mlp,&p.max_rank))) goto fail;
        p.flags[i]=(native_model_layer_schedule){local,lw->is_block_boundary};
        decoder_linears l={0};
        if (!decoder_linears_init(&l,lw->packed,m->weights.luts)) goto fail;
        int ok=native_layer_checkpoint_plan_init(&p.layers[i],m,i,&l,rows,capacity);
        decoder_linears_free(&l);
        if (!ok) goto fail;
    }
    if (!native_model_traverse(&p.cache,p.passes,p.flags,record,&p)) goto fail;
    p.row_bytes=(size_t)rows*width*4; p.block_bytes=count*p.row_bytes;
    p.score_bytes=4*(count+1)*rows*8; p.down_bytes=(size_t)rows*p.max_rank*4;
    native_model_checkpoint_plan_free(dst); *dst=p; return 1;
fail:
    native_model_checkpoint_plan_free(&p); return 0;
}
