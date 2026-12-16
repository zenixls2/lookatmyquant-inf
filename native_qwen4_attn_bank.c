#include "native_qwen4_attn_bank.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct native_qwen4_attn_bank {
    native_qwen4_attn_bank_stats stats;
    native_qwen4_attn_bank_view layers[40];
    native_qwen4_shared_pack *packs[40][4];
    const native_qwen4_attn_stage *keys[16]; /* four shapes x four formats */
};

void native_qwen4_attn_bank_destroy(native_qwen4_attn_bank *bank) {
    if (!bank) return;
    for (size_t i=0;i<bank->stats.dense_pipelines;++i)
        native_qwen4_shared_dense_destroy(bank->keys[i]->dense);
    for (size_t i=0;i<bank->stats.layers;++i)
        for (unsigned j=0;j<4;++j)
            native_qwen4_shared_pack_destroy(bank->packs[i][j]);
    free(bank);
}

static int resolve(native_qwen4_attn_bank *bank,native_qwen4_attn_stage *stage,
    void *device,native_qwen4_attn_source_fn source,void *context,char *error,size_t bytes) {
    const native_qwen4_shared_pack_view *v=stage->pack;
    for (size_t i=0;i<bank->stats.dense_pipelines;++i) {
        const native_qwen4_attn_stage *key=bank->keys[i];
        if (key->pack->columns==v->columns && key->pack->total_out==v->total_out &&
            key->pack->fid_mask==v->fid_mask) {
            stage->dense=key->dense;
            return 0;
        }
    }
    if (bank->stats.dense_pipelines>=sizeof(bank->keys)/sizeof(*bank->keys)) return EOVERFLOW;
    const char *text=source(context,v->columns,v->total_out,v->fid_mask);
    char header[64];
    snprintf(header,sizeof(header),"// qwen4_attn_v1 %u %u %u\n",
             v->columns,v->total_out,v->fid_mask);
    if (!text || strncmp(text,header,strlen(header))) {
        if (error && bytes) snprintf(error,bytes,"expected dense source: %s",header);
        return text?EINVAL:ENOENT;
    }
    stage->dense=native_qwen4_shared_dense_create(device,text,error,bytes);
    if (!stage->dense) return EIO;
    bank->keys[bank->stats.dense_pipelines++]=stage;
    return 0;
}

static int prepare_layer(native_qwen4_attn_bank *bank,unsigned i,void *device,
    const native_qwen4_shared_pack_luts *luts,native_qwen4_attn_source_fn source,
    void *context,size_t budget,char *error,size_t bytes) {
    const native_qwen4_attn_view *v=bank->layers[i].view;
    unsigned full=i%4==3;
    if (!v || v->full_attention!=full) return EINVAL;
    const native_qwen4_attn_projection_view *linear[]={&v->in_proj_qkv,&v->in_proj_z,&v->out_proj};
    const native_qwen4_attn_projection_view *attention[]={&v->q_proj,&v->k_proj,&v->v_proj,&v->o_proj};
    for (unsigned j=0;j<3+full;++j) {
        const native_qwen4_attn_projection_view *p=full?attention[j]:linear[j];
        unsigned output=j==2+full;
        if (p->n!=(output?4096u:2048u) || p->m!=(output?2048u:!j?8192u:full?512u:4096u) ||
            p->lora_rank!=(full || j?16u:0u) || p->row_scale) return EINVAL;
        ++bank->stats.projections;
        if (p->format==NATIVE_QWEN4_SHARED_LM5) {
            if (p->m==512) return ENOTSUP;
            ++bank->stats.lm5_projections;
            continue;
        }
        static const unsigned ids[]={0,10,11,5,6};
        if ((unsigned)p->format>=sizeof(ids)/sizeof(*ids)) return ENOTSUP;
        size_t remaining=budget-bank->stats.buffer_bytes;
        native_qwen4_shared_pack *pack=native_qwen4_attn_pack_create(device,p,luts,remaining);
        if (!pack) return errno?errno:ENOMEM;
        bank->packs[i][j]=pack;
        native_qwen4_attn_stage *stage=&bank->layers[i].stage[j];
        const native_qwen4_shared_pack_view *pv=native_qwen4_shared_pack_get(pack);
        if (!pv || !pv->buffer_bytes || pv->columns!=p->n || pv->total_out!=p->m ||
            pv->n_mats!=1 || pv->fid_mask!=(1u<<ids[p->format])) return EINVAL;
        if (pv->buffer_bytes>remaining) return EFBIG;
        bank->stats.buffer_bytes+=pv->buffer_bytes;
        stage->pack=pv;
        int rc=resolve(bank,stage,device,source,context,error,bytes);
        if (rc) return rc;
    }
    return 0;
}

native_qwen4_attn_bank *native_qwen4_attn_bank_create(void *device,
    const native_qwen4_attn_store *store,size_t layers,
    const native_qwen4_shared_pack_luts *luts,native_qwen4_attn_source_fn source,
    void *context,size_t budget,char *error,size_t error_bytes) {
    if (error && error_bytes) *error=0;
    if (!device || !store || !layers || layers>40 || !luts || !source ||
        !native_qwen4_attn_store_layer(store,(uint32_t)layers-1)) {
        errno=EINVAL;
        return NULL;
    }
    native_qwen4_attn_bank *bank=calloc(1,sizeof(*bank));
    if (!bank) return NULL;
    bank->stats.layers=layers;
    for (uint32_t i=0;i<layers;++i) {
        bank->layers[i].view=native_qwen4_attn_store_layer(store,i);
        int rc=prepare_layer(bank,i,device,luts,source,context,budget,error,error_bytes);
        if (rc) {
            native_qwen4_attn_bank_destroy(bank);
            errno=rc;
            return NULL;
        }
    }
    return bank;
}

const native_qwen4_attn_bank_view *native_qwen4_attn_bank_layer(
    const native_qwen4_attn_bank *bank,uint32_t layer) {
    return bank && layer<bank->stats.layers ? &bank->layers[layer] : NULL;
}

const native_qwen4_attn_bank_stats *native_qwen4_attn_bank_get_stats(
    const native_qwen4_attn_bank *bank) {
    return bank ? &bank->stats : NULL;
}

int native_qwen4_attn_bank_bind(const native_qwen4_attn_bank *bank,native_qwen4_attn_block *block) {
    if (!block) return 0;
    const native_qwen4_attn_bank_view *v=native_qwen4_attn_bank_layer(bank,block->layer);
    if (!v) return 0;
    block->view=v->view;
    memcpy(block->stage,v->stage,sizeof(v->stage));
    return 1;
}
