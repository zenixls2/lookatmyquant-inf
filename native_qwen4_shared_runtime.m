#import <Metal/Metal.h>
#include "native_qwen4_shared_runtime.h"
#include "native_qwen4_shared_bind.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

enum { GU, MID, DOWN, DX, GU_ROT, GU_RAW, DN_ROT, DN_RAW, NV_ROT, LM5_ROT, SLOTS };
typedef struct {
    const native_qwen4_shared_pack_view *key;
    native_qwen4_shared_dense *pipeline;
} dense_entry;

struct native_qwen4_shared_runtime {
    native_qwen4_shared_runtime_stats stats;
    native_qwen4_shared_bank *bank;
    native_qwen4_shared_block block;
    native_qwen4_shared_pair pairs[40];
    dense_entry dense[80]; /* at most two new keys per layer */
    native_qwen4_gu_input *gu_input,*down_input;
    native_qwen4_shared_nv_context nv;
    native_qwen4_shared_lm5_context lm5;
    __strong id<MTLBuffer> buffers[SLOTS];
};

void native_qwen4_shared_runtime_destroy(native_qwen4_shared_runtime *s) {
    if (!s) return;
    for (size_t i=0;i<s->stats.dense_pipelines;++i)
        native_qwen4_shared_dense_destroy(s->dense[i].pipeline);
    native_qwen4_shared_lm5_destroy(s->lm5.stage);
    native_qwen4_shared_nv_destroy(s->nv.state);
    native_qwen4_gu_input_destroy(s->gu_input);
    native_qwen4_gu_input_destroy(s->down_input);
    native_qwen4_shared_post_destroy(s->block.apply.post);
    native_qwen4_shared_gate_destroy(s->block.chain.gate);
    native_qwen4_swiglu_destroy(s->block.chain.swiglu);
    native_qwen4_shared_bank_destroy(s->bank);
    for (unsigned i=0;i<SLOTS;++i) s->buffers[i]=nil;
    free(s);
}

static int resolve(native_qwen4_shared_runtime *s,void *device,
    const native_qwen4_shared_sources *src,const native_qwen4_shared_pack *pack,
    native_qwen4_shared_linear *stage,char *error,size_t bytes) {
    const native_qwen4_shared_pack_view *v=native_qwen4_shared_pack_get(pack);
    if (!v) return EINVAL;
    for (size_t i=0;i<s->stats.dense_pipelines;++i) {
        const native_qwen4_shared_pack_view *k=s->dense[i].key;
        if (v->columns==k->columns && v->fid_mask==k->fid_mask && v->n_mats==k->n_mats) {
            stage->pipeline=s->dense[i].pipeline;
            return 0;
        }
    }
    const char *text=src->dense(src->context,v->columns,v->fid_mask,v->n_mats);
    char header[64];
    snprintf(header,sizeof(header),"// qwen4_shared_v1 %u %u %u\n",
             v->columns,v->fid_mask,v->n_mats);
    if (!text || strncmp(text,header,strlen(header))) {
        if (error && bytes) snprintf(error,bytes,"expected dense source: %s",header);
        return text?EINVAL:ENOENT;
    }
    stage->pipeline=native_qwen4_shared_dense_create(device,text,error,bytes);
    if (!stage->pipeline) return EIO;
    s->dense[s->stats.dense_pipelines++]=(dense_entry){v,stage->pipeline};
    return 0;
}

static int prepare(native_qwen4_shared_runtime *s,void *device,
    const native_qwen4_shared_store *store,size_t layers,
    const native_qwen4_shared_pack_luts *luts,const native_qwen4_shared_sources *src,
    size_t budget,char *error,size_t bytes) {
    if (!device || !store || !layers || layers>40 || !luts || !src || !src->dense ||
        !src->gu_input || !src->swiglu || !src->shared_post || !src->shared_gate) return EINVAL;
    id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
    BOOL nv=NO,lm5=NO;
    for (uint32_t i=0;i<layers;++i) {
        const native_qwen4_shared_view *v=native_qwen4_shared_store_layer(store,i);
        if (!v || ((__bridge id<MTLBuffer>)v->shared_gate_w).device!=dev) return EINVAL;
        nv|=v->gate.format==NATIVE_QWEN4_SHARED_NVFP4R;
        lm5|=v->up.format==NATIVE_QWEN4_SHARED_LM5;
    }
    if ((nv && !src->shared_nv) ||
        (lm5 && ((__bridge id<MTLLibrary>)src->lm5_library).device!=dev)) return EINVAL;

    const size_t lengths[SLOTS]={
        [GU]=2048,[MID]=1024,[DOWN]=4096,[DX]=64,
        [GU_ROT]=8192,[GU_RAW]=4096,[DN_ROT]=1024,[DN_RAW]=8192,
        [NV_ROT]=nv?8192:0,[LM5_ROT]=lm5?4096:0
    };
    s->stats.layers=layers;
    for (unsigned i=0;i<SLOTS;++i) {
        if (lengths[i]>dev.maxBufferLength) return EFBIG;
        s->stats.scratch_bytes+=lengths[i];
    }
    if (budget<s->stats.scratch_bytes) return EFBIG;
    s->bank=native_qwen4_shared_bank_create(device,store,layers,luts,budget-s->stats.scratch_bytes);
    if (!s->bank) return errno;
    s->stats.bank_bytes=native_qwen4_shared_bank_get_stats(s->bank)->buffer_bytes;
    s->stats.buffer_bytes=s->stats.bank_bytes+s->stats.scratch_bytes;
    void *scratch[SLOTS]={0};
    for (unsigned i=0;i<SLOTS;++i) {
        if (!lengths[i]) continue;
        id<MTLBuffer> b=[dev newBufferWithLength:lengths[i]
            options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
        if (!b) return ENOMEM;
        if (b.device!=dev || b.length!=lengths[i] || b.storageMode!=MTLStorageModePrivate ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return EIO;
        s->buffers[i]=b;
        scratch[i]=(__bridge void *)b;
    }
    native_qwen4_shared_chain *chain=&s->block.chain;
    chain->gu=scratch[GU];
    chain->mid=scratch[MID];
    chain->down=scratch[DOWN];
    s->block.apply=(native_qwen4_shared_apply){store,s->pairs,layers,NULL,scratch[DX]};
    s->gu_input=native_qwen4_gu_input_create(device,src->gu_input,error,bytes);
    if (!s->gu_input) return EIO;
    s->down_input=native_qwen4_shared_down_input_create(device,src->gu_input,error,bytes);
    if (!s->down_input) return EIO;
    chain->swiglu=native_qwen4_swiglu_create(device,src->swiglu,error,bytes);
    if (!chain->swiglu) return EIO;
    chain->gate=native_qwen4_shared_gate_create(device,src->shared_gate,error,bytes);
    if (!chain->gate) return EIO;
    s->block.apply.post=native_qwen4_shared_post_create(device,src->shared_post,error,bytes);
    if (!s->block.apply.post) return EIO;
    if (nv) {
        s->nv.rotated=scratch[NV_ROT];
        s->nv.state=native_qwen4_shared_nv_create(device,src->shared_nv,error,bytes);
        if (!s->nv.state) return EIO;
    }
    if (lm5) {
        s->lm5.rotated=scratch[LM5_ROT];
        s->lm5.stage=native_qwen4_shared_lm5_create(src->lm5_library,s->gu_input,error,bytes);
        if (!s->lm5.stage) return EIO;
    }
    for (uint32_t i=0;i<layers;++i) {
        const native_qwen4_shared_bank_view *v=native_qwen4_shared_bank_layer(s->bank,i);
        native_qwen4_shared_pair *pair=&s->pairs[i];
        pair->gu.rotation=s->gu_input;
        pair->gu.rotated=scratch[GU_ROT];
        pair->gu.raw=scratch[GU_RAW];
        pair->down.rotation=s->down_input;
        pair->down.rotated=scratch[DN_ROT];
        pair->down.raw=scratch[DN_RAW];
        int rc=resolve(s,device,src,v->gu,&pair->gu,error,bytes);
        if (!rc) rc=resolve(s,device,src,v->down,&pair->down,error,bytes);
        if (rc) return rc;
    }
    return native_qwen4_shared_bind(s->pairs,layers,s->bank,&s->nv,&s->lm5)?0:EINVAL;
}

native_qwen4_shared_runtime *native_qwen4_shared_runtime_create(void *device,
    const native_qwen4_shared_store *store,size_t layers,
    const native_qwen4_shared_pack_luts *luts,const native_qwen4_shared_sources *sources,
    size_t budget,char *error,size_t bytes) {
    if (error && bytes) error[0]=0;
    native_qwen4_shared_runtime *s=calloc(1,sizeof(*s));
    int rc;
    @autoreleasepool {
        rc=s?prepare(s,device,store,layers,luts,sources,budget,error,bytes):ENOMEM;
        if (rc) native_qwen4_shared_runtime_destroy(s);
    }
    if (!rc) return s;
    if (error && bytes && !error[0]) snprintf(error,bytes,"shared runtime: %s",strerror(rc));
    errno=rc;
    return NULL;
}

const native_qwen4_shared_runtime_stats *native_qwen4_shared_runtime_get_stats(
    const native_qwen4_shared_runtime *s) {
    return s?&s->stats:NULL;
}

int native_qwen4_shared_runtime_encode(void *context,void *command,
    uint32_t layer,void *x,void *shared) {
    native_qwen4_shared_runtime *s=context;
    return s && native_qwen4_shared_block_encode(&s->block,command,layer,x,shared);
}
