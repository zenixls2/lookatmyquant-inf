#import <Metal/Metal.h>
#include "native_qwen4_shared_pack.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

// All unused table slots share one half. Own each allocated buffer once.
enum { Codes=1, Scales=2, Levels=3, Dims=4, Dummy=5, RTR3=10, RTR4=11, Meta=12 };
static const unsigned slots[]={Codes,Scales,Levels,Dims,Dummy,RTR3,RTR4,Meta};

struct native_qwen4_shared_pack {
    native_qwen4_shared_pack_view view;
};

static BOOL valid(id<MTLDevice> device,void *handle,size_t length) {
    id<MTLBuffer> b=(__bridge id<MTLBuffer>)handle;
    return b && b.device==device && b.length==length &&
        b.storageMode==MTLStorageModeShared &&
        b.hazardTrackingMode==MTLHazardTrackingModeTracked && b.contents;
}

static void *contents(void *handle) {
    return [(__bridge id<MTLBuffer>)handle contents];
}

static native_qwen4_shared_pack *fail(native_qwen4_shared_pack *p,int code) {
    native_qwen4_shared_pack_destroy(p);
    errno=code;
    return NULL;
}

static native_qwen4_shared_pack *build(void *device,
    const native_qwen4_shared_projection_view *const projections[],size_t count,
    const native_qwen4_shared_pack_luts *luts,size_t budget,BOOL attention) {
    if (!device || !projections || !count || count>2 || !luts) return fail(NULL,EINVAL);
    id<MTLDevice> d=(__bridge id<MTLDevice>)device;
    uint32_t dims[2][8],words=0,levels=0,rows=0,mask=0;
    void *tables[2];
    for (unsigned i=0;i<count;++i) {
        const native_qwen4_shared_projection_view *v=projections[i];
        if (!v) return fail(NULL,EINVAL);
        unsigned fid,bits;
        switch (v->format) {
            case NATIVE_QWEN4_SHARED_LM6: fid=10; bits=6; tables[i]=luts->lm6; break;
            case NATIVE_QWEN4_SHARED_LM8: fid=11; bits=8; tables[i]=luts->lm8; break;
            case NATIVE_QWEN4_SHARED_RTR3: fid=5; bits=3; tables[i]=luts->rtr3; break;
            case NATIVE_QWEN4_SHARED_RTR4: fid=6; bits=4; tables[i]=luts->rtr4; break;
            default: return fail(NULL,ENOTSUP);
        }
        BOOL shape=attention ?
            ((v->n==2048 && (v->m==512 || v->m==4096 || v->m==8192)) ||
             (v->n==4096 && v->m==2048)) :
            ((v->m==512 && v->n==2048) || (count==1 && v->m==2048 && v->n==512));
        if (!shape || v->block_scales || v->outer || v->s_blk || v->row_scale)
            return fail(NULL,EINVAL);
        // Linear QKV has no LoRA; full-attention Q of the same shape has rank 16.
        if (attention && v->m==8192 && !v->lora_rank) {
            if (v->lora_a || v->lora_b) return fail(NULL,EINVAL);
        } else if (v->lora_rank!=16 || !valid(d,v->lora_a,32*v->n) ||
                   !valid(d,v->lora_b,32*v->m)) return fail(NULL,EINVAL);
        unsigned wpr=v->n*bits/32,nlevels=bits>=6?1u<<bits:0;
        unsigned entries=nlevels?nlevels:4096;
        if (!valid(d,v->codes,4*v->m*wpr) || !valid(d,v->scales,2*v->m) ||
            !valid(d,v->s_in,v->n) || !valid(d,v->lut,4*entries) ||
            !valid(d,tables[i],2*entries)) return fail(NULL,EINVAL);
        // DenseStage offsets are in uint words, half scales, half levels and rows.
        const uint32_t entry[]={fid,v->m,wpr,words,rows,levels,rows,i};
        memcpy(dims[i],entry,sizeof(entry));
        words+=v->m*wpr;
        rows+=v->m;
        levels+=nlevels;
        mask|=1u<<fid;
    }
    const uint32_t meta[]={rows,(uint32_t)count,160};
    const size_t sizes[13]={[Codes]=4*(words+4),[Scales]=2*rows,[Levels]=2*(levels?levels:512),
        [Dims]=count*sizeof(dims[0]),[Dummy]=2,[Meta]=sizeof(meta),
        [RTR3]=(mask&(1u<<5))?8192:0,[RTR4]=(mask&(1u<<6))?8192:0};
    size_t total=0;
    for (size_t i=0;i<sizeof(slots)/sizeof(*slots);++i) {
        size_t length=sizes[slots[i]];
        if (length>d.maxBufferLength || length>budget-total) return fail(NULL,EFBIG);
        total+=length;
    }
    native_qwen4_shared_pack *p=calloc(1,sizeof(*p));
    if (!p) return fail(NULL,ENOMEM);
    p->view=(native_qwen4_shared_pack_view){.columns=projections[0]->n,.fid_mask=mask,
        .n_mats=(uint32_t)count,.total_out=rows,.buffer_bytes=total};
    void **inputs=p->view.inputs;
    for (size_t i=0;i<sizeof(slots)/sizeof(*slots);++i) {
        unsigned slot=slots[i];
        if (!sizes[slot]) continue;
        id<MTLBuffer> b=[d newBufferWithLength:sizes[slot]
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        if (!b) return fail(p,ENOMEM);
        inputs[slot]=(__bridge_retained void *)b;
        if (!valid(d,inputs[slot],sizes[slot])) return fail(p,EINVAL);
    }
    for (unsigned i=Dummy+1;i<Meta;++i) if (!inputs[i]) inputs[i]=inputs[Dummy];
    memset(contents(inputs[Dummy]),0,sizes[Dummy]);
    if (sizes[RTR3]) memcpy(contents(inputs[RTR3]),contents(luts->rtr3),sizes[RTR3]);
    if (sizes[RTR4]) memcpy(contents(inputs[RTR4]),contents(luts->rtr4),sizes[RTR4]);
    if (!levels) memset(contents(inputs[Levels]),0,sizes[Levels]);
    memcpy(contents(inputs[Dims]),dims,sizes[Dims]);
    memcpy(contents(inputs[Meta]),meta,sizes[Meta]);
    uint32_t *codes=contents(inputs[Codes]);
    uint16_t *scales=contents(inputs[Scales]),*values=contents(inputs[Levels]);
    for (unsigned i=0;i<count;++i) {
        const native_qwen4_shared_projection_view *v=projections[i];
        const uint32_t *a=dims[i];
        memcpy(codes+a[3],contents(v->codes),4*v->m*a[2]);
        memcpy(scales+a[4],contents(v->scales),2*v->m);
        if (a[0]>=10) memcpy(values+a[5],contents(tables[i]),2*(a[0]==10?64:256));
    }
    memset(codes+words,0,4*sizeof(*codes)); // one read-ahead tail after all matrices
    return p;
}

static native_qwen4_shared_pack *create_pack(void *device,
    const native_qwen4_shared_projection_view *const projections[],size_t count,
    const native_qwen4_shared_pack_luts *luts,size_t budget,BOOL attention) {
    // Drain temporary references from MTLBuffer.contents before returning,
    // including buffers released after partial allocation failures.
    native_qwen4_shared_pack *p;
    int error;
    @autoreleasepool {
        p=build(device,projections,count,luts,budget,attention);
        error=errno;
    }
    if (!p) errno=error;
    return p;
}

native_qwen4_shared_pack *native_qwen4_shared_pack_create(void *device,
    const native_qwen4_shared_projection_view *const projections[],size_t count,
    const native_qwen4_shared_pack_luts *luts,size_t budget) {
    return create_pack(device,projections,count,luts,budget,NO);
}

native_qwen4_shared_pack *native_qwen4_attn_pack_create(void *device,
    const native_qwen4_shared_projection_view *projection,
    const native_qwen4_shared_pack_luts *luts,size_t budget) {
    return create_pack(device,&projection,1,luts,budget,YES);
}

const native_qwen4_shared_pack_view *native_qwen4_shared_pack_get(const native_qwen4_shared_pack *p) {
    return p ? &p->view : NULL;
}

void native_qwen4_shared_pack_destroy(native_qwen4_shared_pack *p) {
    if (!p) return;
    for (size_t i=0;i<sizeof(slots)/sizeof(*slots);++i) {
        unsigned slot=slots[i];
        if (slot==RTR3 && !(p->view.fid_mask&(1u<<5))) continue;
        if (slot==RTR4 && !(p->view.fid_mask&(1u<<6))) continue;
        (void)(__bridge_transfer id)p->view.inputs[slot];
    }
    free(p);
}
