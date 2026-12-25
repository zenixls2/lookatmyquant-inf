#import <Metal/Metal.h>
#include "native_qwen4_hot_encode.h"
#include "native_qwen4_project_gather.h"
#include <errno.h>

typedef struct {
    void *object;
    uint64_t host,gpu,length;
} region;

static int overlap(uint64_t a,uint64_t b,uint64_t na,uint64_t nb) {
    return a && b && (a<b ? b-a<na : a-b<nb);
}

/* Read-only buffers may overlap one another, but never a writer. */
static int check(id<MTLDevice> device,void *ptr,size_t minimum,
                 region *writers,size_t n,region *add) {
    id<MTLBuffer> b=(__bridge id<MTLBuffer>)ptr;
    if (!b || b.device!=device || b.length<minimum ||
        b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
    region r={.object=ptr,.length=b.length};
    if (@available(macOS 13.0,*)) r.gpu=b.gpuAddress;
    if (b.storageMode==MTLStorageModeShared) {
        r.host=(uintptr_t)b.contents;
        if (!r.host) return 0;
    } else if (b.storageMode!=MTLStorageModePrivate) return 0;
    for (size_t i=0;i<n;++i) {
        region w=writers[i];
        if (r.object==w.object || overlap(r.host,w.host,r.length,w.length) ||
            overlap(r.gpu,w.gpu,r.length,w.length)) return 0;
    }
    if (add) *add=r;
    return 1;
}

static int buffers(id<MTLDevice> device,const native_qwen4_hot_store *store,
    const native_qwen4_cold_chain *c,const native_qwen4_project_arena *a,
    size_t slots,size_t n,size_t rows,void *input,void *gu_in,
    const native_qwen4_cold_scratch *s,void *routes) {
    region writers[8+10*NATIVE_QWEN4_ROWS];
    void *out[]={gu_in,s->gu_raw,s->gu_rot,s->mid,s->dn_in,s->dn_raw,s->dn_rot,routes};
    size_t bytes[]={4096*n,4096*n,2048*n,1024*n,1024*n,8192*n,8192*n,65536*rows};
    size_t k=0;
    for (;k<8;++k)
        if (!check(device,out[k],bytes[k],writers,k,&writers[k])) return 0;
    // Check active slots first, then protect every outstanding arena reader.
    for (size_t step=0;step<a->capacity;++step) {
        size_t i=(a->used+step)%a->capacity;
        for (unsigned j=0;j<5;++j) {
            region m;
            if (!check(device,a->slots[i].buffers[j],j==4?16:32,writers,k,&m) ||
                !m.host || m.host%4) return 0;
            if (step<slots) writers[k++]=m;
        }
    }
    if (!check(device,input,4096*rows,writers,k,NULL)) return 0;
    for (unsigned j=0;j<7;++j)
        if (!check(device,c->gu_luts[j],2,writers,k,NULL) ||
            !check(device,c->dn_luts[j],2,writers,k,NULL)) return 0;
    // Even another layer's signs/slab must never become scratch or metadata.
    const native_qwen4_hot_stats *stats=native_qwen4_hot_store_stats(store);
    for (unsigned i=0;i<stats->layers;++i) {
        const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(store,i);
        if (!check(device,v->gu_s_in,2048,writers,k,NULL) ||
            (v->slab_bytes && !check(device,v->slab,v->slab_bytes,writers,k,NULL))) return 0;
    }
    return 1;
}

// Put pairs first so no pair straddles an eight-route scratch boundary.
// Keep original token/scatter destinations for GU input and final reduction.
static void pair_jobs(native_qwen4_route_job *jobs,size_t n,const uint32_t *experts) {
    native_qwen4_route_job ordered[NATIVE_QWEN4_ROUTES];
    uint32_t paired=0;
    size_t dst=0;
    for (size_t i=0;i<n;++i) {
        if (paired&(1u<<i)) continue;
        for (size_t j=i+1;j<n;++j) {
            if ((paired&(1u<<j)) || experts[jobs[i].scatter]!=experts[jobs[j].scatter]) continue;
            ordered[dst++]=jobs[i];
            ordered[dst++]=jobs[j];
            paired|=(1u<<i)|(1u<<j);
            break;
        }
    }
    for (size_t i=0;i<n;++i) if (!(paired&(1u<<i))) ordered[dst++]=jobs[i];
    memcpy(jobs,ordered,n*sizeof(*jobs));
}

static int gather_chunk(const native_qwen4_cold_chain *c,const native_qwen4_hot_view *v,
    void *command,const native_qwen4_route_job *jobs,size_t n,size_t rows,
    const uint32_t *experts,void *gu_in,const native_qwen4_cold_scratch *s,void *routes) {
    uint32_t ids[8];
    for (size_t i=0;i<n;++i) ids[i]=experts[jobs[i].scatter];
    return q4_project_gather(c->gu,command,0,rows>1,ids,n,gu_in,v->slab,v->gu_s_in,
               c->gu_luts,s->gu_raw) &&
        native_qwen4_rotate_encode(c->rotate,command,NATIVE_QWEN4_GU_OUT,
            jobs,n,v->gu_disabled,s->gu_raw,v->slab,s->gu_rot) &&
        native_qwen4_swiglu_encode(c->swiglu,command,s->gu_rot,s->mid,n) &&
        native_qwen4_rotate_encode(c->rotate,command,NATIVE_QWEN4_DN_IN,
            jobs,n,0,s->mid,v->slab,s->dn_in) &&
        q4_project_gather(c->dn,command,1,rows>1,ids,n,s->dn_in,v->slab,v->gu_s_in,
            c->dn_luts,s->dn_raw) &&
        native_qwen4_rotate_encode(c->rotate,command,NATIVE_QWEN4_DN_OUT,
            jobs,n,v->dn_disabled,s->dn_raw,v->slab,s->dn_rot) &&
        native_qwen4_scatter_encode(c->scatter,command,s->dn_rot,routes,jobs,n,rows);
}

int native_qwen4_hot_encode(const native_qwen4_hot_store *store,uint32_t layer,
    const uint32_t *experts,size_t count,size_t rows,native_qwen4_gu_input *gu,
    const native_qwen4_cold_chain *c,native_qwen4_project_arena *a,
    void *command,void *input,void *gu_in,const native_qwen4_cold_scratch *s,
    void *routes,uint32_t *hot_mask) {
    const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(store,layer);
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (!v || !experts || !hot_mask || !rows || rows>NATIVE_QWEN4_ROWS ||
        count!=rows*NATIVE_QWEN4_TOPK || !cb.device ||
        cb.status!=MTLCommandBufferStatusNotEnqueued ||
        (v->gu_disabled&~0x30u) || (v->dn_disabled&~0x70u)) return EINVAL;
    native_qwen4_route_job jobs[NATIVE_QWEN4_ROUTES];
    uint32_t mask=0;
    size_t n=0;
    for (unsigned j=0;j<count;++j) {
        int rc=native_qwen4_hot_store_job(store,layer,experts[j],j,rows,&jobs[n]);
        if (rc==ENOENT) continue;
        if (rc) return rc;
        mask|=1u<<j;
        ++n;
    }
    if (!n) { *hot_mask=0; return 0; }
    if (!gu || !c || !c->gu || !c->dn || !c->rotate || !c->swiglu ||
        !c->scatter || !c->groups || !a || !a->slots || !s ||
        a->capacity>SIZE_MAX/sizeof(*a->slots)) return EINVAL;
    int gather=q4_gather_enabled(rows>1);
    size_t slots=gather?0:2*((n+7)/8);
    if (a->used>a->capacity || slots>a->capacity-a->used) return ENOSPC;
    if (!buffers(cb.device,store,c,a,slots,n<8?n:8,rows,input,gu_in,s,routes))
        return EINVAL;
    if (gather && rows>1) pair_jobs(jobs,n,experts);
    for (size_t i=0;i<n;i+=8) {
        size_t width=n-i<8?n-i:8;
        if (!native_qwen4_gu_input_encode(gu,command,jobs+i,width,rows,
                                          input,v->gu_s_in,gu_in)) return EIO;
        if (gather) {
            if (!gather_chunk(c,v,command,jobs+i,width,rows,experts,gu_in,s,routes)) return EIO;
            continue;
        }
        int rc=native_qwen4_cold_encode(c,a,command,jobs+i,width,rows,gu_in,
            v->slab,s,routes,v->gu_disabled,v->dn_disabled);
        if (rc) return rc;
    }
    *hot_mask=mask;
    return 0;
}
