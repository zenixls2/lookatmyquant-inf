#import <Metal/Metal.h>
#include "native_qwen4_moe_submit.h"
#include "native_qwen4_profile.h"
#include <errno.h>
#include <stdlib.h>
#include <stdio.h>
#include "native_qwen4_project_gather.h"

struct native_qwen4_moe_submitter {
    __strong id<MTLCommandQueue> queue;
    __strong id<MTLCommandBuffer> pending; /* hot or reduction */
    native_qwen4_project_arena *active;
    native_qwen4_cold_submitter *cold;
    int cold_pending;
    int device_reported;
    const native_qwen4_index *index;
    const native_qwen4_hot_store *store;
#if NATIVE_QWEN4_PROFILE
    int pending_t1;
    native_qwen4_timer hot_encode,hot_wait,cold_stage_submit_wait,reduce_encode,reduce_wait;
#endif
};

native_qwen4_moe_submitter *native_qwen4_moe_submit_create(void *queue,
    const native_qwen4_index *index,const native_qwen4_hot_store *store,
    size_t budget,unsigned workers) {
    const native_qwen4_archive *a=native_qwen4_index_archive(index);
    const native_qwen4_hot_stats *stats=native_qwen4_hot_store_stats(store);
    if (!queue || !a || !stats || stats->layers>a->files) { errno=EINVAL; return NULL; }
    native_qwen4_moe_submitter *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->cold=native_qwen4_cold_submit_create(queue,a,budget,workers);
    if (!s->cold) { free(s); return NULL; }
    s->queue=(__bridge id<MTLCommandQueue>)queue;
    s->index=index;
    s->store=store;
    return s;
}

int native_qwen4_moe_submit_stats(const native_qwen4_moe_submitter *s,
    native_qwen4_cold_stats *stats) {
    if (!s || !stats) { errno=EINVAL; return 0; }
    return native_qwen4_cold_submit_stats(s->cold,stats);
}

static int wait_command(native_qwen4_moe_submitter *s) {
    if (!s->pending) return 0;
    Q4_START(wait,s->pending_t1);
    [s->pending waitUntilCompleted];
#if NATIVE_QWEN4_PROFILE
    if (s->active) Q4_END(wait,s->hot_wait);
    else Q4_END(wait,s->reduce_wait);
#endif
    MTLCommandBufferStatus status=s->pending.status;
    if (status!=MTLCommandBufferStatusCompleted && status!=MTLCommandBufferStatusError)
        return EBUSY;
    s->pending=nil;
    if (s->active) native_qwen4_project_after_fence(s->active);
    s->active=NULL;
    return status==MTLCommandBufferStatusCompleted ? 0 : EIO;
}

int native_qwen4_moe_submit_drain(native_qwen4_moe_submitter *s) {
    if (!s) { errno=EINVAL; return 0; }
    int rc=wait_command(s);
    if (s->cold_pending) {
        // The public cold retry fences the previous command first. An empty
        // all-hot layout then performs no staging, encoding or submission.
        native_qwen4_route_layout empty={0};
        for (unsigned i=0;i<8;++i) empty.keys[i]=UINT32_MAX;
        if (native_qwen4_cold_submit_run(s->cold,&empty,1,NULL)) s->cold_pending=0;
        else if (!rc || errno==EBUSY) rc=errno;
    }
    if (rc) errno=rc;
    return !rc;
}

int native_qwen4_moe_submit_destroy(native_qwen4_moe_submitter *s) {
    if (!native_qwen4_moe_submit_drain(s) || !native_qwen4_cold_submit_destroy(s->cold))
        return 0;
    Q4_REPORT(s,hot_encode);
    Q4_REPORT(s,hot_wait);
    Q4_REPORT(s,cold_stage_submit_wait);
    Q4_REPORT(s,reduce_encode);
    Q4_REPORT(s,reduce_wait);
    s->queue=nil;
    free(s);
    return 1;
}

typedef struct { void *ptr; uint64_t host,gpu,bytes; } span;

static int overlap(uint64_t a,uint64_t b,uint64_t na,uint64_t nb) {
    return a && b && (a<b ? b-a<na : a-b<nb);
}

static int check(id<MTLDevice> d,void *ptr,size_t bytes,span *writes,size_t n,span *add) {
    id<MTLBuffer> b=(__bridge id<MTLBuffer>)ptr;
    if (!b || b.device!=d || b.length<bytes ||
        b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
    span r={.ptr=ptr,.bytes=b.length};
    if (@available(macOS 13.0,*)) r.gpu=b.gpuAddress;
    if (b.storageMode==MTLStorageModeShared) {
        r.host=(uintptr_t)b.contents;
        if (!r.host) return 0;
    } else if (b.storageMode!=MTLStorageModePrivate) return 0;
    for (size_t i=0;i<n;++i) {
        span w=writes[i];
        if (ptr==w.ptr || overlap(r.host,w.host,r.bytes,w.bytes) ||
            overlap(r.gpu,w.gpu,r.bytes,w.bytes)) return 0;
    }
    if (add) *add=r;
    return 1;
}

// Validate the union: neither individual encoder sees the other arena,
// reduction inputs, or (for all-cold calls) all persistent resident layers.
static int resources(native_qwen4_moe_submitter *s,const native_qwen4_moe_batch *b,size_t rows) {
    id<MTLDevice> d=s->queue.device;
    const native_qwen4_cold_scratch *p=&b->scratch;
    void *out[]={b->gu_in,p->gu_raw,p->gu_rot,p->mid,p->dn_in,p->dn_raw,p->dn_rot,
                 b->routes,b->output};
    size_t bytes[]={32768,32768,16384,8192,8192,65536,65536,65536*rows,4096*rows};
    span writes[9+2*8*5];
    size_t n=0;
    for (;n<9;++n)
        if (!check(d,out[n],bytes[n],writes,n,&writes[n])) return EINVAL;
    const native_qwen4_project_arena *arenas[]={b->hot,b->cold};
    for (unsigned i=0;i<2;++i) {
        const native_qwen4_project_arena *a=arenas[i];
        if (!a || !a->slots || !a->capacity || a->capacity>8) return EINVAL;
        if (a->used) return EBUSY;
        for (size_t j=0;j<a->capacity;++j)
            for (unsigned k=0;k<5;++k) {
                if (!check(d,a->slots[j].buffers[k],k==4?16:32,writes,n,&writes[n]) ||
                    !writes[n].host || writes[n].host%4) return EINVAL;
                ++n;
            }
    }
    if (!check(d,b->x,4096*rows,writes,n,NULL) ||
        !check(d,b->shared,4096*rows,writes,n,NULL) ||
        !check(d,b->top_w,32*rows,writes,n,NULL)) return EINVAL;
    for (unsigned i=0;i<7;++i)
        if (!check(d,b->chain->gu_luts[i],2,writes,n,NULL) ||
            !check(d,b->chain->dn_luts[i],2,writes,n,NULL)) return EINVAL;
    for (unsigned i=0;i<native_qwen4_hot_store_stats(s->store)->layers;++i) {
        const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(s->store,i);
        if (!check(d,v->gu_s_in,2048,writes,n,NULL) ||
            (v->slab_bytes && !check(d,v->slab,v->slab_bytes,writes,n,NULL))) return EINVAL;
    }
    return 0;
}

#ifndef NATIVE_QWEN4_T1_REDUCE_TAIL
#define NATIVE_QWEN4_T1_REDUCE_TAIL 0
#endif

static int reduce_tail(void *cb,const void *context) {
    const native_qwen4_moe_batch *b=context;
    return native_qwen4_reduce_encode(b->reduce,cb,b->routes,b->top_w,b->shared,b->output,1);
}

#if NATIVE_QWEN4_PROFILE
typedef struct {
    const native_qwen4_moe_batch *batch;
    native_qwen4_timer *timer;
} profiled_tail;

static int profile_reduce_tail(void *cb,const void *context) {
    const profiled_tail *p=context;
    Q4_START(start,1);
    int ok=reduce_tail(cb,p->batch);
    Q4_END(start,*p->timer);
    return ok;
}
#endif

#ifdef NATIVE_QWEN4_STANDALONE
int q4_device_begin(native_qwen4_moe_submitter *s,uint32_t layer,void *ids,
                    const native_qwen4_moe_batch *b) {
    const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(s->store,layer);
    if (!v || s->pending || s->cold_pending) { errno=EINVAL; return 0; }
    if (!v->count) return 1;
    int rc=resources(s,b,1);
    if (rc) { errno=rc; return 0; }
    const native_qwen4_cold_chain *c=b->chain;
    const native_qwen4_cold_scratch *p=&b->scratch;
    native_qwen4_route_job jobs[8]={0};
    for (unsigned i=0;i<8;i++) jobs[i].scatter=i;
    Q4_START(start,1);
    id<MTLCommandBuffer> hot=[s->queue commandBuffer];
    void *cmd=(__bridge void *)hot,*signs=v->gu_s_in,*slab=v->slab;
    // Preserve original top-k slots. The final rotation writes resident routes
    // directly; the cold scatter owns every remaining slot on this same queue.
    if (!hot || !native_qwen4_gu_input_encode(b->gu_input,cmd,jobs,8,1,b->x,signs,b->gu_in) ||
        !q4_project_device(c->gu,cmd,0,ids,b->gu_in,slab,signs,c->gu_luts,p->gu_raw) ||
        !q4_rotate_device(c->rotate,cmd,NATIVE_QWEN4_GU_OUT,ids,signs,p->gu_raw,slab,p->gu_rot) ||
        !native_qwen4_swiglu_encode(c->swiglu,cmd,p->gu_rot,p->mid,8) ||
        !q4_rotate_device(c->rotate,cmd,NATIVE_QWEN4_DN_IN,ids,signs,p->mid,slab,p->dn_in) ||
        !q4_project_device(c->dn,cmd,1,ids,p->dn_in,slab,signs,c->dn_luts,p->dn_raw) ||
        !q4_rotate_device(c->rotate,cmd,NATIVE_QWEN4_DN_OUT,ids,signs,p->dn_raw,slab,b->routes)) {
        errno=EIO;
        return 0;
    }
#if NATIVE_QWEN4_PROFILE
    s->pending_t1=1;
#endif
    s->pending=hot;
    s->active=b->hot;
    [hot commit];
    Q4_END(start,s->hot_encode);
    return 1;
}
#endif

static int run(native_qwen4_moe_submitter *s,uint32_t layer,const uint32_t *ids,
               size_t count,size_t rows,const native_qwen4_moe_batch *b,int device) {
    const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(s->store,layer);
    uint32_t gu,dn;
    if (!v || !ids || !rows || rows>4 || count!=8*rows || !b || !b->chain ||
        !b->gu_input || !b->reduce ||
        !native_qwen4_index_rotation_masks(s->index,layer,&gu,&dn) ||
        gu!=v->gu_disabled || dn!=v->dn_disabled) return EINVAL;
    int rc=device && v->count ? 0 : resources(s,b,rows);
    if (rc) return rc;
    native_qwen4_cold_stats stats;
    if (!native_qwen4_cold_submit_stats(s->cold,&stats)) return errno;
    uint32_t mask;
    // Release an empty recording before requesting another command on a
    // bounded queue. Only a nonempty recording can survive this pool.
    id<MTLCommandBuffer> hot=nil;
#if NATIVE_QWEN4_PROFILE
    s->pending_t1=rows==1;
    profiled_tail timing={b,&s->reduce_encode};
    native_qwen4_tail_fn encode_tail=profile_reduce_tail;
    const void *tail_context=&timing;
#else
    native_qwen4_tail_fn encode_tail=reduce_tail;
    const void *tail_context=b;
#endif
    if (device) {
        // The CPU still owns cold staging and validates its partition against
        // the very same immutable plan from which the GPU maps were built.
        mask=0;
        for (unsigned j=0;j<8;++j) {
            native_qwen4_route_job job;
            int lookup=native_qwen4_hot_store_job(s->store,layer,ids[j],j,1,&job);
            if (!lookup) mask|=1u<<j;
            else if (lookup!=ENOENT) return lookup;
        }
    } else @autoreleasepool {
        id<MTLCommandBuffer> cb=[s->queue commandBuffer];
        if (!cb) return EIO;
        Q4_START(encode,rows==1);
        rc=native_qwen4_hot_encode(s->store,layer,ids,count,rows,b->gu_input,b->chain,
            b->hot,(__bridge void *)cb,b->x,b->gu_in,&b->scratch,b->routes,&mask);
        Q4_END(encode,s->hot_encode);
        if (!rc && mask) hot=cb;
    }
    uint8_t flags[NATIVE_QWEN4_ROUTES];
    for (unsigned j=0;!rc && j<count;++j) {
        native_qwen4_expert e;
        flags[j]=(mask>>j)&1u;
        // route_keys skips hot IDs, so reject a hot hit in the cold index.
        if (flags[j] && native_qwen4_index_lookup(s->index,layer,ids[j],&e)) rc=EINVAL;
    }
    native_qwen4_route_layout layout;
    if (!rc) rc=native_qwen4_route_keys(s->index,layer,ids,flags,count,rows,&stats,&layout);
    for (unsigned i=0;!rc && i<layout.plan.batches;++i) {
        unsigned jobs=layout.plan.job_offset[i+1]-layout.plan.job_offset[i];
        if (2*((jobs+7)/8)>b->cold->capacity) rc=ENOSPC;
    }
    // A single T1 batch has at most eight jobs, hence one scatter encoder.
    // Tracked buffers on this serial queue order hot writes before cold reads.
    int tail=!rc && NATIVE_QWEN4_T1_REDUCE_TAIL && rows==1 && layout.plan.batches<=1;
    if (tail && device && !layout.plan.unique) tail=0; // hot already committed
    if (tail && !layout.plan.unique && !encode_tail((__bridge void *)hot,tail_context)) rc=EIO;
    if (rc) {
        // Empty on entry, never committed: discard the entire recording.
        hot=nil;
        native_qwen4_project_after_fence(b->hot);
        return rc;
    }
    if (hot) {
        s->pending=hot;
        s->active=b->hot;
        [hot commit];
    }
    native_qwen4_cold_batch cold={b->chain,b->gu_input,b->cold,b->scratch,
        b->x,v->gu_s_in,b->gu_in,b->routes,gu,dn};
    // The cold API includes staging, encoding (possibly reduce_tail) and its fence.
    Q4_START(cold_start,rows==1 && layout.plan.unique);
    int ok=tail && layout.plan.unique
        ? native_qwen4_cold_submit_tail(s->cold,&layout,&cold,encode_tail,tail_context)
        : native_qwen4_cold_submit_run(s->cold,&layout,rows,&cold);
    if (!ok) {
        rc=errno;
        s->cold_pending=b->cold->used!=0;
    }
    Q4_END(cold_start,s->cold_stage_submit_wait);
    int hot_error=wait_command(s);
    if (s->cold_pending || hot_error==EBUSY) return EBUSY;
    if (rc || hot_error) return rc ? rc : hot_error;
    if (device && mask && !s->device_reported) {
        fprintf(stderr,"NATIVE_QWEN4_DEVICE_MV=1\n");
        s->device_reported=1;
    }
    if (tail) return 0;
    id<MTLCommandBuffer> reduce=[s->queue commandBuffer];
    if (!reduce) return EIO;
    Q4_START(encode_reduce,rows==1);
    int encoded=native_qwen4_reduce_encode(b->reduce,(__bridge void *)reduce,
            b->routes,b->top_w,b->shared,b->output,rows);
    Q4_END(encode_reduce,s->reduce_encode);
    if (!encoded) return EIO;
    s->pending=reduce;
    [reduce commit];
    return wait_command(s);
}

int native_qwen4_moe_submit_run(native_qwen4_moe_submitter *s,uint32_t layer,
    const uint32_t *ids,size_t count,size_t rows,const native_qwen4_moe_batch *b) {
    if (!native_qwen4_moe_submit_drain(s)) return 0;
    int rc;
    @autoreleasepool { rc=run(s,layer,ids,count,rows,b,0); }
    if (rc) errno=rc;
    return !rc;
}

#ifdef NATIVE_QWEN4_STANDALONE
int q4_device_finish(native_qwen4_moe_submitter *s,uint32_t layer,const uint32_t *ids,
                     const native_qwen4_moe_batch *b) {
    int rc;
    @autoreleasepool { rc=run(s,layer,ids,8,1,b,1); }
    if (rc) errno=rc;
    return !rc;
}
#endif
