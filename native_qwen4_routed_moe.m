#import <Metal/Metal.h>
#include "native_qwen4_routed_moe.h"
#include "native_qwen4_profile.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include "native_qwen4_project_gather.h"

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

struct native_qwen4_routed_moe {
    __strong id<MTLCommandQueue> queue;
    __strong id<MTLCommandBuffer> pending;
    native_qwen4_router *router;
    native_qwen4_moe_submitter *moe;
    const native_qwen4_hot_store *store;
#if NATIVE_QWEN4_PROFILE
    native_qwen4_timer router_pipeline_submit,router_wait;
#endif
};

native_qwen4_routed_moe *native_qwen4_routed_moe_create(void *queue,
    native_qwen4_router *router,const native_qwen4_index *index,
    const native_qwen4_hot_store *store,size_t budget,unsigned workers) {
    if (!queue || !router || !index || !store) { errno=EINVAL; return NULL; }
    native_qwen4_routed_moe *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->moe=native_qwen4_moe_submit_create(queue,index,store,budget,workers);
    if (!s->moe) { free(s); return NULL; }
    s->queue=(__bridge id<MTLCommandQueue>)queue;
    s->router=router;
    s->store=store;
    return s;
}

static int fail(int rc) { errno=rc; return 0; }

int native_qwen4_routed_moe_stats(const native_qwen4_routed_moe *s,
    native_qwen4_cold_stats *stats) {
    if (!s || !stats) return fail(EINVAL);
    return native_qwen4_moe_submit_stats(s->moe,stats);
}

static int fence(native_qwen4_routed_moe *s) {
    if (!s->pending) return 1;
    Q4_START(wait,1);
    [s->pending waitUntilCompleted];
    Q4_END(wait,s->router_wait);
    MTLCommandBufferStatus status=s->pending.status;
    if (status!=MTLCommandBufferStatusCompleted && status!=MTLCommandBufferStatusError)
        return fail(EBUSY);
    s->pending=nil;
    return status==MTLCommandBufferStatusCompleted || fail(EIO);
}

int native_qwen4_routed_moe_drain(native_qwen4_routed_moe *s) {
    if (!s) return fail(EINVAL);
    return fence(s) && native_qwen4_moe_submit_drain(s->moe);
}

int native_qwen4_routed_moe_destroy(native_qwen4_routed_moe *s) {
    if (!native_qwen4_routed_moe_drain(s) || !native_qwen4_moe_submit_destroy(s->moe))
        return 0;
    Q4_REPORT(s,router_pipeline_submit);
    Q4_REPORT(s,router_wait);
    s->queue=nil;
    free(s);
    return 1;
}

typedef struct { void *ptr; uint64_t host,gpu,size; } span;

static int overlap(uint64_t a,uint64_t b,uint64_t n,uint64_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

static int check(id<MTLDevice> dev,void *ptr,size_t bytes,span *other,size_t n,span *out) {
    id<MTLBuffer> b=(__bridge id<MTLBuffer>)ptr;
    if (!b || b.device!=dev || b.length<bytes ||
        b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
    span r={.ptr=ptr,.size=b.length};
    if (@available(macOS 13.0,*)) r.gpu=b.gpuAddress;
    if (b.storageMode==MTLStorageModeShared) {
        r.host=(uintptr_t)b.contents;
        if (!r.host) return 0;
    } else if (b.storageMode!=MTLStorageModePrivate) return 0;
    for (size_t i=0;i<n;++i) {
        span p=other[i];
        if (p.ptr==ptr || overlap(r.host,p.host,r.size,p.size) ||
            overlap(r.gpu,p.gpu,r.size,p.size)) return 0;
    }
    if (out) *out=r;
    return 1;
}

// top_w and optionally shared are writers here, but readers in moe_submit.
static int preflight(native_qwen4_routed_moe *s,uint32_t layer,const native_qwen4_moe_batch *b,
                     void *gate,void *logits,void *probs,void *ids,int write_shared,int write_x) {
    const native_qwen4_hot_stats *stats=native_qwen4_hot_store_stats(s->store);
    if (!stats || layer>=stats->layers || !b || !b->chain || !b->gu_input || !b->reduce)
        return EINVAL;
    id<MTLDevice> d=s->queue.device;
    span router[7];
    void *args[]={gate,logits,probs,ids,b->top_w,b->shared};
    size_t lengths[]={1048576,1024,1024,32,32,4096};
    size_t n=write_shared ? 6 : 5;
    for (size_t i=0;i<n;++i)
        if (!check(d,args[i],lengths[i],router,i,&router[i])) return EINVAL;
    if (!router[3].host) return EINVAL;
    if (!write_shared && !check(d,b->shared,4096,router,n,NULL)) return EINVAL;
    if (write_x) {
        if (!write_shared || !check(d,b->x,4096,router,n,&router[n])) return EINVAL;
        ++n;
    }
    const native_qwen4_cold_scratch *p=&b->scratch;
    void *buffers[]={b->x,b->output,b->routes,b->gu_in,p->gu_raw,p->gu_rot,
                     p->mid,p->dn_in,p->dn_raw,p->dn_rot};
    size_t sizes[]={4096,4096,65536,32768,32768,16384,8192,8192,65536,65536};
    for (size_t i=write_x?1:0;i<sizeof(buffers)/sizeof(*buffers);++i)
        if (!check(d,buffers[i],sizes[i],router,n,NULL)) return EINVAL;
    const native_qwen4_project_arena *arenas[]={b->hot,b->cold};
    for (unsigned i=0;i<2;++i) {
        const native_qwen4_project_arena *a=arenas[i];
        if (!a || !a->slots || !a->capacity || a->capacity>8) return EINVAL;
        if (a->used) return EBUSY;
        for (size_t j=0;j<a->capacity;++j)
            for (unsigned k=0;k<5;++k)
                if (!check(d,a->slots[j].buffers[k],k==4?16:32,router,n,NULL)) return EINVAL;
    }
    for (unsigned i=0;i<7;++i)
        if (!check(d,b->chain->gu_luts[i],2,router,n,NULL) ||
            !check(d,b->chain->dn_luts[i],2,router,n,NULL)) return EINVAL;
    for (unsigned i=0;i<stats->layers;++i) {
        const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(s->store,i);
        if (!v || !check(d,v->gu_s_in,2048,router,n,NULL) ||
            (v->slab_bytes && !check(d,v->slab,v->slab_bytes,router,n,NULL))) return EINVAL;
    }
    return 0;
}

static int run(native_qwen4_routed_moe *s,uint32_t layer,
    const native_qwen4_moe_batch *b,void *gate,void *logits,void *probs,void *ids,
    native_qwen4_prefix_fn prefix,void *prefix_context,
    native_qwen4_shared_encode_fn encode,void *context) {
    if (!native_qwen4_routed_moe_drain(s)) return 0;
#ifdef NATIVE_QWEN4_STANDALONE
    int device=q4_device_mv_enabled();
    if (device && q4_gather_enabled(0)) return fail(EINVAL);
#endif
    @autoreleasepool {
        int rc=preflight(s,layer,b,gate,logits,probs,ids,encode!=NULL,prefix!=NULL);
        if (rc) return fail(rc);
        // Prefix, router and shared work share one command buffer and fence.
        Q4_START(submit,1);
        id<MTLCommandBuffer> cb=[s->queue commandBuffer];
        if (!cb || (prefix && !prefix(prefix_context,(__bridge void *)cb,layer,b->x)))
            return fail(EIO);
        if (!native_qwen4_router_encode(s->router,(__bridge void *)cb,b->x,
                gate,logits,probs,ids,b->top_w,1)) return fail(EIO);
        if (encode && !encode(context,(__bridge void *)cb,layer,b->x,b->shared))
            return fail(EIO);
        s->pending=cb;
        [cb commit];
        Q4_END(submit,s->router_pipeline_submit);
#ifdef NATIVE_QWEN4_STANDALONE
        // Commit first: a bounded queue can block on the second allocation.
        if (device && !q4_device_begin(s->moe,layer,ids,b)) return 0;
#endif
        if (!fence(s)) return 0;
    }
    uint32_t experts[8];
    memcpy(experts,[(__bridge id<MTLBuffer>)ids contents],sizeof(experts));
    for (unsigned i=0;i<8;++i) {
        if (experts[i]>=256) return fail(EDOM);
        for (unsigned j=0;j<i;++j)
            if (experts[j]==experts[i]) return fail(EDOM);
    }
#ifdef NATIVE_QWEN4_STANDALONE
    if (device) return q4_device_finish(s->moe,layer,experts,b);
#endif
    return native_qwen4_moe_submit_run(s->moe,layer,experts,8,1,b);
}

int native_qwen4_routed_moe_run(native_qwen4_routed_moe *s,uint32_t layer,
    const native_qwen4_moe_batch *b,void *gate,void *logits,void *probs,void *ids) {
    return run(s,layer,b,gate,logits,probs,ids,NULL,NULL,NULL,NULL);
}

int native_qwen4_routed_moe_run_with_shared(native_qwen4_routed_moe *s,uint32_t layer,
    const native_qwen4_moe_batch *b,void *gate,void *logits,void *probs,void *ids,
    native_qwen4_shared_encode_fn encode,void *context) {
    if (!encode) return fail(EINVAL);
    return run(s,layer,b,gate,logits,probs,ids,NULL,NULL,encode,context);
}

int native_qwen4_routed_moe_layer(native_qwen4_routed_moe *s,uint32_t layer,
    const native_qwen4_moe_batch *b,void *gate,void *logits,void *probs,void *ids,
    native_qwen4_prefix_fn prefix,void *prefix_context,
    native_qwen4_shared_encode_fn shared,void *shared_context) {
    if (!prefix || !shared) return fail(EINVAL);
    return run(s,layer,b,gate,logits,probs,ids,prefix,prefix_context,shared,shared_context);
}
