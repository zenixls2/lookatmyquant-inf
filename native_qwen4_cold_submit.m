#import <Metal/Metal.h>
#include "native_qwen4_cold_submit.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_cold_submit.m with -fobjc-arc"
#endif

struct native_qwen4_cold_submitter {
    __strong id<MTLCommandQueue> queue;
    __strong id<MTLCommandBuffer> command;
    native_qwen4_route_stage *stage;
    native_qwen4_project_arena *active;
    const native_qwen4_route_layout *layout;
    const native_qwen4_cold_batch *batch;
    size_t rows, records;
    int submitted;
    native_qwen4_tail_fn tail;
    const void *context;
};

static int overlaps(uint64_t a,uint64_t b,size_t na,size_t nb) {
    return a && b && (a<b ? b-a<na : a-b<nb);
}

static int alias(id<MTLBuffer> a,id<MTLBuffer> b) {
    if (a==b) return 1;
    if (@available(macOS 13.0,*)) {
        if (overlaps(a.gpuAddress,b.gpuAddress,a.length,b.length)) return 1;
    }
    return a.storageMode==MTLStorageModeShared && b.storageMode==MTLStorageModeShared &&
        overlaps((uintptr_t)a.contents,(uintptr_t)b.contents,a.length,b.length);
}

// cold_encode checks scratch/routes/metadata against each other. Extend
// its checks to the two new inputs and gu_in, now also a writer.
static int valid(const native_qwen4_cold_batch *b,id<MTLDevice> device,void *slab) {
    const native_qwen4_cold_scratch *p=&b->scratch;
    const native_qwen4_project_arena *a=b->arena;
    void *fixed[]={b->x,b->signs,b->gu_in,p->gu_raw,p->gu_rot,p->mid,p->dn_in,
                   p->dn_raw,p->dn_rot,b->routes,slab};
    enum { base=sizeof(fixed)/sizeof(*fixed), meta=base+14 };
    if (!a->slots || a->capacity>SIZE_MAX/sizeof(*a->slots)) return 0;
    for (size_t i=0;i<meta+5*a->capacity;++i) {
        void *ptr=i<base ? fixed[i] : i<base+7 ? b->chain->gu_luts[i-base] :
            i<meta ? b->chain->dn_luts[i-base-7] :
            a->slots[(i-meta)/5].buffers[(i-meta)%5];
        id<MTLBuffer> buf=(__bridge id<MTLBuffer>)ptr;
        if (!buf || buf.device!=device || buf.hazardTrackingMode!=MTLHazardTrackingModeTracked ||
            (buf.storageMode==MTLStorageModeShared && !buf.contents)) return 0;
        if (i<2) continue;
        for (size_t j=0;j<3 && j<i;++j)
            if (alias(buf,(__bridge id<MTLBuffer>)fixed[j])) return 0;
    }
    return 1;
}

static void release_batch(native_qwen4_cold_submitter *s) {
    s->command=nil;
    s->submitted=0;
    if (s->active) native_qwen4_project_after_fence(s->active);
    s->active=NULL;
}

static int emit(void *ctx,void *slab,const native_qwen4_stage_range *ranges,
    size_t views,const native_qwen4_projection *jobs,size_t count) {
    native_qwen4_cold_submitter *s=ctx;
    const native_qwen4_cold_batch *b=s->batch;
    native_qwen4_route_job bound[NATIVE_QWEN4_TOPK];
    int rc=native_qwen4_route_bind(s->layout,ranges,views,jobs,count,bound);
    if (!rc && !s->command) {
        if (!valid(b,s->queue.device,slab)) return EINVAL;
        s->command=[s->queue commandBuffer];
        if (!s->command) return EIO;
        s->active=b->arena;
    }
    void *cb=(__bridge void *)s->command;
    if (!rc && !native_qwen4_gu_input_encode(b->gu_input,cb,bound,count,s->rows,
                                              b->x,b->signs,b->gu_in)) rc=EIO;
    if (!rc) rc=native_qwen4_cold_encode(b->chain,b->arena,cb,bound,count,s->rows,
        b->gu_in,slab,&b->scratch,b->routes,b->gu_disabled,b->dn_disabled);
    if (!rc && s->tail && !s->tail(cb,s->context)) rc=EIO;
    // Nothing has been committed, including any earlier successful chunks.
    if (rc) release_batch(s);
    return rc;
}

static int fence(void *ctx) {
    native_qwen4_cold_submitter *s=ctx;
    if (!s->command) return 0;
    if (!s->submitted) {
        [s->command commit];
        s->submitted=1;
    }
    [s->command waitUntilCompleted];
    MTLCommandBufferStatus status=s->command.status;
    if (status!=MTLCommandBufferStatusCompleted && status!=MTLCommandBufferStatusError)
        return EBUSY;
    // Terminal errors are drained too. Report once; route_stage's pending
    // fence retry will find no readers and can proceed without resubmitting.
    release_batch(s);
    return status==MTLCommandBufferStatusCompleted ? 0 : EIO;
}

native_qwen4_cold_submitter *native_qwen4_cold_submit_create(void *queue,
    const native_qwen4_archive *archive,size_t budget,unsigned workers) {
    if (!queue || !archive) { errno=EINVAL; return NULL; }
    native_qwen4_cold_submitter *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->queue=(__bridge id<MTLCommandQueue>)queue;
    s->records=archive->count;
    s->stage=native_qwen4_route_stage_create((__bridge void *)s->queue.device,
        archive->fds,archive->files,archive->records,archive->count,budget,workers,
        emit,fence,s);
    if (!s->stage) {
        int error=errno;
        s->queue=nil;
        free(s);
        errno=error;
        return NULL;
    }
    return s;
}

int native_qwen4_cold_submit_stats(native_qwen4_cold_submitter *s,
    native_qwen4_cold_stats *stats) {
    return native_qwen4_route_stage_stats(s?s->stage:NULL,stats);
}

static int submit(native_qwen4_cold_submitter *s,
    const native_qwen4_route_layout *layout,size_t rows,const native_qwen4_cold_batch *b,
    native_qwen4_tail_fn tail,const void *context) {
    if (!s || !layout || !rows || rows>NATIVE_QWEN4_ROWS) { errno=EINVAL; return 0; }
    if (s->submitted) {
        int error=fence(s);
        if (error) { errno=error; return 0; }
    }
    native_qwen4_cold_stats stats;
    native_qwen4_route_plan plan;
    size_t count=rows*NATIVE_QWEN4_TOPK;
    if (!native_qwen4_cold_submit_stats(s,&stats) ||
        !native_qwen4_plan_routes(layout->keys,count,rows,s->records,stats.slots,&plan))
        return 0;
    if (tail && (rows!=1 || plan.batches!=1 || !plan.unique)) { errno=EINVAL; return 0; }
    if (plan.unique) {
        if (!b || !b->chain || !b->gu_input || !b->arena ||
            layout->slab_bytes!=stats.slab_bytes || layout->slot_bytes!=stats.slot_bytes ||
            memcmp(&plan,&layout->plan,sizeof(plan))) { errno=EINVAL; return 0; }
        if (b->arena->used) { errno=EBUSY; return 0; }
    }
    s->layout=layout;
    s->batch=b;
    s->rows=rows;
    s->tail=tail;
    s->context=context;
    int ok;
    int error;
    @autoreleasepool {
        ok=native_qwen4_route_stage_run(s->stage,layout->keys,count,rows);
        error=errno;
    }
    s->layout=NULL;
    s->batch=NULL;
    s->tail=NULL;
    s->context=NULL;
    if (!ok) errno=error;
    return ok;
}

int native_qwen4_cold_submit_run(native_qwen4_cold_submitter *s,
    const native_qwen4_route_layout *layout,size_t rows,const native_qwen4_cold_batch *b) {
    return submit(s,layout,rows,b,NULL,NULL);
}

int native_qwen4_cold_submit_tail(native_qwen4_cold_submitter *s,
    const native_qwen4_route_layout *layout,const native_qwen4_cold_batch *b,
    native_qwen4_tail_fn tail,const void *context) {
    if (!tail) { errno=EINVAL; return 0; }
    return submit(s,layout,1,b,tail,context);
}

int native_qwen4_cold_submit_destroy(native_qwen4_cold_submitter *s) {
    if (!s) { errno=EINVAL; return 0; }
    if (!native_qwen4_route_stage_destroy(s->stage)) return 0;
    s->queue=nil;
    free(s);
    return 1;
}
