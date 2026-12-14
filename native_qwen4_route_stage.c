#include "native_qwen4_route_stage.h"
#include <errno.h>
#include <stdlib.h>

struct native_qwen4_route_stage {
    native_qwen4_stage *stage;
    size_t records, slots;
    native_qwen4_emit emit;
    native_qwen4_fence fence;
    void *ctx;
    int busy, pending;
};

native_qwen4_route_stage *native_qwen4_route_stage_create(void *device,
    const int *fds, size_t files, const native_qwen4_cold_record *records,
    size_t count, size_t budget, unsigned workers,
    native_qwen4_emit emit, native_qwen4_fence fence, void *ctx) {
    if (!emit || !fence) { errno=EINVAL; return NULL; }
    native_qwen4_route_stage *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->stage=native_qwen4_stage_create(device,fds,files,records,count,budget,workers);
    native_qwen4_cold_stats stats;
    if (!s->stage || !native_qwen4_stage_stats(s->stage,&stats)) {
        int error=errno;
        native_qwen4_stage_destroy(s->stage);
        free(s);
        errno=error;
        return NULL;
    }
    s->records=count;
    s->slots=stats.slots;
    s->emit=emit;
    s->fence=fence;
    s->ctx=ctx;
    return s;
}

static int drain(native_qwen4_route_stage *s) {
    if (!s->pending) return 1;
    int error=s->fence(s->ctx);
    if (error) { errno=error; return 0; }
    s->pending=0;
    return 1;
}

static int enter(native_qwen4_route_stage *s) {
    if (!s || s->busy) { errno=s?EBUSY:EINVAL; return 0; }
    s->busy=1;
    if (drain(s)) return 1;
    s->busy=0;
    return 0;
}

static int execute(native_qwen4_route_stage *s,const native_qwen4_route_plan *p) {
    for (size_t b=0;b<p->batches;++b) {
        size_t start=b*p->width, views=p->unique-start;
        if (views>p->width) views=p->width;
        native_qwen4_stage_range ranges[NATIVE_QWEN4_TOPK];
        if (!native_qwen4_stage_submit(s->stage,p->keys+start,views) ||
            !native_qwen4_stage_wait(s->stage,ranges,views)) return 0;

        int error=0;
        s->pending=1; /* Even the first callback may partially enqueue. */
        size_t end=p->job_offset[b+1];
        for (size_t i=p->job_offset[b];i<end;i+=NATIVE_QWEN4_TOPK) {
            size_t n=end-i;
            if (n>NATIVE_QWEN4_TOPK) n=NATIVE_QWEN4_TOPK;
            error=s->emit(s->ctx,native_qwen4_stage_buffer(s->stage),
                          ranges,views,p->jobs+i,n);
            if (error) break;
        }
        if (!drain(s)) return 0;
        if (error) { errno=error; return 0; }
    }
    return 1;
}

int native_qwen4_route_stage_run(native_qwen4_route_stage *s,
    const uint32_t *keys,size_t count,size_t rows) {
    if (!enter(s)) return 0;
    native_qwen4_route_plan plan;
    int ok=native_qwen4_plan_routes(keys,count,rows,s->records,s->slots,&plan)
        && execute(s,&plan);
    s->busy=0;
    return ok;
}

int native_qwen4_route_stage_stats(native_qwen4_route_stage *s,
    native_qwen4_cold_stats *stats) {
    if (!s || s->busy) { errno=s?EBUSY:EINVAL; return 0; }
    return native_qwen4_stage_stats(s->stage,stats);
}

int native_qwen4_route_stage_destroy(native_qwen4_route_stage *s) {
    if (!enter(s)) return 0;
    native_qwen4_stage_destroy(s->stage);
    free(s);
    return 1;
}
