#import <Metal/Metal.h>
#include "native_qwen4_cold_encode.h"
#include <errno.h>

typedef struct {
    void *object;
    uint64_t gpu, host, bytes;
} span;

static int inspect(span *s, void *ptr, id<MTLDevice> device, size_t minimum) {
    id<MTLBuffer> b=(__bridge id<MTLBuffer>)ptr;
    if (!b || b.device!=device || b.length<minimum) return 0;
    *s=(span){.object=ptr,.bytes=b.length};
    if (@available(macOS 13.0,*)) s->gpu=b.gpuAddress;
    if (b.storageMode==MTLStorageModeShared) {
        s->host=(uintptr_t)b.contents;
        if (!s->host) return 0;
    }
    return 1;
}

static int overlaps(uint64_t a, uint64_t b, uint64_t na, uint64_t nb) {
    return a && b && (a<b ? b-a<na : a-b<nb);
}

static int aliases(span a, span b) {
    return a.object==b.object || overlaps(a.gpu,b.gpu,a.bytes,b.bytes) ||
           overlaps(a.host,b.host,a.bytes,b.bytes);
}

static int valid_buffers(const native_qwen4_cold_chain *c,
    const native_qwen4_project_arena *arena, id<MTLDevice> device,
    const native_qwen4_cold_scratch *s, size_t n, size_t rows,
    void *gu_in, void *slab, void *routes) {
    void *buffers[]={s->gu_raw,s->gu_rot,s->mid,s->dn_in,s->dn_raw,s->dn_rot,
                     routes,gu_in,slab};
    size_t sizes[]={4096*n,2048*n,1024*n,1024*n,8192*n,8192*n,65536*rows,4096*n,4};
    enum { fixed=sizeof(buffers)/sizeof(*buffers), total=fixed+14 };
    span all[total];
    for (unsigned i=0;i<fixed;++i)
        if (!inspect(&all[i],buffers[i],device,sizes[i])) return 0;
    for (unsigned i=0;i<7;++i)
        if (!inspect(&all[fixed+i],c->gu_luts[i],device,2) ||
            !inspect(&all[fixed+7+i],c->dn_luts[i],device,2)) return 0;
    // Read-only inputs may share storage. No writer may overlap another
    // resource, even if those resources never meet in a single dispatch.
    for (unsigned i=0;i<7;++i)
        for (unsigned j=i+1;j<total;++j)
            if (aliases(all[i],all[j])) return 0;
    // arena_init checks host disjointness across all immutable slots.
    // Check GPU aliases of the two slots we will write, including against
    // slots still in use by earlier dispatches.
    span active[10];
    unsigned populated=0;
    for (size_t step=0;step<arena->capacity;++step) {
        size_t i=(arena->used+step)%arena->capacity;
        for (unsigned j=0;j<5;++j) {
            span m;
            if (!inspect(&m,arena->slots[i].buffers[j],device,j==4?16:32) ||
                !m.host || m.host%4) return 0;
            for (unsigned k=0;k<total;++k)
                if (aliases(m,all[k])) return 0;
            for (unsigned k=0;k<populated;++k)
                if (aliases(m,active[k])) return 0;
            if (step<2) active[populated++]=m;
        }
    }
    return 1;
}

int native_qwen4_cold_encode(const native_qwen4_cold_chain *c,
    native_qwen4_project_arena *a, void *command,
    const native_qwen4_route_job *jobs, size_t count, size_t rows,
    void *gu_in, void *slab, const native_qwen4_cold_scratch *s,
    void *routes, uint32_t gu_disabled, uint32_t dn_disabled) {
    if (!c || !c->gu || !c->dn || !c->rotate || !c->swiglu || !c->scatter ||
        !a || !a->slots || a->capacity>SIZE_MAX/sizeof(*a->slots) ||
        !command || !jobs || !s || !count || count>NATIVE_QWEN4_TOPK ||
        !rows || rows>NATIVE_QWEN4_ROWS || (gu_disabled & ~0x30u) ||
        (dn_disabled & ~0x70u)) return EINVAL;
    if (a->used>a->capacity || a->capacity-a->used<2) return ENOSPC;
    for (size_t i=0;i<count;++i)
        if (jobs[i].scatter>=rows*NATIVE_QWEN4_TOPK) return EINVAL;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (!cb.device || !valid_buffers(c,a,cb.device,s,count,rows,gu_in,slab,routes))
        return EINVAL;
    int rc=native_qwen4_route_project(a,c->gu,NATIVE_QWEN4_GU,command,jobs,count,
        gu_in,slab,c->gu_luts,s->gu_raw,c->groups);
    if (rc) return rc;
    if (!native_qwen4_rotate_encode(c->rotate,command,NATIVE_QWEN4_GU_OUT,
            jobs,count,gu_disabled,s->gu_raw,slab,s->gu_rot)) return EIO;
    if (native_qwen4_swiglu_fused(c->swiglu)) {
        if (!native_qwen4_swiglu_dn_encode(c->swiglu,command,jobs,count,
                s->gu_rot,slab,s->dn_in)) return EIO;
    } else if (!native_qwen4_swiglu_encode(c->swiglu,command,s->gu_rot,s->mid,count) ||
               !native_qwen4_rotate_encode(c->rotate,command,NATIVE_QWEN4_DN_IN,
                   jobs,count,0,s->mid,slab,s->dn_in)) return EIO;
    rc=native_qwen4_route_project(a,c->dn,NATIVE_QWEN4_DN,command,jobs,count,
        s->dn_in,slab,c->dn_luts,s->dn_raw,c->groups);
    if (rc) return rc;
    if (!native_qwen4_rotate_encode(c->rotate,command,NATIVE_QWEN4_DN_OUT,
            jobs,count,dn_disabled,s->dn_raw,slab,s->dn_rot) ||
        !native_qwen4_scatter_encode(c->scatter,command,s->dn_rot,routes,
            jobs,count,rows)) return EIO;
    return 0;
}
