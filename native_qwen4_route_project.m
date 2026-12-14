#import <Metal/Metal.h>
#include "native_qwen4_route_project.h"
#include <errno.h>

static id<MTLBuffer> buffer(void *ptr) {
    return (__bridge id<MTLBuffer>)ptr;
}

int native_qwen4_project_arena_init(native_qwen4_project_arena *a,
    const native_qwen4_project_slot *slots, size_t capacity) {
    if (!a || !slots || !capacity || capacity > SIZE_MAX/sizeof(*slots)) return EINVAL;
    for (size_t i=0; i<capacity*5; ++i) {
        id<MTLBuffer> b=buffer(slots[i/5].buffers[i%5]);
        if (!b || b.storageMode!=MTLStorageModeShared ||
            b.length<(i%5==4 ? 16u : 32u)) return EINVAL;
        uintptr_t p=(uintptr_t)b.contents;
        if (!p || p%4 || p>UINTPTR_MAX-b.length) return EINVAL;
        for (size_t j=0; j<i; ++j) {
            id<MTLBuffer> prev=buffer(slots[j/5].buffers[j%5]);
            uintptr_t q=(uintptr_t)prev.contents;
            if (p<q+prev.length && q<p+b.length) return EINVAL;
        }
    }
    *a=(native_qwen4_project_arena){slots,capacity,0};
    return 0;
}

void native_qwen4_project_after_fence(native_qwen4_project_arena *a) {
    if (a) a->used=0;
}

int native_qwen4_route_project(native_qwen4_project_arena *a,
    native_qwen4_project *project, native_qwen4_side side, void *command,
    const native_qwen4_route_job *jobs, size_t count, void *x, void *slab,
    void *const luts[7], void *output, unsigned groups) {
    if (!a || !a->slots || !project || !command || !jobs || !count ||
        count>NATIVE_QWEN4_TOPK || !x || !slab || !luts || !output ||
        !groups || groups>UINT32_MAX/16-256 ||
        (side!=NATIVE_QWEN4_GU && side!=NATIVE_QWEN4_DN)) return EINVAL;
    if (a->used>=a->capacity) return ENOSPC;
    const int dn=side==NATIVE_QWEN4_DN;
    const unsigned rows=dn ? 2048 : 1024;
    const size_t bytes=buffer(slab).length;
    uint32_t seen=0;
    for (size_t i=0; i<count; ++i) {
        unsigned j=jobs[i].scatter;
        if (j>=NATIVE_QWEN4_ROUTES || jobs[i].token!=j/NATIVE_QWEN4_TOPK ||
            (seen & (1u<<j))) return EINVAL;
        seen|=1u<<j;
        native_qwen4_binding b=dn ? jobs[i].dn : jobs[i].gu;
        if (b.format_id<4 || b.format_id>(dn ? 6u : 5u)) return EINVAL;
        uint64_t words=(dn ? 32768u : 65536u)*(b.format_id-2);
        uint64_t end=b.code_word+words, scales=(uint64_t)b.scale_half+rows;
        if (end*2!=b.scale_half || scales-1>UINT32_MAX || scales>bytes/2)
            return EINVAL;
    }
    void *const *m=a->slots[a->used].buffers;
    uint32_t *dst[5];
    for (unsigned k=0; k<5; ++k) {
        if (m[k]==x || m[k]==slab || m[k]==output) return EINVAL;
        for (unsigned t=0; t<7; ++t)
            if (!luts[t] || luts[t]==m[k]) return EINVAL;
        dst[k]=buffer(m[k]).contents;
    }
    for (size_t i=0; i<count; ++i) {
        native_qwen4_binding b=dn ? jobs[i].dn : jobs[i].gu;
        dst[0][i]=b.format_id;
        dst[1][i]=b.code_word;
        dst[2][i]=b.scale_half;
        dst[3][i]=i;
    }
    dst[4][0]=rows;
    dst[4][1]=count;
    dst[4][2]=1;
    dst[4][3]=groups;
    void *inputs[15]={x,slab,slab,m[0],m[1],m[2],luts[0],luts[1],luts[2],
                      luts[3],luts[4],luts[5],luts[6],m[3],m[4]};
    if (!native_qwen4_project_encode(project,command,inputs,output,groups)) return EIO;
    ++a->used;
    return 0;
}
