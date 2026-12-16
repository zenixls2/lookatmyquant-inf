#import <Metal/Metal.h>
#include "native_qwen4_gdn_cache.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

enum { Layers=30, ConvBytes=3*8192*4, RecBytes=32*128*128*4 };
struct native_qwen4_gdn_cache {
    void *slots[2][Layers][2];
    uint64_t position;
    unsigned pending;
};

size_t native_qwen4_gdn_cache_bytes(void) {
    return 2*Layers*(ConvBytes+RecBytes);
}

void native_qwen4_gdn_cache_destroy(native_qwen4_gdn_cache *c) {
    if (!c) return;
    for (unsigned s=0;s<2;s++)
        for (unsigned i=0;i<Layers;i++)
            for (unsigned k=0;k<2;k++)
                if (c->slots[s][i][k]) CFRelease(c->slots[s][i][k]);
    free(c);
}

native_qwen4_gdn_cache *native_qwen4_gdn_cache_create(void *device,size_t budget) {
    id<MTLDevice> d=(__bridge id<MTLDevice>)device;
    if (!d) { errno=EINVAL; return NULL; }
    if (budget<native_qwen4_gdn_cache_bytes() || d.maxBufferLength<RecBytes) {
        errno=EFBIG;
        return NULL;
    }
    native_qwen4_gdn_cache *c=calloc(1,sizeof(*c));
    if (!c) return NULL;
    for (unsigned s=0;s<2;s++)
        for (unsigned i=0;i<Layers;i++)
            for (unsigned k=0;k<2;k++) @autoreleasepool {
                size_t bytes=k?RecBytes:ConvBytes;
                id<MTLBuffer> b=[d newBufferWithLength:bytes
                    options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
                if (!b || b.device!=d || b.length!=bytes || !b.contents ||
                    b.storageMode!=MTLStorageModeShared ||
                    b.hazardTrackingMode!=MTLHazardTrackingModeTracked) {
                    native_qwen4_gdn_cache_destroy(c);
                    errno=ENOMEM;
                    return NULL;
                }
                if (!s) memset(b.contents,0,bytes);
                c->slots[s][i][k]=(__bridge_retained void *)b;
            }
    return c;
}

int native_qwen4_gdn_cache_next(native_qwen4_gdn_cache *c,uint64_t position,
    unsigned layer,native_qwen4_gdn_buffers *buffers) {
    if (!c || !buffers || position!=c->position || position==UINT64_MAX ||
        c->pending>=Layers || layer!=c->pending+c->pending/3) return 0;
    unsigned i=c->pending++,s=position&1;
    void **in=c->slots[s][i],**out=c->slots[s^1][i];
    *buffers=(native_qwen4_gdn_buffers){in[0],out[0],in[1],out[1]};
    return 1;
}

int native_qwen4_gdn_cache_finish(native_qwen4_gdn_cache *c,uint64_t position,int accept) {
    if (!c || position!=c->position || (accept!=0 && accept!=1) ||
        (accept && c->pending!=Layers)) return 0;
    c->position+=accept;
    c->pending=0;
    return 1;
}

#if defined(NATIVE_QWEN4_GDN_PARITY) && NATIVE_QWEN4_GDN_PARITY
/* Diagnostic only. Inspect layer zero after the command has completed. */
int native_qwen4_gdn_snapshot(native_qwen4_gdn_cache *c,void **row) {
    if (!c || !row || c->pending!=Layers) return 0;
    unsigned s=c->position&1;
    for (unsigned k=0;k<2;k++) @autoreleasepool {
        size_t n=k?RecBytes:ConvBytes;
        memcpy(row[8+k],[(__bridge id<MTLBuffer>)c->slots[s][0][k] contents],n);
        memcpy(row[13+k],[(__bridge id<MTLBuffer>)c->slots[s^1][0][k] contents],n);
    }
    return 1;
}
#endif
