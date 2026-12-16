#import <Metal/Metal.h>
#include "native_qwen4_token_cache.h"
#include <errno.h>
#include <stdlib.h>

enum { Layers=40, FullLayers=Layers/4, RowBytes=2*256*sizeof(uint16_t) };
struct native_qwen4_token_cache {
    native_qwen4_gdn_cache *gdn;
    void *kv[FullLayers][2];
    unsigned capacity,position,pending;
};

size_t native_qwen4_token_cache_bytes(unsigned capacity) {
    if (!capacity || capacity>2048) return 0;
    return native_qwen4_gdn_cache_bytes()+FullLayers*2*capacity*RowBytes;
}

void native_qwen4_token_cache_destroy(native_qwen4_token_cache *c) {
    if (!c) return;
    for (unsigned i=0;i<FullLayers;i++)
        for (unsigned k=0;k<2;k++)
            if (c->kv[i][k]) CFRelease(c->kv[i][k]);
    native_qwen4_gdn_cache_destroy(c->gdn);
    free(c);
}

native_qwen4_token_cache *native_qwen4_token_cache_create(void *device,
    unsigned capacity,size_t budget) {
    id<MTLDevice> d=(__bridge id<MTLDevice>)device;
    size_t total=native_qwen4_token_cache_bytes(capacity);
    if (!d || !total) { errno=EINVAL; return NULL; }
    size_t bytes=capacity*RowBytes;
    if (budget<total || d.maxBufferLength<bytes) { errno=EFBIG; return NULL; }
    native_qwen4_token_cache *c=calloc(1,sizeof(*c));
    if (!c) return NULL;
    c->capacity=capacity;
    c->gdn=native_qwen4_gdn_cache_create(device,native_qwen4_gdn_cache_bytes());
    if (!c->gdn) { free(c); return NULL; }
    for (unsigned i=0;i<FullLayers;i++)
        for (unsigned k=0;k<2;k++) @autoreleasepool {
            id<MTLBuffer> b=[d newBufferWithLength:bytes
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            if (!b || b.device!=d || b.length!=bytes || !b.contents ||
                b.storageMode!=MTLStorageModeShared ||
                b.hazardTrackingMode!=MTLHazardTrackingModeTracked) {
                native_qwen4_token_cache_destroy(c);
                errno=ENOMEM;
                return NULL;
            }
            c->kv[i][k]=(__bridge_retained void *)b;
        }
    return c;
}

int native_qwen4_token_cache_next(native_qwen4_token_cache *c,
    unsigned position,unsigned layer,native_qwen4_token_buffers *buffers) {
    if (!c || !buffers || position!=c->position || position>=c->capacity ||
        layer!=c->pending || layer>=Layers) return 0;
    native_qwen4_token_buffers b={0};
    if (layer%4==3) {
        b.keys=c->kv[layer/4][0];
        b.values=c->kv[layer/4][1];
    } else if (!native_qwen4_gdn_cache_next(c->gdn,position,layer,&b.gdn)) return 0;
    *buffers=b;
    c->pending++;
    return 1;
}

int native_qwen4_token_cache_finish(native_qwen4_token_cache *c,
    unsigned position,int drained,int accept) {
    if (!c || drained!=1 || position!=c->position || position>=c->capacity ||
        (accept && c->pending!=Layers)) return 0;
    if (!native_qwen4_gdn_cache_finish(c->gdn,position,accept)) return 0;
    c->position+=accept;
    c->pending=0;
    return 1;
}
