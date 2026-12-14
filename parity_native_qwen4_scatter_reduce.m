// Supervised test bridge. One command buffer per row count, with all cold
// chunks encoded before the reduction reads the completed hot/cold routes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_scatter.h"
#include "native_qwen4_reduce.h"
#include <stdio.h>
#include <string.h>

static int dispatch(id<MTLDevice> device, native_qwen4_scatter *scatter,
                    native_qwen4_reduce *reduce, size_t rows, size_t count,
                    const uint32_t *slots, const float *packed, float *routes,
                    const float *weights, const uint16_t *shared, uint16_t *output) {
    const size_t stride=2048*sizeof(float), bytes=rows*2048*sizeof(uint16_t);
    id<MTLCommandQueue> queue=[device newCommandQueue];
    id<MTLCommandBuffer> cb=[queue commandBuffer];
    id<MTLBuffer> dst=[device newBufferWithBytes:routes length:rows*8*stride
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> w=[device newBufferWithBytes:weights length:rows*8*sizeof(float)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> sh=[device newBufferWithBytes:shared length:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> out=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!cb || !dst.contents || !w || !sh || !out.contents) return 0;
    memset(out.contents,0xff,bytes);
    uint32_t seen=0;
    for (size_t base=0;base<count;base+=8) {
        size_t n=MIN(count-base,8);
        native_qwen4_route_job jobs[8]={0};
        for (size_t i=0;i<n;++i) {
            uint32_t slot=slots[base+i];
            if (slot>=rows*8 || (seen & (1u<<slot))) return 0;
            seen|=1u<<slot;
            jobs[i].scatter=slot;
            jobs[i].token=slot/8;
        }
        // A normal command buffer retains each distinct chunk until completion.
        id<MTLBuffer> src=[device newBufferWithBytes:packed+base*2048 length:n*stride
                                             options:MTLResourceStorageModeShared];
        if (!native_qwen4_scatter_encode(scatter,(__bridge void *)cb,(__bridge void *)src,
                                         (__bridge void *)dst,jobs,n,rows)) return 0;
    }
    if (!native_qwen4_reduce_encode(reduce,(__bridge void *)cb,(__bridge void *)dst,
            (__bridge void *)w,(__bridge void *)sh,(__bridge void *)out,rows)) return 0;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) {
        NSLog(@"Scatter/reduce failed: %@",cb.error);
        return 0;
    }
    memcpy(routes,dst.contents,rows*8*stride);
    memcpy(output,out.contents,bytes);
    return 1;
}

int scatter_reduce_fixture(const char *scatter_source, const char *reduce_source,
        size_t rows, size_t count, const uint32_t *slots, const float *packed,
        float *routes, const float *weights, const uint16_t *shared, uint16_t *output) {
    @autoreleasepool {
        if (!rows || rows>4 || !count || count>=rows*8 || !slots || !packed ||
            !routes || !weights || !shared || !output) return 0;
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        char error[2048]={0};
        native_qwen4_scatter *s=native_qwen4_scatter_create(
            (__bridge void *)device,scatter_source,error,sizeof(error));
        native_qwen4_reduce *r=s ? native_qwen4_reduce_create(
            (__bridge void *)device,reduce_source,error,sizeof(error)) : NULL;
        if (!r) fprintf(stderr,"Pipeline creation failed: %s\n",error);
        int ok=s && r && dispatch(device,s,r,rows,count,slots,packed,routes,weights,shared,output);
        native_qwen4_reduce_destroy(r);
        native_qwen4_scatter_destroy(s);
        return ok;
    }
}
