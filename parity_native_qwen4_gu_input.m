// Test-only bridge; the guarded worker supplies BF16 rows and I8 signs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gu_input.h"
#include <stdio.h>
#include <string.h>

int gu_input_fixture(const char *source, size_t rows, size_t count,
    const uint32_t *slots, const uint16_t *x, const int8_t *signs, uint16_t *output) {
    @autoreleasepool {
        if (!source || !slots || !x || !signs || !output ||
            !rows || rows>4 || !count || count>8) return 0;
        native_qwen4_route_job jobs[8]={0};
        for (size_t i=0;i<count;++i) {
            jobs[i].token=slots[i]/8;
            jobs[i].scatter=slots[i];
        }
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue=[dev newCommandQueue];
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        id<MTLBuffer> input=[dev newBufferWithBytes:x length:rows*4096
            options:MTLResourceStorageModeShared];
        id<MTLBuffer> s=[dev newBufferWithBytes:signs length:2048
            options:MTLResourceStorageModeShared];
        // One extra row catches overruns even at the maximum job count.
        const size_t bytes=9*4096;
        id<MTLBuffer> out=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!cb || !input || !s || !out.contents) return 0;
        memset(out.contents,0xff,bytes);
        char error[2048]={0};
        native_qwen4_gu_input *pipeline=native_qwen4_gu_input_create(
            (__bridge void *)dev,source,error,sizeof(error));
        if (!pipeline) {
            fprintf(stderr,"GU input pipeline: %s\n",error);
            return 0;
        }
        int ok=native_qwen4_gu_input_encode(pipeline,(__bridge void *)cb,jobs,count,
            rows,(__bridge void *)input,(__bridge void *)s,(__bridge void *)out);
        if (ok) {
            [cb commit];
            [cb waitUntilCompleted];
            ok=cb.status==MTLCommandBufferStatusCompleted;
            if (ok) memcpy(output,out.contents,bytes);
            else NSLog(@"GU input failed: %@",cb.error);
        }
        native_qwen4_gu_input_destroy(pipeline);
        return ok;
    }
}
