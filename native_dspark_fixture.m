/* Optional standalone GPU smoke and stage timing. Run only in the serialized lane. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_dspark_metal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static void finish(id<MTLCommandBuffer> cb, const char *stage) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "%s: %s\n", stage, cb.error.localizedDescription.UTF8String);
        exit(1);
    }
    printf("%s,%.9f\n", stage, cb.GPUEndTime - cb.GPUStartTime);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 4) {
            fprintf(stderr, "usage: %s CONFIG WEIGHTS METALLIB\n", argv[0]);
            return 2;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[3])]
                                                     error:nil];
        native_dspark *draft = native_dspark_create(device, library, argv[1], argv[2], 32);
        if (!draft || !queue)
            return 1;
        id<MTLBuffer> taps = [device newBufferWithLength:4 * 4 * 2304 * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> anchor = [device newBufferWithLength:2304 * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> token = [device newBufferWithLength:sizeof(uint32_t)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> hidden = [device newBufferWithLength:2304 * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
        if (!taps || !anchor || !token || !hidden)
            return 1;
        for (size_t i = 0; i < taps.length / 4; ++i)
            ((float *)taps.contents)[i] = sinf((float)i * .137f);
        for (size_t i = 0; i < anchor.length / 4; ++i)
            ((float *)anchor.contents)[i] = cosf((float)i * .123f);
        puts("stage,gpu_seconds");
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!native_dspark_encode_push(draft, cb, taps, 4, 0))
            return 1;
        finish(cb, "context");
        if (!native_dspark_finish_push(draft, 1))
            return 1;
        cb = [queue commandBuffer];
        if (!native_dspark_encode_backbone(draft, cb, anchor))
            return 1;
        finish(cb, "backbone");
        const float *backbone = native_dspark_backbone_hidden(draft).contents;
        for (size_t i = 0; i < 8 * 2304; ++i)
            if (!isfinite(backbone[i]))
                return 1;
        /* Fixed teacher-forced IDs; target argmax is provided by integration. */
        for (uint32_t s = 1; s < 8; ++s) {
            *(uint32_t *)token.contents = 100 + s;
            cb = [queue commandBuffer];
            if (!native_dspark_encode_step(draft, cb, s, token, hidden))
                return 1;
            finish(cb, "markov");
            for (size_t i = 0; i < 2304; ++i)
                if (!isfinite(((float *)hidden.contents)[i]))
                    return 1;
        }
        native_dspark_free(draft);
        return 0;
    }
}
