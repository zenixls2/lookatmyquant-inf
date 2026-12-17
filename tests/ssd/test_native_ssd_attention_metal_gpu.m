#import "native_ssd_attention_metal.h"
#import "native_kv_metal.h"
#import <QuartzCore/QuartzCore.h>

/* Compile once per case; warm up once, then measure serial completed dispatches.
 * Shared buffer allocation/copy is timed independently of GPU execution. */
int run_ssd_fixture(const char *path, native_ssd_attention_config sparse,
                    native_kv_config dense, int resident, void *const *host,
                    unsigned repeats, double timing[3], size_t *allocated) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        if (!device || !repeats) return 0;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
        if (!library) { NSLog(@"%@", error); return 0; }
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:
            [library newFunctionWithName:resident ? @"native_kv_attention" : @"native_ssd_attention"] error:&error];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        size_t sizes[9];
        if (!pipeline || !queue || !(resident ? native_kv_sizes(&dense, 0, sizes) :
            native_ssd_attention_sizes(&sparse, sizes))) return 0;
        if (!resident && !native_ssd_attention_validate(sparse, host[2], host[3])) return 0;
        unsigned count = resident ? 9 : 8;
        id<MTLBuffer> buffers[9];
        *allocated = 0;
        double start = CACurrentMediaTime();
        for (unsigned i = 0; i < count; ++i) {
            buffers[i] = [device newBufferWithBytes:host[i] length:sizes[i]
                                              options:MTLResourceStorageModeShared];
            if (!buffers[i]) return 0;
            *allocated += buffers[i].length;
        }
        timing[0] = (CACurrentMediaTime() - start) * 1000;
        timing[1] = timing[2] = 0;
        for (unsigned i = 0; i <= repeats; ++i) {
            @autoreleasepool {
                start = CACurrentMediaTime();
                id<MTLCommandBuffer> command = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                int ok = resident ? native_kv_encode(encoder, pipeline, nil, dense, 0, buffers) :
                    native_ssd_attention_encode(encoder, pipeline, sparse, buffers);
                if (!ok) return 0;
                [encoder endEncoding];
                [command commit];
                [command waitUntilCompleted];
                if (command.status != MTLCommandBufferStatusCompleted) {
                    NSLog(@"%@", command.error); return 0;
                }
                if (i) {
                    timing[1] += (command.GPUEndTime - command.GPUStartTime) * 1000 / repeats;
                    timing[2] += (CACurrentMediaTime() - start) * 1000 / repeats;
                }
            }
        }
        memcpy(host[count-1], buffers[count-1].contents, sizes[count-1]);
        return 1;
    }
}
