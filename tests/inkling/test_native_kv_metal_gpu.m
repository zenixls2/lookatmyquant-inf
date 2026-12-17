#import "native_kv_metal.h"

/* Test-only bridge. No MLX runtime or intermediate readbacks. */
int run_kv(const char *source_path, native_kv_config config, int commit,
           void *const host[9], double *milliseconds) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:
            [NSString stringWithUTF8String:source_path]
            encoding:NSUTF8StringEncoding error:&error];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
        if (!library) { NSLog(@"%@", error); return 0; }
        id<MTLComputePipelineState> attention = [device newComputePipelineStateWithFunction:
            [library newFunctionWithName:@"native_kv_attention"] error:&error];
        id<MTLComputePipelineState> append = [device newComputePipelineStateWithFunction:
            [library newFunctionWithName:@"native_kv_append"] error:&error];
        size_t sizes[9];
        if (!attention || !append || !native_kv_sizes(&config, commit, sizes)) return 0;
        id<MTLBuffer> buffers[9];
        for (unsigned i = 0; i < 9; ++i) {
            buffers[i] = [device newBufferWithBytes:host[i] length:sizes[i]
                                         options:MTLResourceStorageModeShared];
            if (!buffers[i]) return 0;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        native_kv_transaction slots[2] = {{.committed = config}, {.committed = config}};
        size_t count = commit == 2 ? 2 : 1;
        id<MTLBuffer> second[9];
        if (count == 2) {
            for (unsigned i = 0; i < 9; ++i) second[i] = buffers[i];
            for (unsigned i = 1; i <= 2; ++i) {
                second[i] = [device newBufferWithBytes:host[i] length:sizes[i]
                                             options:MTLResourceStorageModeShared];
                if (!second[i]) return 0;
            }
        }
        native_kv_config view;
        if (!native_kv_group_begin(slots, count, config.tokens)) return 0;
        for (size_t i = 0; i < count; ++i) {
            if (!native_kv_visit(&slots[i], config.tokens, commit != 0, &view) ||
                !native_kv_encode(encoder, attention, append, view, commit != 0,
                                  i ? second : buffers) ||
                (commit && !native_kv_stage(&slots[i], config.tokens))) return 0;
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"%@", command.error);
            return 0;
        }
        *milliseconds = (command.GPUEndTime - command.GPUStartTime) * 1000;
        if (!native_kv_group_finish(slots, count, commit == 2 ? 3 : commit ? config.tokens : 0)) return 0;
        if (commit == 2) {
            /* Retry after rejecting five rows. Distinct replacement K/V
             * makes accidental visibility of the rejected suffix detectable. */
            id<MTLBuffer> retry[9];
            for (unsigned i = 0; i < 9; ++i) retry[i] = buffers[i];
            retry[3] = buffers[4];
            retry[4] = buffers[3];
            command = [queue commandBuffer];
            encoder = [command computeCommandEncoder];
            if (!native_kv_group_begin(slots, count, config.tokens)) return 0;
            for (size_t i = 0; i < count; ++i) {
                retry[1] = i ? second[1] : buffers[1];
                retry[2] = i ? second[2] : buffers[2];
                if (!native_kv_visit(&slots[i], config.tokens, 1, &view) ||
                    !native_kv_encode(encoder, attention, append, view, 0, retry) ||
                    !native_kv_encode(encoder, attention, append, view, 1, retry) ||
                    !native_kv_stage(&slots[i], config.tokens)) return 0;
            }
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted ||
                !native_kv_group_finish(slots, count, config.tokens)) return 0;
            *milliseconds += (command.GPUEndTime - command.GPUStartTime) * 1000;
            for (size_t i = 0; i < count; ++i)
                if (slots[i].committed.old != config.old + 3 + config.tokens) return 0;
            for (unsigned i = 1; i <= 2; ++i)
                if (memcmp(second[i].contents, buffers[i].contents, sizes[i])) return 0;
        }
        for (unsigned i = 0; i < 9; ++i) memcpy(host[i], buffers[i].contents, sizes[i]);
        return 1;
    }
}
