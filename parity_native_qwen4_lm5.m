#import "native_qwen4_lm5.h"
int project(const char *path, void **data, const NSUInteger *sizes) {
    @autoreleasepool {
        static NativeQwen4LM5 *leaf;
        static id<MTLCommandQueue> queue;
        if (!leaf) {
            id<MTLDevice> d = MTLCreateSystemDefaultDevice();
            NSURL *url = [NSURL fileURLWithPath:@(path)];
            id<MTLLibrary> lib = [d newLibraryWithURL:url error:NULL];
            leaf = [[NativeQwen4LM5 alloc] initWithLibrary:lib error:NULL];
            queue = [d newCommandQueue];
        }
        id<MTLBuffer> b[5];
        NSUInteger offsets[5] = {0};
        for (int i = 0; i < 5; ++i)
            b[i] = [queue.device newBufferWithBytes:data[i] length:sizes[i]
                                            options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (![leaf encode:cb buffers:b offsets:offsets count:5]) return 0;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return 0;
        memcpy(data[4], b[4].contents, sizes[4]);
        return 1;
    }
}
