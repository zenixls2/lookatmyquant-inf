#import "native_qwen4_lm5.h"
#import "native_kernel_config.h"
#include <assert.h>
@interface Fake : NSObject
@property(nonatomic, weak) id device;
@property NSUInteger length, threadExecutionWidth, maxTotalThreadsPerThreadgroup;
@property MTLCommandBufferStatus status;
@property NSUInteger builds, starts, bindings, dispatches, ends;
@end
@implementation Fake
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:@"qwen4_lm5_t1"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)error {
    assert(fn == self && !error);
    ++_builds;
    return self;
}
- (id)computeCommandEncoder { ++_starts; _bindings = 0; return self; }
- (void)setComputePipelineState:(id)p { assert(p == self); }
- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    assert(b && i == _bindings && o == 4 * (i + 1));
    ++_bindings;
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bindings == 5 && g.width == 1024 && t.width == 32);
    assert(g.height == 1 && g.depth == 1 && t.height == 1 && t.depth == 1);
    ++_dispatches;
}
- (void)endEncoding { ++_ends; }
@end

int main(int argc, char **argv) {
    @autoreleasepool {
        assert(argc == 2);
        Fake *d = [Fake new], *other = [Fake new];
        d.device = d;
        d.threadExecutionWidth = 32;
        d.maxTotalThreadsPerThreadgroup = 512;
        assert(!setenv("NATIVE_QWEN4_LM5_T1", "1", 1));
        assert(native_kernel_configure(@".", nil));
        NSError *error = nil;
        assert(![[NativeQwen4LM5 alloc] initWithLibrary:(id)d error:&error]);
        assert(error.code == 2 && !d.builds);
        assert(native_kernel_configure(@".", @(argv[1])));
        d.threadExecutionWidth = 16;
        assert(![[NativeQwen4LM5 alloc] initWithLibrary:(id)d error:NULL]);
        d.threadExecutionWidth = 32;
        d.maxTotalThreadsPerThreadgroup = 31;
        assert(![[NativeQwen4LM5 alloc] initWithLibrary:(id)d error:NULL]);
        d.maxTotalThreadsPerThreadgroup = 32;
        d.builds = 0;
        NativeQwen4LM5 *leaf = [[NativeQwen4LM5 alloc] initWithLibrary:(id)d error:NULL];
        NSUInteger off[] = {4, 8, 12, 16, 20};
        NSUInteger sizes[] = {4096, 10485760, 128, 16384, 32768};
        id<MTLBuffer> b[5];
        for (int i = 0; i < 5; ++i) {
            Fake *f = [Fake new];
            f.device = d;
            f.length = sizes[i] + off[i];
            b[i] = (id)f;
        }
#define RUN [leaf encode:(id)d buffers:b offsets:off count:5]
        assert(leaf && ![leaf encode:(id)d buffers:b offsets:off count:4]);
        assert(![leaf encode:(id)d buffers:NULL offsets:off count:5]);
        assert(![leaf encode:(id)d buffers:b offsets:NULL count:5]);
        other.device = other;
        assert(![leaf encode:(id)other buffers:b offsets:off count:5]);
        d.status = MTLCommandBufferStatusCommitted;
        assert(!RUN);
        d.status = MTLCommandBufferStatusNotEnqueued;
        for (int i = 0; i < 5; ++i) {
            Fake *f = (id)b[i];
            b[i] = nil;
            assert(!RUN);
            b[i] = (id)f;
            f.device = other;
            assert(!RUN);
            f.device = d;
            --f.length;
            assert(!RUN);
            ++f.length;
            NSUInteger saved = off[i];
            off[i] -= 2;
            assert(!RUN);
            off[i] = NSUIntegerMax - 3;
            assert(!RUN);
            off[i] = saved;
        }
        id<MTLBuffer> y = b[4];
        b[4] = b[1];
        assert(!RUN);
        b[4] = y;
        assert(!d.starts);
        assert(RUN && RUN);
        assert(d.builds == 1 && d.starts == 2 && d.dispatches == 2 && d.ends == 2);
    }
}
