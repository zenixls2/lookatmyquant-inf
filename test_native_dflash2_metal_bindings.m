/* CPU-only command-encoder mock: includes implementation to test static helpers.
 * No MTLDevice is created and no GPU commands are submitted. */
#include "native_dflash2_metal.m"
#include <assert.h>

@interface DFTestEncoder : NSObject {
@public
    id<MTLBuffer> bound[5];
    uint8_t params[32];
    NSUInteger paramSize, paramIndex;
    id pipeline;
    MTLSize groups, threads;
    BOOL ended, dispatchedThreads;
}
@end
@implementation DFTestEncoder
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(offset == 0 && i < 5);
    bound[i] = b;
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)i {
    assert(length <= sizeof(params));
    memcpy(params, bytes, length);
    paramSize = length;
    paramIndex = i;
}
- (void)setComputePipelineState:(id)p { pipeline = p; }
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    groups = g;
    threads = t;
}
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    dispatchedThreads = YES;
    groups = g;
    threads = t;
}
- (void)endEncoding { ended = YES; }
@end

@interface DFTestCommandBuffer : NSObject
@property DFTestEncoder *encoder;
@end
@implementation DFTestCommandBuffer
- (id)computeCommandEncoder { return self.encoder; }
@end

static DFTestEncoder *reset(DFTestCommandBuffer *cb) {
    cb.encoder = [DFTestEncoder new];
    return cb.encoder;
}
static void check(DFTestEncoder *e, id x, id w, id y, NSUInteger index) {
    assert(e->bound[0] == x && e->bound[1] == w && e->bound[2] == y);
    assert(e->ended && e->paramIndex == index);
}
int main(void) {
    @autoreleasepool {
        DFMetal *m = [DFMetal new];
        m.pipes = [NSMutableDictionary new];
        for (NSString *key in @[@"project", @"project_q4", @"project_block", @"project_block_q4",
                                @"project_context", @"project_context_q4", @"norm", @"rope",
                                @"conv", @"add", @"swiglu", @"attention"])
            m.pipes[key] = (id)[NSObject new];
        id<MTLBuffer> x = (id)[NSObject new], w = (id)[NSObject new];
        id<MTLBuffer> y = (id)[NSObject new], a = (id)[NSObject new];
        DFTestCommandBuffer *mock = [DFTestCommandBuffer new];
        id<MTLCommandBuffer> cb = (id)mock;
        for (int tiled = 0; tiled < 2; ++tiled)
            for (int quant = 0; quant < 2; ++quant)
                for (int context = 0; context < 2; ++context) {
                    m.tiledProjection = tiled;
                    uint32_t rows = context ? 65 : 8, n = 128, k = 64, offset = 1024;
                    DFTestEncoder *e = reset(mock);
                    project(m, cb, w, quant ? a : nil, x, y, rows, n, k, offset);
                    check(e, x, w, y, 3);
                    uint32_t p[] = {rows, n, k, offset};
                    assert(e->paramSize == sizeof(p) && !memcmp(e->params, p, sizeof(p)));
                    NSString *key = tiled
                        ? (context ? (quant ? @"project_context_q4" : @"project_context")
                                   : (quant ? @"project_block_q4" : @"project_block"))
                        : (quant ? @"project_q4" : @"project");
                    assert(e->pipeline == m.pipes[key]);
                    assert(e->bound[4] == (quant ? a : nil));
                    uint32_t cols = tiled ? 32 : 4, rg = tiled && context ? 32 : 8;
                    assert(e->groups.width == (n + cols - 1) / cols);
                    assert(e->groups.height == (rows + rg - 1) / rg && e->groups.depth == 1);
                    assert(e->threads.width == 128 && !e->dispatchedThreads);
                }
        /* Misaligned dimensions retain the original untiled fallback. */
        DFTestEncoder *e = reset(mock);
        project(m, cb, w, a, x, y, 9, 33, 63, 7);
        assert(e->pipeline == m.pipes[@"project_q4"] && e->groups.width == 9 && e->groups.height == 2);
        e = reset(mock);
        norm(m, cb, w, x, y, 8, 128, 1024);
        check(e, x, w, y, 3);
        uint32_t np[] = {128, 1024};
        assert(e->paramSize == sizeof(np) && !memcmp(e->params, np, sizeof(np)));
        assert(e->groups.width == 8 && e->threads.width == 32);
        e = reset(mock);
        rope(m, cb, x, 8, 32, 1024, UINT64_C(0x123456789));
        assert(e->bound[0] == x && e->paramIndex == 1 && e->paramSize == 16);
        uint32_t rp[2];
        uint64_t start;
        memcpy(rp, e->params, sizeof(rp));
        memcpy(&start, e->params + 8, sizeof(start));
        assert(rp[0] == 32 && rp[1] == 1024 && start == UINT64_C(0x123456789));
        assert(e->groups.width == 8 * 32 * 64 && e->threads.width == 128 && e->ended);
        for (uint32_t side = 0; side < 2; ++side) {
            e = reset(mock);
            conv(m, cb, w, x, a, y, side);
            assert(e->bound[0] == x && e->bound[1] == a && e->bound[2] == w && e->bound[3] == y);
            assert(e->paramIndex == 4 && e->paramSize == sizeof(side));
            assert(!memcmp(e->params, &side, sizeof(side)) && e->groups.width == L * H && e->ended);
        }
        for (NSString *op in @[@"add", @"swiglu"]) {
            e = reset(mock);
            binary(m, cb, op, x, y, 123);
            assert(e->bound[0] == x && e->bound[1] == y && e->pipeline == m.pipes[op]);
            assert(e->groups.width == 123 && e->ended);
        }
        e = reset(mock);
        BIND_BUFFERS((id)e, x, w, y, a);
        assert(e->bound[0] == x && e->bound[1] == w && e->bound[2] == y && e->bound[3] == a);
    }
    return 0;
}
