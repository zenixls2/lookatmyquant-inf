#include "native_dflash2_metal.h"
#include "native_dflash2_quant.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { H = 2304, L = 8, Q = 4096, K = 1024, F = 6912, C = 576, N = 5, KEEP = 2040 };
enum {
    W_INPUT_NORM, W_ATT_CONV_PROJ, W_ATT_CONV, W_Q, W_K, W_V, W_Q_NORM, W_K_NORM,
    W_O, W_POST_NORM, W_MLP_CONV_PROJ, W_MLP_CONV, W_GATE, W_UP, W_DOWN, W_COUNT
};
/* Only initialization resolves names. Strong ivars retain these handles for the
 * instance lifetime, independently of the setup dictionaries. */
@interface DFMetal : NSObject {
@public
    id<MTLBuffer> layerWeights[N][W_COUNT];
    id<MTLBuffer> layerAffine[N][W_COUNT];
    id<MTLBuffer> fcWeight, fcAffine, hiddenNormWeight, finalNormWeight;
}
@property id<MTLDevice> device;
@property id<MTLCommandQueue> queue;
@property BOOL tiledProjection;
@property NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes;
@property NSMutableDictionary<NSString *, id<MTLBuffer>> *weights, *affine;
@property NSMutableDictionary<NSString *, id<MTLBuffer>> *work;
@property NSArray<id<MTLBuffer>> *keys, *values, *nextKeys, *nextValues;
@end
@implementation DFMetal
@end
static id<MTLBuffer> buffer(DFMetal *m, size_t bytes) {
    return [m.device newBufferWithLength:bytes
                                 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
}
static NSString *name(int layer, NSString *suffix) {
    return [NSString stringWithFormat:@"layers.%d.%@", layer, suffix];
}
void *dflash2_metal_create(const tensor_store *store, const char *library, int quantize) {
    @autoreleasepool {
        DFMetal *m = [DFMetal new];
        m.device = MTLCreateSystemDefaultDevice();
        m.queue = [m.device newCommandQueue];
        if (!m.queue || !library)
            return NULL;
        id<MTLLibrary> lib = [m.device newLibraryWithURL:[NSURL fileURLWithPath:@(library)] error:nil];
        if (!lib)
            return NULL;
        m.pipes = [NSMutableDictionary new];
        m.weights = [NSMutableDictionary new];
        m.affine = [NSMutableDictionary new];
        m.work = [NSMutableDictionary new];
        const char *tiled = getenv("NATIVE_DFLASH2_TILED_PROJECTION");
        m.tiledProjection = tiled && !strcmp(tiled, "1");
        const char *mlx = getenv("NATIVE_DFLASH2_MLX_QUANT");
        BOOL mlxQuant = mlx && !strcmp(mlx, "1");
        NSMutableArray *kernels = [@[ @"project", @"project_q4", @"norm", @"rope", @"conv",
                                      @"add", @"swiglu", @"attention" ] mutableCopy];
        if (m.tiledProjection)
            [kernels addObjectsFromArray:@[ @"project_context", @"project_context_q4",
                                            @"project_block", @"project_block_q4" ]];
        for (NSString *key in kernels) {
            id<MTLFunction> fn = [lib newFunctionWithName:[@"df_" stringByAppendingString:key]];
            if (!fn)
                return NULL;
            id<MTLComputePipelineState> pipe = [m.device newComputePipelineStateWithFunction:fn error:nil];
            NSUInteger requiredThreads = [key hasPrefix:@"project_"] && ![key isEqualToString:@"project_q4"]
                ? 128 : 256;
            if (!pipe || pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < requiredThreads)
                return NULL;
            m.pipes[key] = pipe;
        }
        for (size_t i = 0; i < store->count; ++i) {
            const tensor *t = &store->items[i];
            NSString *key = @(t->name);
            if ([key hasSuffix:@"codebook"])
                continue;
            if (strcmp(t->dtype, "BF16"))
                return NULL;
            BOOL packed = quantize && t->rank == 2 && t->shape[1] % 64 == 0 &&
                          ![key containsString:@"_conv"] && ![key containsString:@"candidate_selector"];
            id<MTLBuffer> w = buffer(m, packed ? t->bytes / 4 : t->bytes);
            if (!w)
                return NULL;
            if (packed) {
                size_t groups = t->shape[0] * t->shape[1] / 64;
                id<MTLBuffer> affine = buffer(m, groups * 2 * sizeof(float));
                if (!affine)
                    return NULL;
                int ok = mlxQuant
                    ? dflash2_quant_group64_mlx((const uint16_t *)t->data, groups, w.contents, affine.contents)
                    : dflash2_quant_group64((const uint16_t *)t->data, groups, w.contents, affine.contents);
                if (!ok)
                    return NULL;
                m.affine[key] = affine;
            } else
                memcpy(w.contents, t->data, t->bytes);
            m.weights[key] = w;
        }
        NSString *suffixes[W_COUNT] = {
            @"input_layernorm.weight", @"attention_conv.kernel_projection.weight",
            @"attention_conv.base_kernel", @"self_attn.q_proj.weight", @"self_attn.k_proj.weight",
            @"self_attn.v_proj.weight", @"self_attn.q_norm.weight", @"self_attn.k_norm.weight",
            @"self_attn.o_proj.weight", @"post_attention_layernorm.weight",
            @"mlp_conv.kernel_projection.weight", @"mlp_conv.base_kernel",
            @"mlp.gate_proj.weight", @"mlp.up_proj.weight", @"mlp.down_proj.weight"
        };
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < W_COUNT; ++j) {
                NSString *key = name(i, suffixes[j]);
                m->layerWeights[i][j] = m.weights[key];
                m->layerAffine[i][j] = m.affine[key];
            }
        m->fcWeight = m.weights[@"fc.weight"];
        m->fcAffine = m.affine[@"fc.weight"];
        m->hiddenNormWeight = m.weights[@"hidden_norm.weight"];
        m->finalNormWeight = m.weights[@"norm.weight"];
        NSDictionary *sizes = @{
            @"taps" : @(KEEP * 4 * H),
            @"ctx" : @(KEEP * H),
            @"x" : @(L * H),
            @"a" : @(L * H),
            @"b" : @(L * H),
            @"y" : @(L * H),
            @"delta" : @(L * C),
            @"q" : @(L * Q),
            @"att" : @(L * Q),
            @"gate" : @(L * F),
            @"up" : @(L * F)
        };
        for (NSString *key in sizes) {
            id<MTLBuffer> b = buffer(m, [sizes[key] unsignedLongLongValue] * sizeof(float));
            if (!b)
                return NULL;
            m.work[key] = b;
        }
        NSMutableArray *arrays[4];
        for (int i = 0; i < 4; ++i) {
            arrays[i] = [NSMutableArray new];
            for (int j = 0; j < N; ++j) {
                id<MTLBuffer> b = buffer(m, 2048 * K * sizeof(float));
                if (!b)
                    return NULL;
                [arrays[i] addObject:b];
            }
        }
        m.keys = arrays[0];
        m.values = arrays[1];
        m.nextKeys = arrays[2];
        m.nextValues = arrays[3];
        return (__bridge_retained void *)m;
    }
}
void dflash2_metal_destroy(void *opaque) {
    if (opaque)
        CFRelease(opaque);
}
static id<MTLComputeCommandEncoder> encoder(DFMetal *m, id<MTLCommandBuffer> cb, NSString *pipe) {
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:m.pipes[pipe]];
    return e;
}
static void buffers(id<MTLComputeCommandEncoder> e, id<MTLBuffer> const __unsafe_unretained *args,
                    NSUInteger count) {
    for (NSUInteger i = 0; i < count; ++i)
        [e setBuffer:args[i] offset:0 atIndex:i];
}
/* Fixed C arrays have automatic storage; unsafe references avoid ARC
 * retain/release traffic. The DFMetal instance owns every referenced buffer. */
#define BIND_BUFFERS(e, ...) do { \
    id<MTLBuffer> const __unsafe_unretained args[] = { __VA_ARGS__ }; \
    buffers(e, args, sizeof(args) / sizeof(args[0])); \
} while (0)
static void grid(id<MTLComputeCommandEncoder> e, NSUInteger count) {
    [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
}
static void project(DFMetal *m, id<MTLCommandBuffer> cb, id<MTLBuffer> weight, id<MTLBuffer> a,
                    id<MTLBuffer> x, id<MTLBuffer> y,
                    uint32_t rows, uint32_t n, uint32_t k, uint32_t offset) {
    NSString *pipe = a ? @"project_q4" : @"project";
    uint32_t colsPerGroup = 4, rowsPerGroup = 8;
    if (m.tiledProjection && n % 32 == 0 && k % 64 == 0) {
        colsPerGroup = 32;
        if (rows > 8) {
            pipe = a ? @"project_context_q4" : @"project_context";
            rowsPerGroup = 32;
        } else {
            pipe = a ? @"project_block_q4" : @"project_block";
        }
    }
    id<MTLComputeCommandEncoder> e = encoder(m, cb, pipe);
    uint32_t p[] = {rows, n, k, offset};
    BIND_BUFFERS(e, x, weight, y);
    [e setBytes:p length:sizeof(p) atIndex:3];
    if (a)
        [e setBuffer:a offset:0 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake((n + colsPerGroup - 1) / colsPerGroup, (rows + rowsPerGroup - 1) / rowsPerGroup, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
}
static void norm(DFMetal *m, id<MTLCommandBuffer> cb, id<MTLBuffer> weight, id<MTLBuffer> x, id<MTLBuffer> y,
                 uint32_t rows, uint32_t width, uint32_t offset) {
    id<MTLComputeCommandEncoder> e = encoder(m, cb, @"norm");
    uint32_t p[] = {width, offset};
    BIND_BUFFERS(e, x, weight, y);
    [e setBytes:p length:sizeof(p) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
}
static void rope(DFMetal *m, id<MTLCommandBuffer> cb, id<MTLBuffer> x, uint32_t rows, uint32_t heads,
                 uint32_t offset, uint64_t start) {
    id<MTLComputeCommandEncoder> e = encoder(m, cb, @"rope");
    struct {
        uint32_t heads, offset;
        uint64_t start;
    } p = {heads, offset, start};
    BIND_BUFFERS(e, x);
    [e setBytes:&p length:sizeof(p) atIndex:1];
    grid(e, rows * heads * 64);
}
static void conv(DFMetal *m, id<MTLCommandBuffer> cb, id<MTLBuffer> weight, id<MTLBuffer> x, id<MTLBuffer> delta,
                 id<MTLBuffer> y, uint32_t side) {
    id<MTLComputeCommandEncoder> e = encoder(m, cb, @"conv");
    BIND_BUFFERS(e, x, delta, weight, y);
    [e setBytes:&side length:sizeof(side) atIndex:4];
    grid(e, L * H);
}
static void binary(DFMetal *m, id<MTLCommandBuffer> cb, NSString *op, id<MTLBuffer> x, id<MTLBuffer> y,
                   size_t count) {
    id<MTLComputeCommandEncoder> e = encoder(m, cb, op);
    BIND_BUFFERS(e, x, y);
    grid(e, count);
}
static int finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}
int dflash2_metal_push(void *opaque, const float *taps, size_t take, size_t count, uint64_t start) {
    @autoreleasepool {
        DFMetal *m = (__bridge DFMetal *)opaque;
        id<MTLCommandBuffer> cb = [m.queue commandBuffer];
        if (!cb)
            return 0;
        uint32_t old = (uint32_t)MIN(count, KEEP - take), off = old * K;
        BOOL compact = old < count;
        NSArray *keys = compact ? m.nextKeys : m.keys, *values = compact ? m.nextValues : m.values;
        memcpy([m.work[@"taps"] contents], taps, take * 4 * H * sizeof(float));
        if (compact && old) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int i = 0; i < N; ++i) {
                [blit copyFromBuffer:m.keys[i]
                         sourceOffset:(count - old) * K * sizeof(float)
                             toBuffer:m.nextKeys[i]
                    destinationOffset:0
                                 size:off * sizeof(float)];
                [blit copyFromBuffer:m.values[i]
                         sourceOffset:(count - old) * K * sizeof(float)
                             toBuffer:m.nextValues[i]
                    destinationOffset:0
                                 size:off * sizeof(float)];
            }
            [blit endEncoding];
        }
        id<MTLBuffer> ctx = m.work[@"ctx"];
        project(m, cb, m->fcWeight, m->fcAffine, m.work[@"taps"], ctx, (uint32_t)take, H, 4 * H, 0);
        norm(m, cb, m->hiddenNormWeight, ctx, ctx, (uint32_t)take, H, 0);
        for (int i = 0; i < N; ++i) {
            project(m, cb, m->layerWeights[i][W_K], m->layerAffine[i][W_K], ctx, keys[i], (uint32_t)take, K, H, off);
            project(m, cb, m->layerWeights[i][W_V], m->layerAffine[i][W_V], ctx, values[i], (uint32_t)take, K, H, off);
            norm(m, cb, m->layerWeights[i][W_K_NORM], keys[i], keys[i], (uint32_t)take * 8, 128, off);
            rope(m, cb, keys[i], (uint32_t)take, 8, off, start);
        }
        if (!finish(cb))
            return 0;
        if (compact) {
            NSArray *tmp = m.keys;
            m.keys = m.nextKeys;
            m.nextKeys = tmp;
            tmp = m.values;
            m.values = m.nextValues;
            m.nextValues = tmp;
        }
        return 1;
    }
}
int dflash2_metal_hidden(void *opaque, const float *emb, float *hidden, size_t count, uint64_t start) {
    @autoreleasepool {
        DFMetal *m = (__bridge DFMetal *)opaque;
        id<MTLCommandBuffer> cb = [m.queue commandBuffer];
        if (!cb)
            return 0;
        id<MTLBuffer> x = m.work[@"x"], a = m.work[@"a"], b = m.work[@"b"], y = m.work[@"y"],
                      d = m.work[@"delta"], q = m.work[@"q"], att = m.work[@"att"], g = m.work[@"gate"],
                      u = m.work[@"up"];
        memcpy(x.contents, emb, L * H * sizeof(float));
        uint32_t off = (uint32_t)count * K, total = (uint32_t)count + L;
        for (int i = 0; i < N; ++i) {
#define P(s, in, out, n, k, o) project(m, cb, m->layerWeights[i][s], m->layerAffine[i][s], in, out, L, n, k, o)
#define NORM(s, in, out, r, w, o) norm(m, cb, m->layerWeights[i][s], in, out, r, w, o)
            NORM(W_INPUT_NORM, x, a, L, H, 0);
            P(W_ATT_CONV_PROJ, a, d, C, H, 0);
            conv(m, cb, m->layerWeights[i][W_ATT_CONV], a, d, b, 0);
            P(W_Q, b, q, Q, H, 0);
            P(W_K, b, m.keys[i], K, H, off);
            P(W_V, b, m.values[i], K, H, off);
            NORM(W_Q_NORM, q, q, L * 32, 128, 0);
            NORM(W_K_NORM, m.keys[i], m.keys[i], L * 8, 128, off);
            rope(m, cb, q, L, 32, 0, start);
            rope(m, cb, m.keys[i], L, 8, off, start);
            id<MTLComputeCommandEncoder> e = encoder(m, cb, @"attention");
            BIND_BUFFERS(e, q, m.keys[i], m.values[i], att);
            [e setBytes:&total length:sizeof(total) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(L * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            P(W_O, att, y, H, Q, 0);
            conv(m, cb, m->layerWeights[i][W_ATT_CONV], y, d, b, 1);
            binary(m, cb, @"add", x, b, L * H);
            NORM(W_POST_NORM, x, a, L, H, 0);
            P(W_MLP_CONV_PROJ, a, d, C, H, 0);
            conv(m, cb, m->layerWeights[i][W_MLP_CONV], a, d, b, 0);
            P(W_GATE, b, g, F, H, 0);
            P(W_UP, b, u, F, H, 0);
            binary(m, cb, @"swiglu", g, u, L * F);
            P(W_DOWN, g, y, H, F, 0);
            conv(m, cb, m->layerWeights[i][W_MLP_CONV], y, d, b, 1);
            binary(m, cb, @"add", x, b, L * H);
#undef NORM
#undef P
        }
        norm(m, cb, m->finalNormWeight, x, x, L, H, 0);
        if (!finish(cb))
            return 0;
        memcpy(hidden, x.contents, L * H * sizeof(float));
        return 1;
    }
}
/* Selector and arbitrary diagnostics remain on the CPU reference. */
