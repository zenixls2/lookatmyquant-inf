#ifndef LAMQ_METAL_H
#define LAMQ_METAL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

// Shared across isolated decoder libraries. Keep the platform language
// default for kernels which do not require Metal 3.1 (e.g. FP16 gates).
static inline MTLCompileOptions *lamq_safe_options(BOOL require31) {
    MTLCompileOptions *opts=[MTLCompileOptions new];
    if (require31) {
        if (@available(macOS 14.0,*)) opts.languageVersion=MTLLanguageVersion3_1;
        else return nil;
    }
    if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
    else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
    }
    return opts;
}

// A width of zero permits any SIMD width. Thread count is always required.
typedef struct {
    __unsafe_unretained NSString *name;
    NSUInteger threads, simd;
} LamqKernel;

static inline id<MTLComputePipelineState> lamq_pipeline(id<MTLDevice> dev,
    id<MTLLibrary> lib, LamqKernel kernel, NSError **failure) {
    id<MTLFunction> fn=[lib newFunctionWithName:kernel.name];
    id<MTLComputePipelineState> p=fn ?
        [dev newComputePipelineStateWithFunction:fn error:failure] : nil;
    if (!p || p.device!=dev || !kernel.threads ||
        (kernel.simd && p.threadExecutionWidth!=kernel.simd) ||
        p.maxTotalThreadsPerThreadgroup<kernel.threads) return nil;
    return p;
}

static inline id<MTLComputePipelineState> lamq_compile_kernel(id<MTLDevice> dev,
    NSString *text, MTLCompileOptions *opts, LamqKernel kernel, char *error, size_t capacity) {
    if (!dev || !text.length || !opts) return nil;
    NSError *failure=nil;
    id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
    id<MTLComputePipelineState> p=lamq_pipeline(dev,lib,kernel,&failure);
    if (!p && error && capacity)
        snprintf(error,capacity,"%s: %s",kernel.name.UTF8String,
                 failure.localizedDescription.UTF8String ?: "unsupported pipeline");
    return p;
}

static inline BOOL lamq_overlap(uint64_t a, uint64_t b, size_t na, size_t nb) {
    return a && b && (a<b ? b-a<na : a-b<nb);
}

// Whole-buffer, tracked, disjoint bindings only. Operations that allow
// aliasing, subranges or untracked hazards provide their own validation.
enum { LAMQ_MAX_BINDINGS = 31 };
static inline BOOL lamq_validate_buffers(id<MTLDevice> dev, void *const *args,
    const size_t *bytes, unsigned count) {
    if (!dev || !args || !bytes || !count || count>LAMQ_MAX_BINDINGS) return NO;
    uint64_t host[LAMQ_MAX_BINDINGS], gpu[LAMQ_MAX_BINDINGS];
    size_t sizes[LAMQ_MAX_BINDINGS];
    for (unsigned i=0;i<count;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i];
        if (!b || b.device!=dev || b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return NO;
        sizes[i]=b.length;
        if (sizes[i]<bytes[i]) return NO;
        gpu[i]=host[i]=0;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return NO;
        } else if (b.storageMode!=MTLStorageModePrivate) return NO;
        for (unsigned j=0;j<i;++j)
            if (args[i]==args[j] || lamq_overlap(host[i],host[j],sizes[i],sizes[j]) ||
                lamq_overlap(gpu[i],gpu[j],sizes[i],sizes[j])) return NO;
    }
    return YES;
}

static inline void lamq_bind(id<MTLComputeCommandEncoder> enc, void *const *args,
    unsigned count) {
    for (unsigned i=0;i<count;++i)
        [enc setBuffer:(__bridge id<MTLBuffer>)args[i] offset:0 atIndex:i];
}

// Encode only. Submission, synchronization and cache ownership stay in the graph.
static inline BOOL lamq_encode_tracked(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> p,
    void *const *args, const size_t *bytes, unsigned count, MTLSize grid, NSUInteger threads) {
    if (!cb || !p || !grid.width || !grid.height || !grid.depth ||
        !threads || threads>p.maxTotalThreadsPerThreadgroup ||
        cb.device!=p.device || !lamq_validate_buffers(p.device,args,bytes,count))
        return NO;
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return NO;
    [enc setComputePipelineState:p];
    lamq_bind(enc,args,count);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    [enc endEncoding];
    return YES;
}

#endif
