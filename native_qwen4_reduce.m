#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_reduce.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_reduce.m with -fobjc-arc"
#endif

struct native_qwen4_reduce {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_reduce *native_qwen4_reduce_create(void *device, const char *source,
    char *error, size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=[MTLCompileOptions new];
        if (@available(macOS 14.0,*)) opts.languageVersion=MTLLanguageVersion3_1;
        else return NULL;
        if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_reduce"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup<256) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String?:
                         "unsupported reduction pipeline");
            return NULL;
        }
        native_qwen4_reduce *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        return s;
    }
}

void native_qwen4_reduce_destroy(native_qwen4_reduce *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

static int overlap(uint64_t a, uint64_t b, size_t na, size_t nb) {
    return a<b ? b-a<na : a-b<nb;
}

int native_qwen4_reduce_encode(native_qwen4_reduce *s, void *command,
    void *routes, void *top_w, void *shared, void *output, size_t rows) {
    if (!s || !command || !rows || rows>4) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->pipeline.device;
    if (cb.device!=dev) return 0;
    id<MTLBuffer> b[]={(__bridge id<MTLBuffer>)routes,(__bridge id<MTLBuffer>)top_w,
                       (__bridge id<MTLBuffer>)shared,(__bridge id<MTLBuffer>)output};
    const size_t bytes[]={rows*8*2048*4,rows*8*4,rows*2048*2,rows*2048*2};
    for (unsigned i=0;i<4;++i)
        if (!b[i] || b[i].device!=dev || b[i].length<bytes[i]) return 0;
    for (unsigned i=0;i<3;++i) {
        if (b[i]==b[3]) return 0;
        if (@available(macOS 13.0,*)) {
            uint64_t a=b[i].gpuAddress, o=b[3].gpuAddress;
            if (a && o && overlap(a,o,bytes[i],bytes[3])) return 0;
        }
        if (b[i].storageMode==MTLStorageModeShared && b[3].storageMode==MTLStorageModeShared &&
            overlap((uintptr_t)b[i].contents,(uintptr_t)b[3].contents,bytes[i],bytes[3]))
            return 0;
    }
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:s->pipeline];
    for (unsigned i=0;i<4;++i) [encoder setBuffer:b[i] offset:0 atIndex:i];
    [encoder dispatchThreadgroups:MTLSizeMake(rows*8,1,1)
            threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];
    return 1;
}
