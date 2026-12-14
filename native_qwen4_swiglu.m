#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_swiglu.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_swiglu.m with -fobjc-arc"
#endif

struct native_qwen4_swiglu {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_swiglu *native_qwen4_swiglu_create(void *device, const char *source,
    char *error, size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text.length) return NULL;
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
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_swiglu"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup<256) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String?:
                         "unsupported SwiGLU pipeline");
            return NULL;
        }
        native_qwen4_swiglu *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        return s;
    }
}

void native_qwen4_swiglu_destroy(native_qwen4_swiglu *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

static int overlap(uint64_t a, uint64_t b, size_t na, size_t nb) {
    return a<b ? b-a<na : a-b<nb;
}

int native_qwen4_swiglu_encode(native_qwen4_swiglu *s, void *command,
    void *gu, void *mid, size_t count) {
    if (!s || !command || !gu || !mid || gu==mid || !count || count>8) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLBuffer> a=(__bridge id<MTLBuffer>)gu, b=(__bridge id<MTLBuffer>)mid;
    id<MTLDevice> dev=s->pipeline.device;
    const size_t na=count*2048, nb=count*1024;
    if (cb.device!=dev || a.device!=dev || b.device!=dev ||
        a.length<na || b.length<nb) return 0;
    if (@available(macOS 13.0,*)) {
        if (a.gpuAddress && b.gpuAddress && overlap(a.gpuAddress,b.gpuAddress,na,nb))
            return 0;
    }
    if (a.storageMode==MTLStorageModeShared && b.storageMode==MTLStorageModeShared &&
        overlap((uintptr_t)a.contents,(uintptr_t)b.contents,na,nb)) return 0;
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:s->pipeline];
    [encoder setBuffer:a offset:0 atIndex:0];
    [encoder setBuffer:b offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(count*2,1,1)
            threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];
    return 1;
}
