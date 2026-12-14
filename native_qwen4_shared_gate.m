#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_shared_gate.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_shared_gate.m with -fobjc-arc"
#endif

struct native_qwen4_shared_gate {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_shared_gate *native_qwen4_shared_gate_create(void *device,
    const char *source, char *error, size_t error_bytes) {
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
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_shared_gate"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!pipeline || pipeline.threadExecutionWidth!=32 ||
            pipeline.maxTotalThreadsPerThreadgroup<512) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String ?:
                         "unsupported shared gate pipeline");
            return NULL;
        }
        native_qwen4_shared_gate *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        return s;
    }
}

void native_qwen4_shared_gate_destroy(native_qwen4_shared_gate *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_shared_gate_encode(native_qwen4_shared_gate *s, void *command,
    void *x, void *shared_gate_w, void *shared_down, void *out) {
    if (!s || !command) return 0;
    id<MTLDevice> dev=s->pipeline.device;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=dev) return 0;
    void *args[]={x,shared_gate_w,shared_down,out};
    uint64_t gpu[4]={0}, host[4]={0};
    size_t lengths[4];
    for (unsigned i=0;i<4;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i];
        if (!b || b.device!=dev || b.length<4096 ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        lengths[i]=b.length;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return 0;
        } else if (b.storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;++j)
            if (args[i]==args[j] || overlap(gpu[i],gpu[j],lengths[i],lengths[j]) ||
                overlap(host[i],host[j],lengths[i],lengths[j])) return 0;
    }
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:s->pipeline];
    for (unsigned i=0;i<4;++i)
        [encoder setBuffer:(__bridge id<MTLBuffer>)args[i] offset:0 atIndex:i];
    [encoder dispatchThreadgroups:MTLSizeMake(1,1,1)
            threadsPerThreadgroup:MTLSizeMake(512,1,1)];
    [encoder endEncoding];
    return 1;
}
