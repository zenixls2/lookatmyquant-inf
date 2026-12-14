#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gdn_step.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_gdn_step.m with -fobjc-arc"
#endif

struct native_qwen4_gdn_step {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_gdn_step *native_qwen4_gdn_step_create(void *device,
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
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_gdn_step"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!pipeline || pipeline.threadExecutionWidth!=32 ||
            pipeline.maxTotalThreadsPerThreadgroup<32) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String ?:
                         "unsupported GDN step pipeline");
            return NULL;
        }
        native_qwen4_gdn_step *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        return s;
    }
}

void native_qwen4_gdn_step_destroy(native_qwen4_gdn_step *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_gdn_step_encode(native_qwen4_gdn_step *s, void *command,
    void *x, void *a_p, void *b_p, void *A_exp_neg, void *dt_bias,
    void *state_in, void *y, void *state_out) {
    if (!s || !command) return 0;
    id<MTLDevice> dev=s->pipeline.device;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=dev) return 0;
    void *args[]={x,a_p,b_p,A_exp_neg,dt_bias,state_in,y,state_out};
    const size_t counts[]={8192,32,32,32,32,32*128*128,32*128,32*128*128};
    uint64_t gpu[8]={0}, host[8]={0};
    size_t lengths[8];
    for (unsigned i=0;i<8;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i];
        if (!b || b.device!=dev || b.length<counts[i]*sizeof(float) ||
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
    for (unsigned i=0;i<8;++i)
        [encoder setBuffer:(__bridge id<MTLBuffer>)args[i] offset:0 atIndex:i];
    [encoder dispatchThreadgroups:MTLSizeMake(1,128,32)
            threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [encoder endEncoding];
    return 1;
}
