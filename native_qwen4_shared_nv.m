#import <Metal/Metal.h>
#include "native_qwen4_shared_nv.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

struct native_qwen4_shared_nv {
    __strong id<MTLComputePipelineState> rotate,project;
};

native_qwen4_shared_nv *native_qwen4_shared_nv_create(void *device,
    const char *source,char *error,size_t error_bytes) {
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
        NSString *names[]={@"qwen4_shared_nv_rotate",@"qwen4_shared_nv_project"};
        id<MTLComputePipelineState> pipelines[2];
        for (unsigned i=0;i<2;++i) {
            id<MTLFunction> fn=[lib newFunctionWithName:names[i]];
            id<MTLComputePipelineState> pipe=fn ?
                [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
            if (pipe.device!=dev || pipe.threadExecutionWidth!=32 ||
                pipe.maxTotalThreadsPerThreadgroup<(i ? 256u : 32u)) {
                if (error && error_bytes) snprintf(error,error_bytes,"%s",
                    failure.localizedDescription.UTF8String ?: "unsupported shared NVFP4R pipeline");
                return NULL;
            }
            pipelines[i]=pipe;
        }
        native_qwen4_shared_nv *s=calloc(1,sizeof(*s));
        if (s) { s->rotate=pipelines[0]; s->project=pipelines[1]; }
        return s;
    }
}

void native_qwen4_shared_nv_destroy(native_qwen4_shared_nv *s) {
    if (!s) return;
    s->rotate=nil;
    s->project=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_shared_nv_encode(native_qwen4_shared_nv *s,void *command,
    const native_qwen4_shared_projection_view *gate,void *x,void *rotated,void *base) {
    if (!s || !command || !gate || gate->format!=NATIVE_QWEN4_SHARED_NVFP4R ||
        gate->m!=512 || gate->n!=2048) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->rotate.device;
    if (cb.device!=dev) return 0;
    void *args[]={x,gate->s_blk,rotated,gate->codes,gate->block_scales,gate->outer,base};
    const size_t bytes[]={4096,16,8192,512*1024,512*128,4,2048};
    id<MTLBuffer> buffers[7];
    uint64_t gpu[7]={0},host[7]={0};
    size_t lengths[7];
    for (unsigned i=0;i<7;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i];
        if (!b || b.device!=dev || b.length<bytes[i] ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        buffers[i]=b;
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
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->rotate];
    for (unsigned i=0;i<3;++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];

    enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->project];
    for (unsigned i=0;i<5;++i) [enc setBuffer:buffers[i+2] offset:0 atIndex:i];
    [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];
    return 1;
}

int native_qwen4_shared_nv_special(void *context,void *command,
    const native_qwen4_shared_projection_view *gate,void *x,void *base) {
    const native_qwen4_shared_nv_context *ctx=context;
    return ctx && native_qwen4_shared_nv_encode(ctx->state,command,gate,x,ctx->rotated,base);
}
