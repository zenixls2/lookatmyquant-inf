#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_ple_conv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_ple_conv.m with -fobjc-arc"
#endif

struct native_qwen4_ple_conv {
    __strong id<MTLComputePipelineState> pipeline;
    __strong id<MTLBuffer> history;
    uint32_t position,pending;
};

native_qwen4_ple_conv *native_qwen4_ple_conv_create(void *device,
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
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_ple_conv"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!pipeline || pipeline.threadExecutionWidth!=32 ||
            pipeline.maxTotalThreadsPerThreadgroup<512) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String ?:
                         "unsupported PLE convolution pipeline");
            return NULL;
        }
        id<MTLBuffer> history=[dev newBufferWithLength:NATIVE_QWEN4_PLE_CONV_BYTES
            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
        if (!history.contents || history.length<NATIVE_QWEN4_PLE_CONV_BYTES) return NULL;
        memset(history.contents,0,NATIVE_QWEN4_PLE_CONV_BYTES);
        native_qwen4_ple_conv *s=calloc(1,sizeof(*s));
        if (s) {
            s->pipeline=pipeline;
            s->history=history;
        }
        return s;
    }
}

void native_qwen4_ple_conv_destroy(native_qwen4_ple_conv *s) {
    if (!s) return;
    s->pipeline=nil;
    s->history=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_ple_conv_encode(native_qwen4_ple_conv *s,void *command,
    uint32_t position,void *hidden,void *key,void *value,
    const native_qwen4_ple_conv_weights *w) {
    if (!s || !command || !w || s->pending || position!=s->position ||
        position==UINT32_MAX) return 0;
    id<MTLDevice> dev=s->pipeline.device;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=dev) return 0;
    void *args[]={hidden,key,value,w->norm_key,w->norm_query,w->norm_conv,w->conv1d,
                  (__bridge void *)s->history};
    const size_t bytes[]={16384,16384,4096,16384,16384,16384,65536,NATIVE_QWEN4_PLE_CONV_BYTES};
    uint64_t gpu[8]={0},host[8]={0};
    size_t lengths[8];
    for (unsigned i=0;i<8;i++) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i];
        if (!b || b.device!=dev || b.length<bytes[i] ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        lengths[i]=b.length;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return 0;
        } else if (b.storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;j++)
            if (args[i]==args[j] || overlap(gpu[i],gpu[j],lengths[i],lengths[j]) ||
                overlap(host[i],host[j],lengths[i],lengths[j])) return 0;
    }
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->pipeline];
    for (unsigned i=0;i<8;i++)
        [enc setBuffer:(__bridge id<MTLBuffer>)args[i] offset:0 atIndex:i];
    uint32_t oldest=position%10;
    [enc setBytes:&oldest length:sizeof(oldest) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
    [enc endEncoding];
    s->pending=1;
    return 1;
}

int native_qwen4_ple_conv_finish(native_qwen4_ple_conv *s,uint32_t position,
    int drained,int accept) {
    if (!s || !s->pending || position!=s->position || drained!=1 ||
        (accept!=0 && accept!=1)) return 0;
    s->position+=accept;
    s->pending=0;
    return 1;
}
