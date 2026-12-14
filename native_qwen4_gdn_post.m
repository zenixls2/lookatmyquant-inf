#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gdn_post.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_gdn_post.m with -fobjc-arc"
#endif

enum { HV=32, DV=128 };

struct native_qwen4_gdn_post {
    __strong id<MTLComputePipelineState> pipeline;
    __strong id<MTLComputePipelineState> bf16;
};

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev,
    id<MTLLibrary> lib, NSString *name, NSError **error) {
    id<MTLFunction> fn=[lib newFunctionWithName:name];
    id<MTLComputePipelineState> p=fn ?
        [dev newComputePipelineStateWithFunction:fn error:error] : nil;
    return p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=DV ? p : nil;
}

native_qwen4_gdn_post *native_qwen4_gdn_post_create(void *device,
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
        id<MTLComputePipelineState> pipeline=make_pipeline(dev,lib,@"qwen4_gdn_post",&failure);
        id<MTLComputePipelineState> bf16=pipeline ?
            make_pipeline(dev,lib,@"qwen4_gdn_post_bf16",&failure) : nil;
        if (!pipeline || !bf16) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String ?:
                         "unsupported GDN post pipeline");
            return NULL;
        }
        native_qwen4_gdn_post *s=calloc(1,sizeof(*s));
        if (s) {
            s->pipeline=pipeline;
            s->bf16=bf16;
        }
        return s;
    }
}

void native_qwen4_gdn_post_destroy(native_qwen4_gdn_post *s) {
    if (!s) return;
    s->pipeline=nil;
    s->bf16=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

static int encode(native_qwen4_gdn_post *s, void *command,
    void *y, void *z, void *w, void *out, BOOL bf16) {
    if (!s || !command) return 0;
    id<MTLComputePipelineState> pipeline=bf16 ? s->bf16 : s->pipeline;
    id<MTLDevice> dev=pipeline.device;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=dev) return 0;
    void *args[]={y,z,w,out};
    const size_t bytes[]={HV*DV*sizeof(float),HV*DV*sizeof(float),DV*sizeof(float),
                          HV*DV*(bf16 ? sizeof(uint16_t) : sizeof(float))};
    uint64_t gpu[4]={0}, host[4]={0};
    size_t lengths[4];
    for (unsigned i=0;i<4;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i];
        if (!b || b.device!=dev || b.length<bytes[i] ||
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
    [encoder setComputePipelineState:pipeline];
    for (unsigned i=0;i<4;++i)
        [encoder setBuffer:(__bridge id<MTLBuffer>)args[i] offset:0 atIndex:i];
    [encoder dispatchThreadgroups:MTLSizeMake(HV,1,1)
            threadsPerThreadgroup:MTLSizeMake(DV,1,1)];
    [encoder endEncoding];
    return 1;
}

int native_qwen4_gdn_post_encode(native_qwen4_gdn_post *s, void *command,
    void *y, void *z, void *w, void *out) {
    return encode(s,command,y,z,w,out,NO);
}

int native_qwen4_gdn_post_bf16_encode(native_qwen4_gdn_post *s, void *command,
    void *y, void *z, void *w, void *out) {
    return encode(s,command,y,z,w,out,YES);
}
