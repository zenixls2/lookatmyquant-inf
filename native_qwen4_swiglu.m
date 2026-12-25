#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_swiglu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lamq_metal.h"
#include "lamq_shader_source.h"

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_swiglu.m with -fobjc-arc"
#endif

struct native_qwen4_swiglu {
    __strong id<MTLComputePipelineState> pipeline;
    __strong id<MTLComputePipelineState> fused;
};

native_qwen4_swiglu *native_qwen4_swiglu_create(void *device, const char *source,
    char *error, size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=lamq_shader_source(source);
        if (!text.length) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=lamq_safe_options(YES);
        if (!opts) return NULL;
        LamqKernel kernel={@"qwen4_swiglu",256,0};
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        id<MTLComputePipelineState> pipeline=lamq_pipeline(dev,lib,kernel,&failure);
        const char *flag=getenv("NATIVE_QWEN4_FUSE_EXPERT_MID");
        const int fuse=flag && !strcmp(flag,"1");
        id<MTLComputePipelineState> fused=nil;
        if (pipeline && fuse) {
            kernel=(LamqKernel){@"qwen4_swiglu_dn",256,32};
            fused=lamq_pipeline(dev,lib,kernel,&failure);
        }
        if (!pipeline || (fuse && !fused)) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s: %s",kernel.name.UTF8String,
                         failure.localizedDescription.UTF8String ?: "unsupported pipeline");
            return NULL;
        }
        native_qwen4_swiglu *s=calloc(1,sizeof(*s));
        if (s) {
            s->pipeline=pipeline;
            s->fused=fused;
        }
        return s;
    }
}

void native_qwen4_swiglu_destroy(native_qwen4_swiglu *s) {
    if (!s) return;
    s->pipeline=nil;
    s->fused=nil;
    free(s);
}

int native_qwen4_swiglu_fused(const native_qwen4_swiglu *s) {
    return s && s->fused;
}

int native_qwen4_swiglu_dn_encode(native_qwen4_swiglu *s, void *command,
    const native_qwen4_route_job *jobs, size_t count, void *gu, void *slab, void *dn) {
    if (!native_qwen4_swiglu_fused(s) || !jobs || !count || count>NATIVE_QWEN4_TOPK)
        return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=s->fused.device) return 0;
    size_t bytes=((__bridge id<MTLBuffer>)slab).length;
    uint64_t offsets[NATIVE_QWEN4_TOPK];
    for (size_t i=0;i<count;++i) {
        const native_qwen4_binding *side=&jobs[i].dn;
        native_qwen4_part part=side->s_in_bits;
        if (side->format_id<4 || side->format_id>6 || part.bytes!=64 ||
            part.offset>bytes || part.bytes>bytes-part.offset) return 0;
        offsets[i]=part.offset;
    }
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:s->fused];
    void *args[]={gu,slab,dn};
    lamq_bind(encoder,args,3);
    [encoder setBytes:offsets length:count*sizeof(*offsets) atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(count,1,1)
            threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];
    static dispatch_once_t once;
    dispatch_once(&once,^{
        fprintf(stderr,"NATIVE_QWEN4_FUSE_EXPERT_MID=1: fused routed SwiGLU + signed Hadamard512\n");
    });
    return 1;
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
