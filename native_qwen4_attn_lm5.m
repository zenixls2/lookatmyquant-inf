#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_attn_lm5.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_attn_lm5.m with -fobjc-arc"
#endif

struct native_qwen4_attn_lm5 {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_attn_lm5 *native_qwen4_attn_lm5_create(void *library,
    char *error,size_t error_bytes) {
    @autoreleasepool {
        id<MTLLibrary> lib=(__bridge id<MTLLibrary>)library;
        NSError *failure=nil;
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_attn_lm5"];
        id<MTLComputePipelineState> pipeline=fn ?
            [lib.device newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!pipeline || pipeline.device!=lib.device || pipeline.threadExecutionWidth!=32 ||
            pipeline.maxTotalThreadsPerThreadgroup<96) {
            if (error && error_bytes) snprintf(error,error_bytes,"%s",
                failure.localizedDescription.UTF8String ?: "unsupported attention LM5 pipeline");
            return NULL;
        }
        native_qwen4_attn_lm5 *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        else if (error && error_bytes) snprintf(error,error_bytes,"attention LM5 allocation failed");
        return s;
    }
}

void native_qwen4_attn_lm5_destroy(native_qwen4_attn_lm5 *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_attn_lm5_encode(native_qwen4_attn_lm5 *s,void *command,
    const native_qwen4_shared_projection_view *p,void *rotated,void *raw) {
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (!s || !p || p->format!=NATIVE_QWEN4_SHARED_LM5 || p->row_scale ||
        p->block_scales || p->outer || p->s_blk || cb.device!=s->pipeline.device ||
        cb.status>MTLCommandBufferStatusEnqueued) return 0;
    // lm_gemm_few: ceil(160 / (m/32)) logical K splits for these shapes.
    unsigned splits;
    if (p->n==2048 && p->m==8192) splits=1;
    else if (p->n==2048 && p->m==4096) splits=2;
    else if (p->n==4096 && p->m==2048) splits=3;
    else return 0;

    const uint32_t tiles=p->n/32;
    void *handles[]={rotated,p->codes,p->lut,p->scales,raw};
    size_t bytes[]={2*p->n,p->m*tiles*5*4,32*4,2*p->m,4*p->m};
    id<MTLBuffer> buffers[5];
    uint64_t host[5]={0},gpu[5]={0};
    for (unsigned i=0;i<5;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)handles[i];
        if (!b || b.device!=cb.device || b.hazardTrackingMode!=MTLHazardTrackingModeTracked ||
            b.length<bytes[i] || (i>0 && i<4 && b.length!=bytes[i])) return 0;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return 0;
        } else if (b.storageMode!=MTLStorageModePrivate) return 0;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        for (unsigned j=0;j<i;++j)
            if (b==buffers[j] || overlap(host[i],host[j],bytes[i],bytes[j]) ||
                overlap(gpu[i],gpu[j],bytes[i],bytes[j])) return 0;
        buffers[i]=b;
    }
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->pipeline];
    for (unsigned i=0;i<5;++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc setBytes:&tiles length:sizeof(tiles) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(p->m/8,1,1)
        threadsPerThreadgroup:MTLSizeMake(splits*32,1,1)];
    [enc endEncoding];
    return 1;
}
