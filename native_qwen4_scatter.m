#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_scatter.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_scatter.m with -fobjc-arc"
#endif

struct native_qwen4_scatter {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_scatter *native_qwen4_scatter_create(void *device,
    const char *source, char *error, size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:nil error:&failure];
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_scatter"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup<256) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String?:
                         "unsupported scatter pipeline");
            return NULL;
        }
        native_qwen4_scatter *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        return s;
    }
}

void native_qwen4_scatter_destroy(native_qwen4_scatter *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

static int overlaps(uint64_t a, uint64_t b, size_t na, size_t nb) {
    return a<b ? b-a<na : a-b<nb;
}

int native_qwen4_scatter_encode(native_qwen4_scatter *s, void *command,
    void *packed, void *routes, const native_qwen4_route_job *jobs,
    size_t count, size_t rows) {
    if (!s || !command || !packed || !routes || packed==routes || !jobs ||
        !count || count>NATIVE_QWEN4_TOPK || !rows || rows>NATIVE_QWEN4_ROWS) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLBuffer> src=(__bridge id<MTLBuffer>)packed, dst=(__bridge id<MTLBuffer>)routes;
    id<MTLDevice> dev=s->pipeline.device;
    size_t n=count*2048*sizeof(float), m=rows*NATIVE_QWEN4_TOPK*2048*sizeof(float);
    if (cb.device!=dev || src.device!=dev || dst.device!=dev ||
        src.length<n || dst.length<m) return 0;
    if (@available(macOS 13.0,*)) {
        uint64_t a=src.gpuAddress, b=dst.gpuAddress;
        if (a && b && overlaps(a,b,n,m)) return 0;
    }
    if (src.storageMode==MTLStorageModeShared && dst.storageMode==MTLStorageModeShared &&
        overlaps((uintptr_t)src.contents,(uintptr_t)dst.contents,n,m)) return 0;

    uint32_t slots[NATIVE_QWEN4_TOPK], seen=0;
    for (size_t i=0;i<count;++i) {
        uint32_t j=jobs[i].scatter;
        if (j>=rows*NATIVE_QWEN4_TOPK || jobs[i].token!=j/NATIVE_QWEN4_TOPK ||
            (seen & (1u<<j))) return 0;
        slots[i]=j;
        seen|=1u<<j;
    }
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:s->pipeline];
    [encoder setBuffer:src offset:0 atIndex:0];
    [encoder setBuffer:dst offset:0 atIndex:1];
    [encoder setBytes:slots length:count*sizeof(*slots) atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(count,1,1)
            threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];
    return 1;
}
