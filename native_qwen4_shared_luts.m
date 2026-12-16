#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_shared_luts.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_shared_luts.m with -fobjc-arc"
#endif

struct native_qwen4_shared_luts {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_shared_luts *native_qwen4_shared_luts_create(void *device,
    const char *source,char *error,size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source || !*source) return NULL;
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
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_shared_luts"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (pipeline.device!=dev || pipeline.maxTotalThreadsPerThreadgroup<64) {
            if (error && error_bytes) snprintf(error,error_bytes,"%s",
                failure.localizedDescription.UTF8String ?: "unsupported shared LUT pipeline");
            return NULL;
        }
        native_qwen4_shared_luts *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        return s;
    }
}

void native_qwen4_shared_luts_destroy(native_qwen4_shared_luts *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

enum { LM6=NATIVE_QWEN4_SHARED_LM6, LM8=NATIVE_QWEN4_SHARED_LM8,
       RTR3=NATIVE_QWEN4_SHARED_RTR3, RTR4=NATIVE_QWEN4_SHARED_RTR4 };

// Pinned 0abf32d8: DenseStage.__init__ flattens LM levels as float16.
// build_fast_luts + _lut_inputs(staged=True) use raw RTR3 (not rtr3_g2)
// and raw scalar RTR4. No vector expansion or permutation for this path.
static const unsigned entries[]={[LM6]=64,[LM8]=256,[RTR3]=4096,[RTR4]=4096};

static int overlaps(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_shared_luts_encode(native_qwen4_shared_luts *s,void *command,
    const native_qwen4_shared_store *store,const native_qwen4_shared_lut_buffers *out) {
    if (!s || !command || !store || !out) return 0;
    id<MTLDevice> dev=s->pipeline.device;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=dev || cb.status>MTLCommandBufferStatusEnqueued) return 0;
    const native_qwen4_shared_stats *stats=native_qwen4_shared_store_stats(store);
    if (!stats || !stats->layers || stats->layers>40) return 0;
    void *src[RTR4+1]={0};
    for (unsigned i=0;i<stats->layers;++i) {
        const native_qwen4_shared_view *v=native_qwen4_shared_store_layer(store,i);
        if (!v) return 0;
        const native_qwen4_shared_projection_view *p[]={&v->gate,&v->up,&v->down};
        for (unsigned j=0;j<3;++j) {
            unsigned f=p[j]->format;
            if (f==NATIVE_QWEN4_SHARED_LM5 || f==NATIVE_QWEN4_SHARED_NVFP4R) continue;
            if (f>RTR4 || !p[j]->lut || (src[f] && src[f]!=p[j]->lut)) return 0;
            src[f]=p[j]->lut;
        }
    }
    void *dst[]={[LM6]=out->lm6,[LM8]=out->lm8,[RTR3]=out->rtr3,[RTR4]=out->rtr4};
    // Preflight every binding before opening the encoder, including aliases
    // between one format's output and another format's input.
    id<MTLBuffer> buffers[8];
    unsigned count=0;
    for (unsigned f=LM6;f<=RTR4;++f) {
        if (!src[f]) continue;
        for (unsigned k=0;k<2;++k) {
            id<MTLBuffer> b=(__bridge id<MTLBuffer>)(k?dst[f]:src[f]);
            if (!b || b.device!=dev || b.length!=entries[f]*(k?2:4) ||
                b.storageMode!=MTLStorageModeShared || !b.contents ||
                b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
            for (unsigned j=0;j<count;++j) {
                id<MTLBuffer> a=buffers[j];
                if (a==b || overlaps((uintptr_t)a.contents,(uintptr_t)b.contents,a.length,b.length))
                    return 0;
                if (@available(macOS 13.0,*))
                    if (overlaps(a.gpuAddress,b.gpuAddress,a.length,b.length)) return 0;
            }
            buffers[count++]=b;
        }
    }
    if (!count) return 0;
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:s->pipeline];
    for (unsigned i=0;i<count;i+=2) {
        [encoder setBuffer:buffers[i] offset:0 atIndex:0];
        [encoder setBuffer:buffers[i+1] offset:0 atIndex:1];
        [encoder dispatchThreadgroups:MTLSizeMake(buffers[i].length/(4*64),1,1)
                threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    }
    [encoder endEncoding];
    return 1;
}
