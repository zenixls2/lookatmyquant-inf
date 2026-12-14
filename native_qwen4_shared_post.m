#import <Metal/Metal.h>
#include "native_qwen4_shared_post.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

struct native_qwen4_shared_post {
    __strong id<MTLComputePipelineState> a,b;
};

native_qwen4_shared_post *native_qwen4_shared_post_create(void *device,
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
        NSString *names[]={@"qwen4_shared_post_a",@"qwen4_shared_post_b"};
        id<MTLComputePipelineState> pipelines[2];
        for (unsigned i=0;i<2;++i) {
            id<MTLFunction> fn=[lib newFunctionWithName:names[i]];
            id<MTLComputePipelineState> pipe=fn ?
                [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
            if (pipe.device!=dev || pipe.threadExecutionWidth!=32 ||
                pipe.maxTotalThreadsPerThreadgroup<(i ? 32u : 256u)) {
                if (error && error_bytes) snprintf(error,error_bytes,"%s",
                    failure.localizedDescription.UTF8String ?: "unsupported shared post pipeline");
                return NULL;
            }
            pipelines[i]=pipe;
        }
        native_qwen4_shared_post *s=calloc(1,sizeof(*s));
        if (s) { s->a=pipelines[0]; s->b=pipelines[1]; }
        return s;
    }
}

void native_qwen4_shared_post_destroy(native_qwen4_shared_post *s) {
    if (!s) return;
    s->a=nil;
    s->b=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_shared_post_encode(native_qwen4_shared_post *s,void *command,
    const native_qwen4_shared_projection_view *p,void *x,void *base,
    size_t base_offset,void *dx,void *out,size_t out_offset) {
    if (!s || !command || !p || p->lora_rank!=16) return 0;
    const uint32_t n=p->n,m=p->m,scaled=p->row_scale!=NULL;
    int attention=(n==2048 && (m==4096 || m==8192)) || (n==4096 && m==2048);
    if (!((n==2048 && m==512) || (n==512 && m==2048) || (attention && !scaled)) ||
        (base_offset && !(m==512 && base_offset==512)) ||
        (out_offset && !(m==512 && out_offset==512))) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->a.device;
    if (cb.device!=dev) return 0;
    void *args[]={x,p->lora_a,dx,p->lora_b,base,out,p->row_scale};
    size_t bytes[]={2*n,32*n,64,32*m,4*(base_offset+m),2*(out_offset+m),2*m};
    id<MTLBuffer> buffers[7];
    uint64_t host[7]={0},gpu[7]={0};
    size_t lengths[7];
    for (unsigned i=0;i<6+scaled;++i) {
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
            if (args[i]==args[j] || overlap(host[i],host[j],lengths[i],lengths[j]) ||
                overlap(gpu[i],gpu[j],lengths[i],lengths[j])) return 0;
    }
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->a];
    for (unsigned i=0;i<3;++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];

    enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->b];
    [enc setBuffer:buffers[2] offset:0 atIndex:0];
    [enc setBuffer:buffers[3] offset:0 atIndex:1];
    [enc setBuffer:buffers[4] offset:4*base_offset atIndex:2];
    // Reuse read-only B as a valid, unused half binding when scale is absent.
    [enc setBuffer:buffers[scaled ? 6 : 3] offset:0 atIndex:3];
    [enc setBuffer:buffers[5] offset:2*out_offset atIndex:4];
    [enc setBytes:&scaled length:sizeof(scaled) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(m/8,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    return 1;
}
