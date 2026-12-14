#import <Metal/Metal.h>
#include "native_qwen4_hc_mix.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

enum { NORM, ACTIVATE, FINISH, INJECT, DENSE, COUNT };
static const unsigned threads[COUNT]={512,256,256,4,256};
struct native_qwen4_hc_mix {
    __strong id<MTLComputePipelineState> pipe[COUNT];
};

native_qwen4_hc_mix *native_qwen4_hc_mix_create(void *device,const char *source,
    char *error,size_t error_bytes) {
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
        NSString *names[]={@"qwen4_hc_mix_norm",@"qwen4_hc_mix_activate",
            @"qwen4_hc_mix_finish",@"qwen4_hc_mix_inject",@"qwen4_hc_mix_dense"};
        id<MTLComputePipelineState> pipes[COUNT];
        for (unsigned i=0;i<COUNT;++i) {
            id<MTLFunction> fn=[lib newFunctionWithName:names[i]];
            id<MTLComputePipelineState> p=fn ?
                [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
            if (p.device!=dev || p.threadExecutionWidth!=32 ||
                p.maxTotalThreadsPerThreadgroup<threads[i]) {
                if (error && error_bytes) snprintf(error,error_bytes,"%s",
                    failure.localizedDescription.UTF8String ?: "unsupported HC mix pipeline");
                return NULL;
            }
            pipes[i]=p;
        }
        native_qwen4_hc_mix *s=calloc(1,sizeof(*s));
        if (s) for (unsigned i=0;i<COUNT;++i) s->pipe[i]=pipes[i];
        return s;
    }
}

void native_qwen4_hc_mix_destroy(native_qwen4_hc_mix *s) {
    if (!s) return;
    for (unsigned i=0;i<COUNT;++i) s->pipe[i]=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

typedef struct {
    void *buffer;
    size_t elements,offset;
} binding;

static int encode(native_qwen4_hc_mix *s,void *command,unsigned op,
    unsigned groups,const binding *args,uint32_t dense_n) {
    if (!s || !command) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->pipe[op].device;
    if (cb.device!=dev) return 0;
    const unsigned count=(op==ACTIVATE || op==INJECT) ? 2 : 3;
    id<MTLBuffer> buffers[3];
    uint64_t host[3]={0},gpu[3]={0};
    for (unsigned i=0;i<count;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i].buffer;
        if (!b || b.device!=dev || b.length<2*(args[i].elements+args[i].offset) ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        buffers[i]=b;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return 0;
        } else if (b.storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;++j)
            if (b==buffers[j] || overlap(host[i],host[j],b.length,buffers[j].length) ||
                overlap(gpu[i],gpu[j],b.length,buffers[j].length)) return 0;
    }
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->pipe[op]];
    for (unsigned i=0;i<count;++i)
        [enc setBuffer:buffers[i] offset:2*args[i].offset atIndex:i];
    if (op==DENSE) [enc setBytes:&dense_n length:sizeof(dense_n) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups,1,1)
        threadsPerThreadgroup:MTLSizeMake(threads[op],1,1)];
    [enc endEncoding];
    return 1;
}

int native_qwen4_hc_mix_norm_encode(native_qwen4_hc_mix *s,void *command,
    void *hyper,void *weight,void *norm) {
    return encode(s,command,NORM,4,(binding[]){{hyper,8192,0},{weight,8192,0},{norm,8192,0}},0);
}

int native_qwen4_hc_mix_activate_encode(native_qwen4_hc_mix *s,void *command,
    void *down,void *mix_w) {
    return encode(s,command,ACTIVATE,1,(binding[]){{down,256,0},{mix_w,256,0}},0);
}

int native_qwen4_hc_mix_finish_encode(native_qwen4_hc_mix *s,void *command,
    void *norm,void *up,void *mixed) {
    return encode(s,command,FINISH,8,(binding[]){{norm,8192,0},{up,8192,0},{mixed,2048,0}},0);
}

int native_qwen4_hc_mix_inject_encode(native_qwen4_hc_mix *s,void *command,
    void *raw,size_t offset,void *inj) {
    if (offset!=0 && offset!=256) return 0;
    return encode(s,command,INJECT,1,(binding[]){{raw,4,offset},{inj,4,0}},0);
}

int native_qwen4_hc_mix_dense_encode(native_qwen4_hc_mix *s,void *command,
    native_qwen4_hc_dense_kind kind,void *x,void *weight,void *out) {
    unsigned m,n;
    switch (kind) {
        case NATIVE_QWEN4_HC_BLOCK_INJECT: m=4; n=8192; break;
        case NATIVE_QWEN4_HC_FINAL_DOWN: m=256; n=8192; break;
        case NATIVE_QWEN4_HC_FINAL_UP: m=8192; n=256; break;
        default: return 0;
    }
    return encode(s,command,DENSE,m/(n==8192 ? 4 : 32),
        (binding[]){{x,n,0},{weight,m*n,0},{out,m,0}},n);
}
