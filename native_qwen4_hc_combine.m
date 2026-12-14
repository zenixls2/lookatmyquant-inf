#import <Metal/Metal.h>
#include "native_qwen4_hc_combine.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

enum { TILE, ADD, COMBINE, COUNT };
enum { THREADS=256, H=2048, C=4, ROW_BYTES=2*H, STATE_BYTES=C*ROW_BYTES };
struct native_qwen4_hc_combine {
    __strong id<MTLComputePipelineState> pipe[COUNT];
};

native_qwen4_hc_combine *native_qwen4_hc_combine_create(void *device,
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
        NSString *names[]={@"qwen4_hc_tile",@"qwen4_hc_add",@"qwen4_hc_combine"};
        id<MTLComputePipelineState> pipelines[COUNT];
        for (unsigned i=0;i<COUNT;++i) {
            id<MTLFunction> fn=[lib newFunctionWithName:names[i]];
            id<MTLComputePipelineState> p=fn ?
                [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
            if (p.device!=dev || p.maxTotalThreadsPerThreadgroup<THREADS) {
                if (error && error_bytes) snprintf(error,error_bytes,"%s",
                    failure.localizedDescription.UTF8String ?: "unsupported HC pipeline");
                return NULL;
            }
            pipelines[i]=p;
        }
        native_qwen4_hc_combine *s=calloc(1,sizeof(*s));
        if (s) for (unsigned i=0;i<COUNT;++i) s->pipe[i]=pipelines[i];
        return s;
    }
}

void native_qwen4_hc_combine_destroy(native_qwen4_hc_combine *s) {
    if (!s) return;
    for (unsigned i=0;i<COUNT;++i) s->pipe[i]=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

static int encode(native_qwen4_hc_combine *s,void *command,unsigned op,
                  void *const args[],const size_t bytes[],unsigned count) {
    if (!s || !command) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->pipe[op].device;
    if (cb.device!=dev) return 0;
    id<MTLBuffer> buffers[4];
    uint64_t host[4]={0},gpu[4]={0};
    for (unsigned i=0;i<count;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i];
        if (!b || b.device!=dev || b.length<bytes[i] ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        buffers[i]=b;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return 0;
        } else if (b.storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;++j)
            if (args[i]==args[j] || overlap(host[i],host[j],b.length,buffers[j].length) ||
                overlap(gpu[i],gpu[j],b.length,buffers[j].length)) return 0;
    }
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->pipe[op]];
    for (unsigned i=0;i<count;++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc dispatchThreadgroups:MTLSizeMake(C*H/THREADS,1,1)
        threadsPerThreadgroup:MTLSizeMake(THREADS,1,1)];
    [enc endEncoding];
    return 1;
}

int native_qwen4_hc_tile_encode(native_qwen4_hc_combine *s,void *command,
    void *embedding,void *out) {
    return encode(s,command,TILE,(void *[]){embedding,out},
        (size_t []){ROW_BYTES,STATE_BYTES},2);
}

int native_qwen4_hc_add_encode(native_qwen4_hc_combine *s,void *command,
    void *lhs,void *rhs,void *out) {
    return encode(s,command,ADD,(void *[]){lhs,rhs,out},
        (size_t []){STATE_BYTES,STATE_BYTES,STATE_BYTES},3);
}

int native_qwen4_hc_combine_encode(native_qwen4_hc_combine *s,void *command,
    void *hyper_in,void *delta,void *inj,void *out) {
    return encode(s,command,COMBINE,(void *[]){hyper_in,delta,inj,out},
        (size_t []){STATE_BYTES,ROW_BYTES,2*C,STATE_BYTES},4);
}
