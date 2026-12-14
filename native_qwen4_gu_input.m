#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gu_input.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_gu_input.m with -fobjc-arc"
#endif

struct native_qwen4_gu_input {
    __strong id<MTLComputePipelineState> pipeline;
    unsigned width;
};

static native_qwen4_gu_input *create(void *device, const char *source,
    char *error, size_t error_bytes,unsigned width) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=[MTLCompileOptions new];
        if (width==512) opts.preprocessorMacros=@{@"QWEN4_SHARED_DOWN_INPUT":@1};
        if (width==4096) opts.preprocessorMacros=@{@"QWEN4_ATTN_OUT_INPUT":@1};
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
        NSString *name=width==512?@"qwen4_shared_down_input":
                       width==4096?@"qwen4_attn_out_input":@"qwen4_gu_input";
        id<MTLFunction> fn=[lib newFunctionWithName:name];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup<256) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String?:
                         "unsupported GU input pipeline");
            return NULL;
        }
        native_qwen4_gu_input *s=calloc(1,sizeof(*s));
        if (s) { s->pipeline=pipeline; s->width=width; }
        return s;
    }
}

native_qwen4_gu_input *native_qwen4_gu_input_create(void *device,const char *source,
    char *error,size_t bytes) { return create(device,source,error,bytes,2048); }

native_qwen4_gu_input *native_qwen4_shared_down_input_create(void *device,const char *source,
    char *error,size_t bytes) { return create(device,source,error,bytes,512); }

native_qwen4_gu_input *native_qwen4_attn_out_input_create(void *device,const char *source,
    char *error,size_t bytes) { return create(device,source,error,bytes,4096); }

void native_qwen4_gu_input_destroy(native_qwen4_gu_input *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

static int overlap(uint64_t a, uint64_t b, size_t na, size_t nb) {
    return a<b ? b-a<na : a-b<nb;
}

static int encode(native_qwen4_gu_input *s,void *command,size_t count,size_t rows,
    void *input,void *signs,void *output,const uint32_t *groups,uint32_t n,int tracked) {
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->pipeline.device;
    if (cb.device!=dev) return 0;
    id<MTLBuffer> b[]={(__bridge id<MTLBuffer>)input,(__bridge id<MTLBuffer>)signs,
                       (__bridge id<MTLBuffer>)output};
    size_t bytes[]={rows*2*s->width,s->width,count*2*s->width};
    for (unsigned i=0;i<3;++i)
        if (!b[i] || b[i].device!=dev || b[i].length<bytes[i] ||
            (tracked && (b[i].hazardTrackingMode!=MTLHazardTrackingModeTracked ||
                (b[i].storageMode!=MTLStorageModePrivate &&
                 (b[i].storageMode!=MTLStorageModeShared || !b[i].contents))))) return 0;
    for (unsigned i=0;i<2;++i) {
        if (b[i]==b[2]) return 0;
        if (@available(macOS 13.0,*)) {
            uint64_t a=b[i].gpuAddress, o=b[2].gpuAddress;
            if (a && o && overlap(a,o,bytes[i],bytes[2])) return 0;
        }
        if (b[i].storageMode==MTLStorageModeShared && b[2].storageMode==MTLStorageModeShared &&
            overlap((uintptr_t)b[i].contents,(uintptr_t)b[2].contents,bytes[i],bytes[2]))
            return 0;
    }
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:s->pipeline];
    for (unsigned i=0;i<3;++i) [encoder setBuffer:b[i] offset:0 atIndex:i];
    [encoder setBytes:groups length:n*sizeof(*groups) atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(n,1,1)
            threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];
    return 1;
}

int native_qwen4_gu_input_encode(native_qwen4_gu_input *s, void *command,
    const native_qwen4_route_job *jobs, size_t count, size_t rows,
    void *input, void *signs, void *output) {
    if (!s || s->width!=2048 || !command || !jobs || !count || count>NATIVE_QWEN4_TOPK ||
        !rows || rows>NATIVE_QWEN4_ROWS) return 0;
    uint32_t seen=0, masks[NATIVE_QWEN4_ROWS]={0};
    for (size_t i=0;i<count;++i) {
        uint32_t token=jobs[i].token, j=jobs[i].scatter;
        if (token>=rows || j/NATIVE_QWEN4_TOPK!=token || (seen & (1u<<j))) return 0;
        seen|=1u<<j;
        masks[token]|=1u<<i;
    }
    uint32_t groups[NATIVE_QWEN4_ROWS], n=0;
    for (uint32_t t=0;t<rows;++t)
        if (masks[t]) groups[n++]=(masks[t]<<8)|t;
    return encode(s,command,count,rows,input,signs,output,groups,n,0);
}

int native_qwen4_shared_input_encode(native_qwen4_gu_input *s,void *command,
    unsigned width,unsigned matrix,void *input,void *signs,void *output) {
    if (!s || !command || s->width!=width || matrix>(width==2048?1u:0u) || input==signs)
        return 0;
    uint32_t group=0x100u<<matrix;
    return encode(s,command,matrix+1,1,input,signs,output,&group,1,1);
}
