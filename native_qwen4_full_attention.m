#import <Metal/Metal.h>
#include "native_qwen4_full_attention.h"
#include <stdlib.h>

struct native_qwen4_full_attention {
    __strong id<MTLComputePipelineState> append,attend;
};
native_qwen4_full_attention *native_qwen4_full_attention_create(void *device,const char *source) {
    if (!device || !source || !*source) return NULL;
    if (@available(macOS 14.0,*)) {
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opt=[MTLCompileOptions new];
        opt.languageVersion=MTLLanguageVersion3_1;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text) return NULL;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opt error:NULL];
        id<MTLFunction> a=[lib newFunctionWithName:@"q4_append"];
        id<MTLFunction> b=[lib newFunctionWithName:@"q4_attend"];
        if (!a || !b) return NULL;
        id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:a error:NULL];
        id<MTLComputePipelineState> q=[dev newComputePipelineStateWithFunction:b error:NULL];
        if (p.threadExecutionWidth!=32 || q.threadExecutionWidth!=32 ||
            p.maxTotalThreadsPerThreadgroup<32 || q.maxTotalThreadsPerThreadgroup<1024) return NULL;
        native_qwen4_full_attention *s=calloc(1,sizeof(*s));
        if (s) { s->append=p; s->attend=q; }
        return s;
    }
    return NULL;
}
void native_qwen4_full_attention_destroy(native_qwen4_full_attention *s) {
    if (!s) return;
    s->append=nil;
    s->attend=nil;
    free(s);
}
int native_qwen4_full_attention_encode(native_qwen4_full_attention *s,void *command,
    unsigned pos,const native_qwen4_full_io *io) {
    if (!s || !command || !io || pos>=2048) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=s->append.device || cb.status!=MTLCommandBufferStatusNotEnqueued) return 0;
    void *raw[]={io->q_gate,io->k,io->v,io->q_norm,io->k_norm,io->cosine,io->sine,
                 io->keys,io->values,io->query,io->output};
    size_t n=pos+1,bytes[]={16384,1024,1024,512,512,128*n,128*n,1024*n,1024*n,8192,8192};
    id<MTLBuffer> buf[11];
    for (unsigned i=0;i<11;i++) {
        buf[i]=(__bridge id<MTLBuffer>)raw[i];
        if (buf[i].device!=cb.device || buf[i].length<bytes[i] ||
            buf[i].hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        for (unsigned j=0;j<i;j++) {
            uint64_t a=buf[i].gpuAddress,b=buf[j].gpuAddress;
            if (raw[i]==raw[j] || (a && b && (a<b ? b-a<bytes[i] : a-b<bytes[j]))) return 0;
        }
    }
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return 0;
    [e setComputePipelineState:s->append];
    for (unsigned i=0;i<10;i++) [e setBuffer:buf[i] offset:0 atIndex:i];
    [e setBytes:&pos length:sizeof(pos) atIndex:10];
    [e dispatchThreadgroups:MTLSizeMake(18,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:s->attend];
    const unsigned bindings[]={9,7,8,0,10};
    for (unsigned i=0;i<5;i++) [e setBuffer:buf[bindings[i]] offset:0 atIndex:i];
    [e setBytes:&pos length:sizeof(pos) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
    [e endEncoding];
    return 1;
}
