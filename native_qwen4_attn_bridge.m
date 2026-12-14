#import <Metal/Metal.h>
#include "native_qwen4_attn_bridge.h"
#include <stdlib.h>

struct native_qwen4_attn_bridge { __strong id<MTLComputePipelineState> pipe; };
native_qwen4_attn_bridge *native_qwen4_attn_bridge_create(void *device,const char *source) {
    if (!device || !source || !*source) return NULL;
    id<MTLDevice> d=(__bridge id<MTLDevice>)device;
    MTLCompileOptions *opts=[MTLCompileOptions new];
    if (@available(macOS 14.0,*)) opts.languageVersion=MTLLanguageVersion3_1;
    else return NULL;
    NSString *text=[NSString stringWithUTF8String:source];
    if (!text) return NULL;
    id<MTLLibrary> lib=[d newLibraryWithSource:text options:opts error:NULL];
    id<MTLFunction> fn=[lib newFunctionWithName:@"q4_gdn_inputs"];
    if (!fn) return NULL;
    id<MTLComputePipelineState> pipe=[d newComputePipelineStateWithFunction:fn error:NULL];
    if (pipe.threadExecutionWidth!=32 || pipe.maxTotalThreadsPerThreadgroup<128) return NULL;
    native_qwen4_attn_bridge *s=calloc(1,sizeof(*s));
    if (s) s->pipe=pipe;
    return s;
}
void native_qwen4_attn_bridge_destroy(native_qwen4_attn_bridge *s) {
    if (s) { s->pipe=nil; free(s); }
}
int native_qwen4_attn_bridge_encode(native_qwen4_attn_bridge *s,void *cmd,void *x,
    void *wa,void *wb,void *raw,void *z,const native_qwen4_gdn_inputs *p) {
    if (!s || !cmd || !p) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)cmd;
    if (cb.device!=s->pipe.device || cb.status>MTLCommandBufferStatusEnqueued) return 0;
    void *args[]={x,wa,wb,raw,z,p->a,p->b,p->qkv,p->z};
    size_t sizes[]={4096,131072,131072,32768,8192,128,128,32768,16384};
    id<MTLBuffer> buf[9];
    for (unsigned i=0;i<9;i++) {
        buf[i]=(__bridge id<MTLBuffer>)args[i];
        if (buf[i].device!=cb.device || buf[i].length<sizes[i] ||
            buf[i].hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        for (unsigned j=0;j<i;j++) {
            uint64_t a=buf[i].gpuAddress,b=buf[j].gpuAddress;
            if (args[i]==args[j] || (a && b && (a<b?b-a<sizes[i]:a-b<sizes[j]))) return 0;
        }
    }
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return 0;
    [e setComputePipelineState:s->pipe];
    for (unsigned i=0;i<9;i++) [e setBuffer:buf[i] offset:0 atIndex:i];
    [e dispatchThreadgroups:MTLSizeMake(48,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [e endEncoding];
    return 1;
}
