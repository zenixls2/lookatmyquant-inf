#import <Metal/Metal.h>
#include "native_qwen4_full_attention.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dispatch/dispatch.h>

struct native_qwen4_full_attention {
    __strong id<MTLComputePipelineState> append,attend,merge;
    int tiled;
};

static int enabled(const char *name) {
    const char *v=getenv(name);
    return v && !strcmp(v,"1");
}

native_qwen4_full_attention *native_qwen4_full_attention_create(void *device,const char *source) {
    if (!device || !source || !*source) return NULL;
    if (@available(macOS 14.0,*)) {
        int tiled=enabled("NATIVE_QWEN4_GQA_TILED");
        int split=enabled("NATIVE_QWEN4_SDPA_2PASS");
        if (tiled && split) {
            fprintf(stderr,"Qwen4 tiled GQA and two-pass SDPA are mutually exclusive\n");
            return NULL;
        }
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opt=[MTLCompileOptions new];
        opt.languageVersion=MTLLanguageVersion3_1;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text) return NULL;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opt error:NULL];
        id<MTLFunction> a=[lib newFunctionWithName:@"q4_append"];
        NSString *kernel=tiled ? @"q4_gqa_tiled" : split ? @"q4_sdpa_split" : @"q4_attend";
        id<MTLFunction> b=[lib newFunctionWithName:kernel];
        if (!a || !b) return NULL;
        id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:a error:NULL];
        id<MTLComputePipelineState> q=[dev newComputePipelineStateWithFunction:b error:NULL];
        if (p.threadExecutionWidth!=32 || q.threadExecutionWidth!=32 ||
            p.maxTotalThreadsPerThreadgroup<32 ||
            q.maxTotalThreadsPerThreadgroup<((tiled || split) ? 256u : 1024u)) return NULL;
        id<MTLComputePipelineState> merge=nil;
        if (split || tiled) {
            id<MTLFunction> f=[lib newFunctionWithName:@"q4_sdpa_merge"];
            if (!f) return NULL;
            merge=[dev newComputePipelineStateWithFunction:f error:NULL];
            if (merge.threadExecutionWidth!=32 || merge.maxTotalThreadsPerThreadgroup<1024) return NULL;
        }
        native_qwen4_full_attention *s=calloc(1,sizeof(*s));
        if (!s) return NULL;
        s->append=p; s->attend=q; s->merge=merge; s->tiled=tiled;
        return s;
    }
    return NULL;
}
void native_qwen4_full_attention_destroy(native_qwen4_full_attention *s) {
    if (!s) return;
    s->append=nil;
    s->attend=nil;
    s->merge=nil;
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
    // Per-encode scratch keeps independent commands isolated. Allocate before
    // encoding any cache mutation. Q4Partial holds 256 floats plus peak/mass.
    id<MTLBuffer> partials=nil;
    if (s->merge) {
        partials=[cb.device newBufferWithLength:16*32*258*sizeof(float)
                                       options:MTLResourceStorageModePrivate];
        if (!partials) return 0;
        if (!cb.retainedReferences)
            [cb addCompletedHandler:^(id<MTLCommandBuffer> unused){ (void)unused; (void)partials; }];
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
    for (unsigned i=0;i<3;i++) [e setBuffer:buf[bindings[i]] offset:0 atIndex:i];
    if (s->merge) {
        [e setBuffer:partials offset:0 atIndex:3];
        [e setBytes:&pos length:sizeof(pos) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(32,2,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:s->merge];
        [e setBuffer:partials offset:0 atIndex:0];
        [e setBuffer:buf[0] offset:0 atIndex:1];
        [e setBuffer:buf[10] offset:0 atIndex:2];
    } else {
        for (unsigned i=3;i<5;i++) [e setBuffer:buf[bindings[i]] offset:0 atIndex:i];
        [e setBytes:&pos length:sizeof(pos) atIndex:5];
    }
    [e dispatchThreadgroups:MTLSizeMake(16,1,1)
       threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
    [e endEncoding];
    static dispatch_once_t tiledOnce,splitOnce;
    if (s->tiled) dispatch_once(&tiledOnce,^{ fprintf(stderr,"NATIVE_QWEN4_GQA_TILED=1\n"); });
    else if (s->merge) dispatch_once(&splitOnce,^{ fprintf(stderr,"NATIVE_QWEN4_SDPA_2PASS=1\n"); });
    return 1;
}
