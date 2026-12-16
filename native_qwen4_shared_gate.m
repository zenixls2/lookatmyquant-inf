#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_shared_gate.h"
#include <stdio.h>
#include <stdlib.h>
#include "lamq_metal.h"

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_shared_gate.m with -fobjc-arc"
#endif

struct native_qwen4_shared_gate {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_shared_gate *native_qwen4_shared_gate_create(void *device,
    const char *source, char *error, size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text.length) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=lamq_safe_options(YES);
        if (!opts) return NULL;
        LamqKernel kernel={@"qwen4_shared_gate",512,32};
        id<MTLComputePipelineState> pipeline=lamq_compile_kernel(dev,text,opts,kernel,error,error_bytes);
        if (!pipeline) return NULL;
        native_qwen4_shared_gate *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        return s;
    }
}

void native_qwen4_shared_gate_destroy(native_qwen4_shared_gate *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

int native_qwen4_shared_gate_encode(native_qwen4_shared_gate *s, void *command,
    void *x, void *shared_gate_w, void *shared_down, void *out) {
    if (!s || !command) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    void *args[]={x,shared_gate_w,shared_down,out};
    const size_t bytes[]={4096,4096,4096,4096};
    _Static_assert(sizeof(args)/sizeof(*args)==sizeof(bytes)/sizeof(*bytes),"binding sizes");
    return lamq_encode_tracked(cb,s->pipeline,args,bytes,sizeof(args)/sizeof(*args),
                               MTLSizeMake(1,1,1),512);
}
