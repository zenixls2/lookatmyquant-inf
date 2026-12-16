#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gdn_pre.h"
#include <stdio.h>
#include <stdlib.h>
#include "lamq_metal.h"

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_gdn_pre.m with -fobjc-arc"
#endif

enum { CD=8192, DK=128 };

struct native_qwen4_gdn_pre {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_gdn_pre *native_qwen4_gdn_pre_create(void *device,
    const char *source, char *error, size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text.length) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=lamq_safe_options(YES);
        if (!opts) return NULL;
        LamqKernel kernel={@"qwen4_gdn_pre",DK,32};
        id<MTLComputePipelineState> pipeline=lamq_compile_kernel(dev,text,opts,kernel,error,error_bytes);
        if (!pipeline) return NULL;
        native_qwen4_gdn_pre *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        return s;
    }
}

void native_qwen4_gdn_pre_destroy(native_qwen4_gdn_pre *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

int native_qwen4_gdn_pre_encode(native_qwen4_gdn_pre *s, void *command,
    void *qkv, void *history_in, void *conv_w, void *out, void *history_out) {
    if (!s || !command) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    void *args[]={qkv,history_in,conv_w,out,history_out};
    const size_t bytes[]={CD*4,3*CD*4,4*CD*4,CD*4,3*CD*4};
    _Static_assert(sizeof(args)/sizeof(*args)==sizeof(bytes)/sizeof(*bytes),"binding sizes");
    return lamq_encode_tracked(cb,s->pipeline,args,bytes,sizeof(args)/sizeof(*args),
                               MTLSizeMake(CD/DK,1,1),DK);
}
