#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gdn_step.h"
#include <stdio.h>
#include <stdlib.h>
#include "lamq_metal.h"

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_gdn_step.m with -fobjc-arc"
#endif

struct native_qwen4_gdn_step {
    __strong id<MTLComputePipelineState> pipeline;
};

native_qwen4_gdn_step *native_qwen4_gdn_step_create(void *device,
    const char *source, char *error, size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text.length) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=lamq_safe_options(YES);
        if (!opts) return NULL;
        LamqKernel kernel={@"qwen4_gdn_step",32,32};
        id<MTLComputePipelineState> pipeline=lamq_compile_kernel(dev,text,opts,kernel,error,error_bytes);
        if (!pipeline) return NULL;
        native_qwen4_gdn_step *s=calloc(1,sizeof(*s));
        if (s) s->pipeline=pipeline;
        return s;
    }
}

void native_qwen4_gdn_step_destroy(native_qwen4_gdn_step *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

int native_qwen4_gdn_step_encode(native_qwen4_gdn_step *s, void *command,
    void *x, void *a_p, void *b_p, void *A_exp_neg, void *dt_bias,
    void *state_in, void *y, void *state_out) {
    if (!s || !command) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    void *args[]={x,a_p,b_p,A_exp_neg,dt_bias,state_in,y,state_out};
    const size_t bytes[]={8192*4,32*4,32*4,32*4,32*4,32*128*128*4,32*128*4,32*128*128*4};
    _Static_assert(sizeof(args)/sizeof(*args)==sizeof(bytes)/sizeof(*bytes),"binding sizes");
    return lamq_encode_tracked(cb,s->pipeline,args,bytes,sizeof(args)/sizeof(*args),
                               MTLSizeMake(1,128,32),32);
}
