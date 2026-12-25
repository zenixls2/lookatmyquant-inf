#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gdn_chain.h"
#include <stdatomic.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include "lamq_metal.h"

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_gdn_step.m with -fobjc-arc"
#endif

struct native_qwen4_gdn_step {
    __strong id<MTLComputePipelineState> pipeline;
    __strong id<MTLComputePipelineState> fused;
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
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        id<MTLComputePipelineState> pipeline=lamq_pipeline(dev,lib,kernel,&failure);
        id<MTLComputePipelineState> fused=nil;
#if defined(NATIVE_QWEN4_STANDALONE) && NATIVE_QWEN4_STANDALONE
        const char *flag=getenv("NATIVE_QWEN4_FUSED_GDN");
        if (pipeline && flag && !strcmp(flag,"1")) {
            kernel=(LamqKernel){@"qwen4_gdn_fused",1024,32};
            fused=lamq_pipeline(dev,lib,kernel,&failure);
            if (!fused) pipeline=nil;
        }
#endif
        if (!pipeline) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s: %s",kernel.name.UTF8String,
                         failure.localizedDescription.UTF8String ?: "unsupported pipeline");
            return NULL;
        }
        native_qwen4_gdn_step *s=calloc(1,sizeof(*s));
        if (s) {
            s->pipeline=pipeline;
            s->fused=fused;
        }
        return s;
    }
}

void native_qwen4_gdn_step_destroy(native_qwen4_gdn_step *s) {
    if (!s) return;
    s->pipeline=nil;
    s->fused=nil;
    free(s);
}

#if defined(NATIVE_QWEN4_STANDALONE) && NATIVE_QWEN4_STANDALONE
int native_qwen4_gdn_fused_enabled(const native_qwen4_gdn_step *s) {
    return s && s->fused;
}

int native_qwen4_gdn_fused_encode(const native_qwen4_gdn_step *s,void *command,
    const native_qwen4_gdn_buffers *state,const native_qwen4_gdn_inputs *p,void *core) {
    if (!s || !s->fused || !command || !state || !p) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    void *args[]={p->qkv,p->z,p->a,p->b,p->conv,p->a_exp_neg,p->dt_bias,p->norm,
                  state->conv_in,state->rec_in,state->conv_out,state->rec_out,core};
    enum { CD=8192, HV=32, D=128, Rec=HV*D*D*4 };
    const size_t bytes[]={CD*4,HV*D*4,HV*4,HV*4,4*CD*4,HV*4,HV*4,D*4,
                          3*CD*4,Rec,3*CD*4,Rec,HV*D*2};
    _Static_assert(sizeof(args)/sizeof(*args)==sizeof(bytes)/sizeof(*bytes),"binding sizes");
    if (!lamq_encode_tracked(cb,s->fused,args,bytes,sizeof(args)/sizeof(*args),
                             MTLSizeMake(HV,1,1),1024)) return 0;
    static atomic_flag reported=ATOMIC_FLAG_INIT;
    if (!atomic_flag_test_and_set_explicit(&reported,memory_order_relaxed))
        fprintf(stderr,"NATIVE_QWEN4_FUSED_GDN=1: encoded qwen4_gdn_fused\n");
    return 1;
}
#endif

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
