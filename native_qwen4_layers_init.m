#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_layers_init.h"
#include "native_qwen4_attention_setup.h"
#include "native_qwen4_shared_luts.h"

struct native_qwen4_layers_init {
    native_qwen4_shared_store *shared;
    native_qwen4_shared_runtime *runtime;
    native_qwen4_attn_store *attn;
    native_qwen4_attn_bank *bank;
    native_qwen4_gdn_store *gdn;
    native_qwen4_attention_setup setup;
    __strong id<MTLBuffer> cosine,sine;
};

void native_qwen4_layers_init_destroy(native_qwen4_layers_init *s) {
    if (!s) return;
    native_qwen4_attention_setup *a=&s->setup;
    native_qwen4_full_attention_destroy(a->full);
    native_qwen4_gdn_post_destroy(a->gdn_post);
    native_qwen4_gdn_step_destroy(a->step);
    native_qwen4_gdn_pre_destroy(a->pre);
    native_qwen4_shared_post_destroy(a->post);
    native_qwen4_attn_lm5_destroy(a->lm5);
    native_qwen4_attn_bridge_destroy(a->bridge);
    native_qwen4_gu_input_destroy(a->out_rotation);
    native_qwen4_gu_input_destroy(a->rotation);
    native_qwen4_attn_bank_destroy(s->bank);
    native_qwen4_attn_store_destroy(s->attn);
    native_qwen4_shared_runtime_destroy(s->runtime);
    native_qwen4_shared_store_destroy(s->shared);
    native_qwen4_gdn_store_destroy(s->gdn);
    s->cosine=nil;
    s->sine=nil;
    free(s);
}

typedef struct {
    NSString *dir;
    NSMutableDictionary<NSString *,NSString *> *texts;
    char *err;
    size_t n;
} sources;

static int fail(sources *src,NSString *message) {
    if (src->err && src->n && !src->err[0])
        snprintf(src->err,src->n,"%s",message.UTF8String);
    return 0;
}

static const char *source(sources *src,NSString *name) {
    NSString *text=src->texts[name];
    if (!text) {
        NSString *path=[src->dir stringByAppendingPathComponent:name];
        text=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
        if (!text.length) {
            fail(src,[@"missing or empty Metal source: " stringByAppendingString:path]);
            return NULL;
        }
        src->texts[name]=text;
    }
    return text.UTF8String;
}

static const char *dense(void *ctx,uint32_t columns,uint32_t mask,uint32_t mats) {
    return source(ctx,[NSString stringWithFormat:@"shared_%u_%u_%u.metal",columns,mask,mats]);
}

static const char *attention(void *ctx,uint32_t columns,uint32_t rows,uint32_t mask) {
    return source(ctx,[NSString stringWithFormat:@"attn_%u_%u_%u.metal",columns,rows,mask]);
}

static id<MTLLibrary> library(id<MTLDevice> dev,sources *src,NSString *name) {
    NSURL *url=[NSURL fileURLWithPath:[src->dir stringByAppendingPathComponent:name]];
    NSError *error=nil;
    id<MTLLibrary> lib=[dev newLibraryWithURL:url error:&error];
    if (!lib) fail(src,[NSString stringWithFormat:@"%@: %@",name,error.localizedDescription]);
    return lib;
}

static int stores(native_qwen4_layers_init *s,void *device,const char *root,sources *src) {
    const char *text=source(src,@"qwen4_gdn_store.metal");
    if (!text) return 0;
    native_qwen4_gdn_index *g=native_qwen4_gdn_index_open(root);
    if (!g) return fail(src,@"GDN index");
    s->gdn=native_qwen4_gdn_store_create(device,g,NATIVE_QWEN4_GDN_SETUP_BYTES,
                                        text,src->err,src->n);
    native_qwen4_gdn_index_destroy(g);
    if (!s->gdn) return fail(src,@"GDN store");
    native_qwen4_shared_index *h=native_qwen4_shared_index_open(root,40);
    if (!h) return fail(src,@"shared expert index");
    s->shared=native_qwen4_shared_store_create(device,h,40,128<<20);
    native_qwen4_shared_index_destroy(h);
    if (!s->shared) return fail(src,@"shared expert store");
    native_qwen4_attn_index *a=native_qwen4_attn_index_open(root,40);
    if (!a) return fail(src,@"attention index");
    s->attn=native_qwen4_attn_store_create(device,a,40,1u<<30);
    native_qwen4_attn_index_destroy(a);
    return s->attn!=NULL || fail(src,@"attention store");
}

static int prepare(native_qwen4_layers_init *s,void *device,id<MTLCommandQueue> queue,
                   sources *src,native_qwen4_workspace *w) {
    id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
    char *err=src->err;
    size_t n=src->n;
    native_qwen4_attention_setup *a=&s->setup;
    id<MTLLibrary> lm5=library(dev,src,@"qwen4_attn_lm5.metallib");
    if (!lm5 || !(a->lm5=native_qwen4_attn_lm5_create((__bridge void *)lm5,err,n)))
        return fail(src,@"attention LM5 pipeline");
    __attribute__((objc_precise_lifetime)) id<MTLLibrary> shared=
        library(dev,src,@"qwen4_shared_lm5_t1.metallib");
    if (!shared) return 0;
    native_qwen4_shared_sources inputs={
        .gu_input=source(src,@"qwen4_gu_input.metal"),
        .swiglu=source(src,@"qwen4_swiglu.metal"),
        .shared_post=source(src,@"qwen4_shared_post.metal"),
        .shared_gate=source(src,@"qwen4_shared_gate.metal"),
        .shared_nv=source(src,@"qwen4_shared_nv.metal"),
        .lm5_library=(__bridge void *)shared,.dense=dense,.context=src
    };
    if (!inputs.gu_input || !inputs.swiglu || !inputs.shared_post ||
        !inputs.shared_gate || !inputs.shared_nv) return 0;
    a->rotation=native_qwen4_gu_input_create(device,inputs.gu_input,err,n);
    a->out_rotation=native_qwen4_attn_out_input_create(device,inputs.gu_input,err,n);
    a->post=native_qwen4_shared_post_create(device,inputs.shared_post,err,n);
    a->bridge=native_qwen4_attn_bridge_create(device,source(src,@"qwen4_attn_bridge.metal"));
    a->full=native_qwen4_full_attention_create(device,source(src,@"qwen4_full_attention.metal"));
    if (!a->rotation || !a->out_rotation || !a->post || !a->bridge || !a->full)
        return fail(src,@"attention pipelines");
    a->pre=native_qwen4_gdn_pre_create(device,source(src,@"qwen4_gdn_pre.metal"),err,n);
    a->step=native_qwen4_gdn_step_create(device,source(src,@"qwen4_gdn_step.metal"),err,n);
    a->gdn_post=native_qwen4_gdn_post_create(device,source(src,@"qwen4_gdn_post.metal"),err,n);
    if (!a->pre || !a->step || !a->gdn_post) return fail(src,@"GDN pipelines");

    id<MTLLibrary> rope=library(dev,src,@"qwen4_rope.metallib");
    id<MTLFunction> fn=[rope newFunctionWithName:@"qwen4_rope"];
    NSError *error=nil;
    id<MTLComputePipelineState> pipe=fn?[dev newComputePipelineStateWithFunction:fn error:&error]:nil;
    if (!pipe) return fail(src,error.localizedDescription ?: @"RoPE pipeline");
    const unsigned capacity=w->decode.capacity ?: 2048;
    MTLResourceOptions tracked=MTLResourceHazardTrackingModeTracked;
    s->cosine=[dev newBufferWithLength:128*capacity options:tracked];
    s->sine=[dev newBufferWithLength:128*capacity options:tracked];
    a->cosine=(__bridge void *)s->cosine;
    a->sine=(__bridge void *)s->sine;

    // Both indices read the same luts.safetensors. The full shared store
    // includes every dense format needed by the attention bank.
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> tables[4];
    size_t lengths[]={128,512,8192,8192};
    for (unsigned i=0;i<4;i++) {
        tables[i]=[dev newBufferWithLength:lengths[i] options:tracked];
        if (!tables[i]) return fail(src,@"half LUT allocation");
    }
    native_qwen4_shared_lut_buffers out={(__bridge void *)tables[0],(__bridge void *)tables[1],
        (__bridge void *)tables[2],(__bridge void *)tables[3]};
    native_qwen4_shared_luts *convert=native_qwen4_shared_luts_create(device,
        source(src,@"qwen4_shared_luts.metal"),err,n);
    if (!convert) return fail(src,@"shared LUT pipeline");
    id<MTLCommandBuffer> cb=[queue commandBuffer];
    void *cmd=(__bridge void *)cb;
    int ok=cb && native_qwen4_shared_luts_encode(convert,cmd,s->shared,&out) &&
        native_qwen4_rope_encode((__bridge void *)pipe,cmd,capacity,a->cosine,a->sine) &&
        native_qwen4_gdn_store_encode(s->gdn,cmd);
    if (ok) {
        [cb commit];
        [cb waitUntilCompleted];
        ok=cb.status==MTLCommandBufferStatusCompleted && native_qwen4_gdn_store_finish(s->gdn);
    }
    native_qwen4_shared_luts_destroy(convert);
    if (!ok) return fail(src,cb.error.localizedDescription ?: @"LUT/RoPE/GDN setup command");
    native_qwen4_shared_pack_luts luts={out.lm6,out.lm8,out.rtr3,out.rtr4};
    s->runtime=native_qwen4_shared_runtime_create(device,s->shared,40,&luts,&inputs,160<<20,err,n);
    if (!s->runtime) return fail(src,@"shared expert bank");
    s->bank=native_qwen4_attn_bank_create(device,s->attn,40,&luts,attention,src,1u<<30,err,n);
    if (!s->bank) return fail(src,@"attention bank");
    a->bank=s->bank;
    a->gdn=s->gdn;
    if (!native_qwen4_attention_setup_bind(w,a)) return fail(src,@"attention workspace binding");
    w->decode.shared=s->runtime;
    return 1;
}

native_qwen4_layers_init *native_qwen4_layers_init_create(void *device,void *queue,
    const char *root,const char *shaders,native_qwen4_workspace *w,char *err,size_t n) {
    @autoreleasepool {
        if (err && n) err[0]=0;
        sources src={shaders?[NSString stringWithUTF8String:shaders]:nil,
                     [NSMutableDictionary dictionary],err,n};
        id<MTLCommandQueue> q=(__bridge id<MTLCommandQueue>)queue;
        if (!device || !q || !root || !*root || !src.dir.length || !w ||
            w->decode.capacity>2048 || q.device!=(__bridge id<MTLDevice>)device) {
            fail(&src,@"invalid Qwen4 layer setup arguments");
            return NULL;
        }
        native_qwen4_layers_init *s=calloc(1,sizeof(*s));
        if (!s || !stores(s,device,root,&src) || !prepare(s,device,q,&src,w)) {
            fail(&src,@"Qwen4 layer setup allocation");
            native_qwen4_layers_init_destroy(s);
            return NULL;
        }
        return s;
    }
}
