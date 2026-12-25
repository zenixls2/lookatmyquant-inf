#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_model.h"
#include "native_qwen4_hc_bank.h"
#include "native_qwen4_ple_runtime.h"
#include "native_qwen4_layers_init.h"
#include "native_qwen4_moe_init.h"
#include <unistd.h>
#if NATIVE_QWEN4_PROFILE && defined(NATIVE_QWEN4_STANDALONE)
_Thread_local int native_qwen4_profile_decode;
#endif

struct native_qwen4_model {
    __strong id<MTLDevice> device;
    __strong id<MTLCommandQueue> queue;
    native_qwen4_workspace *w;
    native_qwen4_hc_project *project;
    native_qwen4_hc_bank *bank;
    native_qwen4_head *head;
    native_qwen4_ple_runtime *ple;
    native_qwen4_layers_init *layers;
    native_qwen4_moe_init *experts;
    native_qwen4_decode *decoder;
    char *root;
    __strong NSString *lookup,*project_src,*conv;
    int retired;
};

int native_qwen4_model_close(native_qwen4_model *m) {
    if (!m) return 1;
    if (m->decoder && !native_qwen4_decode_destroy(m->decoder)) return 0;
    m->decoder=NULL;
    if (m->experts && !native_qwen4_moe_init_destroy(m->experts)) return 0;
    if (m->layers) native_qwen4_layers_init_destroy(m->layers);
    if (m->ple) native_qwen4_ple_runtime_destroy(m->ple);
    if (m->head) native_qwen4_head_destroy(m->head);
    if (m->bank) native_qwen4_hc_bank_destroy(m->bank);
    if (m->project) native_qwen4_hc_project_destroy(m->project);
    native_qwen4_workspace *w=m->w;
    if (w) {
        if (w->tail.vocab) native_qwen4_vocab_destroy(w->tail.vocab);
        if (w->tail.mix) native_qwen4_hc_mix_destroy(w->tail.mix);
        if (w->prefix.hc) native_qwen4_hc_combine_destroy(w->prefix.hc);
        if (w->prefix.embed) native_qwen4_embed_destroy(w->prefix.embed);
        if (w->prefix.cache) native_qwen4_token_cache_destroy(w->prefix.cache);
        native_qwen4_workspace_destroy(w);
    }
    m->queue=nil;
    m->device=nil;
    m->lookup=nil;
    m->project_src=nil;
    m->conv=nil;
    free(m->root);
    free(m);
    return 1;
}

static int start_window(native_qwen4_model *m) {
    native_qwen4_workspace *w=m->w;
    void *device=(__bridge void *)m->device;
    char err[1024]={0};
    w->prefix.cache=native_qwen4_token_cache_create(device,w->decode.capacity,168<<20);
    if (!w->prefix.cache) return 0;
    m->ple=native_qwen4_ple_runtime_create(device,m->root,NATIVE_QWEN4_PLE_RUNTIME_BYTES,
        m->lookup.UTF8String,m->project_src.UTF8String,m->conv.UTF8String,err,sizeof err);
    if (!m->ple) {
        fprintf(stderr,"Qwen4 PLE setup failed: %s\n",err);
        return 0;
    }
    if (!native_qwen4_ple_runtime_bind(m->ple,w) || !native_qwen4_workspace_bind(w)) return 0;
    m->decoder=native_qwen4_decode_create(&w->decode);
    return m->decoder!=NULL;
}

int native_qwen4_model_reset(native_qwen4_model *m) {
    @autoreleasepool {
        if (!m || m->retired || !m->decoder) return 0;
        m->retired=1;
        // destroy drains first and retains ownership on failure.
        if (!native_qwen4_decode_destroy(m->decoder)) return 0;
        m->decoder=NULL;
        native_qwen4_workspace *w=m->w;
        // Drop all borrowed PLE bindings, including the final mixer weights.
        w->decode.ple=NULL;
        w->decode.begin=NULL;
        w->decode.finish=NULL;
        w->blocks[1].ple_context=NULL;
        w->blocks[1].ple=NULL;
        w->tail.norm_weight=w->tail.down_weight=w->tail.up_weight=NULL;
        native_qwen4_ple_runtime_destroy(m->ple);
        m->ple=NULL;
        native_qwen4_token_cache_destroy(w->prefix.cache);
        w->prefix.cache=NULL;
        // Keep only one generation of history resident, even on failure.
        if (!start_window(m)) return 0;
        m->retired=0;
        return 1;
    }
}

static int setup(native_qwen4_model *m,const char *root,const char *shaders,unsigned capacity,
                 const char *mode) {
    char err[1024]={0};
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr,"Qwen4 setup failed: %s: %s\n",#expr,err); return 0; } } while (0)
    m->device=MTLCreateSystemDefaultDevice();
    CHECK(m->device && m->device.hasUnifiedMemory);
    m->queue=[m->device newCommandQueue];
    CHECK(m->queue);
    void *device=(__bridge void *)m->device,*queue=(__bridge void *)m->queue;
    native_qwen4_workspace *w=m->w=native_qwen4_workspace_create(device,3<<20);
    CHECK(w);
    w->decode.capacity=capacity;
    w->decode.queue=queue;
    NSString *dir=[NSString stringWithUTF8String:shaders];
    NSMutableDictionary *sources=[NSMutableDictionary dictionary];
    for (NSString *name in @[@"hc_mix",@"hc_combine",@"hc_project",@"embed",@"head",
                             @"vocab",@"ple_lookup",@"ple_project",@"ple_conv"]) {
        NSString *file=[NSString stringWithFormat:@"qwen4_%@.metal",name];
        NSString *text=[NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:file]
                                             encoding:NSUTF8StringEncoding error:NULL];
        if (!text.length) { fprintf(stderr,"Missing %s\n",file.UTF8String); return 0; }
        sources[name]=text;
    }
#define SRC(name) [sources[@#name] UTF8String]
    CHECK((m->root=strdup(root)));
    m->lookup=sources[@"ple_lookup"];
    m->project_src=sources[@"ple_project"];
    m->conv=sources[@"ple_conv"];
    CHECK((w->prefix.embed=native_qwen4_embed_create(device,root,NATIVE_QWEN4_EMBED_BYTES,
                                                     SRC(embed),err,sizeof err)));
    CHECK((w->prefix.hc=native_qwen4_hc_combine_create(device,SRC(hc_combine),err,sizeof err)));
    CHECK((w->tail.mix=native_qwen4_hc_mix_create(device,SRC(hc_mix),err,sizeof err)));
    CHECK((w->tail.vocab=native_qwen4_vocab_create(device,root,SRC(vocab),err,sizeof err)));
    CHECK((m->head=native_qwen4_head_create(device,root,NATIVE_QWEN4_HEAD_BYTES,SRC(head),err,sizeof err)));
    native_qwen4_tail_bind_head(&w->tail,m->head);
    CHECK((m->project=native_qwen4_hc_project_create(device,SRC(hc_project),err,sizeof err)));
    CHECK((m->bank=native_qwen4_hc_bank_create(m->project,root,256<<20)));
    CHECK(native_qwen4_hc_bank_bind(m->bank,w,w->tail.mix));
    CHECK((m->layers=native_qwen4_layers_init_create(device,queue,root,shaders,w,err,sizeof err)));
    CHECK((m->experts=native_qwen4_moe_init_create_mode(device,queue,root,shaders,mode,w,err,sizeof err)));
    CHECK(start_window(m));
    return 1;
#undef SRC
#undef CHECK
}

native_qwen4_model *native_qwen4_model_open(const char *root,const char *shaders,unsigned capacity) {
    return native_qwen4_model_open_with_router(root,shaders,capacity,"stock");
}

native_qwen4_model *native_qwen4_model_open_with_router(const char *root,const char *shaders,
    unsigned capacity,const char *mode) {
    if (!native_qwen4_router_mode_valid(mode)) return NULL;
    @autoreleasepool {
        char parent[32];
        snprintf(parent,sizeof parent,"%d",getppid());
        const char *guard=getenv("QWEN4_MEMORY_GUARD_PID");
        if (!guard || strcmp(guard,parent) || !root || !shaders || !capacity || capacity>2048)
            return NULL;
        native_qwen4_model *m=calloc(1,sizeof(*m));
        if (m && !setup(m,root,shaders,capacity,mode)) {
            native_qwen4_model_close(m);
            return NULL;
        }
        return m;
    }
}

int native_qwen4_model_step(native_qwen4_model *m,unsigned position,uint32_t token,
                            uint32_t *prediction,float *logits) {
    if (!prediction && logits) return 0;
#if NATIVE_QWEN4_PROFILE && defined(NATIVE_QWEN4_STANDALONE)
    // Standalone protocol: the first 64 teacher inputs are outside timing.
    native_qwen4_profile_decode=position>=64;
#endif
    if (!m || m->retired || !native_qwen4_decode_step(m->decoder,position,token,prediction)) return 0;
    if (logits) {
        id<MTLBuffer> buf=(__bridge id<MTLBuffer>)m->w->tail.logits;
        memcpy(logits,buf.contents,NATIVE_QWEN4_VOCAB_SIZE*sizeof(float));
    }
    return 1;
}
