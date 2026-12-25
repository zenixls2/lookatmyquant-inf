#import <Metal/Metal.h>
#include "native_qwen4_decode.h"
#include "native_qwen4_attn_block.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef NATIVE_QWEN4_DIAGNOSTIC_DUMP
#define NATIVE_QWEN4_DIAGNOSTIC_DUMP 0
#endif

struct native_qwen4_decode {
    native_qwen4_decode_bindings b;
    void *gates[40];
    unsigned position;
    int pending,invalid;
    __strong id<MTLCommandBuffer> tail;
};

native_qwen4_decode *native_qwen4_decode_create(const native_qwen4_decode_bindings *b) {
    if (!b || !b->prefix || !b->prefix->cache || !b->tail || !b->tail->head ||
        !b->moe || !b->shared || !b->router || !b->batch || !b->batch->output ||
        b->batch->output!=b->prefix->moe_output || !b->queue || !b->logits ||
        !b->probs || !b->ids || !b->ple || !b->begin || !b->finish ||
        !b->capacity || b->capacity>2048) return NULL;
    id<MTLBuffer> out=(__bridge id<MTLBuffer>)b->tail->token;
    id<MTLCommandQueue> queue=(__bridge id<MTLCommandQueue>)b->queue;
    if (!out || out.device!=queue.device || out.storageMode!=MTLStorageModeShared ||
        !out.contents || out.length<sizeof(uint32_t) ||
        out.hazardTrackingMode!=MTLHazardTrackingModeTracked) return NULL;
    native_qwen4_decode *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->b=*b;
    for (unsigned i=0;i<40;i++) {
        const native_qwen4_prefix_layer *l=&b->prefix->layers[i];
        s->gates[i]=native_qwen4_router_store_layer(b->router,i);
        if (!s->gates[i] || !l->input || !l->output || !l->mixer ||
            !!l->full!=(i%4==3) || !!l->linear==(i%4==3)) {
            free(s);
            return NULL;
        }
    }
    return s;
}

static int finish(native_qwen4_decode *s,int accept) {
    if (!native_qwen4_token_cache_finish(s->b.prefix->cache,s->position,1,accept)) return 0;
    s->invalid=!s->b.finish(s->b.ple,accept);
    s->position+=accept;
    s->pending=0;
    return !s->invalid;
}

int native_qwen4_decode_drain(native_qwen4_decode *s) {
    if (!s) return 0;
    if (!s->pending) return 1;
    if (s->tail) {
        [s->tail waitUntilCompleted];
        if (s->tail.status!=MTLCommandBufferStatusCompleted &&
            s->tail.status!=MTLCommandBufferStatusError) return 0;
        s->tail=nil;
    }
    return native_qwen4_routed_moe_drain(s->b.moe) && finish(s,0);
}

int native_qwen4_decode_destroy(native_qwen4_decode *s) {
    if (!s) return 1;
    if (!native_qwen4_decode_drain(s)) return 0;
    free(s);
    return 1;
}

static int traverse(native_qwen4_decode *s,uint32_t *next) {
    const native_qwen4_decode_bindings *b=&s->b;
    for (unsigned i=0;i<40;i++) {
        @autoreleasepool {
            if (!native_qwen4_routed_moe_layer(b->moe,i,b->batch,s->gates[i],
                    b->logits,b->probs,b->ids,native_qwen4_prefix_encode,b->prefix,
                    native_qwen4_shared_runtime_encode,b->shared)) return 0;
#if NATIVE_QWEN4_DIAGNOSTIC_DUMP
            const char *dir=getenv("NATIVE_QWEN4_DUMP_DIR");
            const char *wanted_position=getenv("NATIVE_QWEN4_DUMP_POSITION");
            const char *wanted_layer=getenv("NATIVE_QWEN4_DUMP_LAYER");
            if (dir && wanted_position && wanted_layer && i%4==3 &&
                strtoul(wanted_position,NULL,10)==s->position &&
                (!strcmp(wanted_layer,"all") || strtoul(wanted_layer,NULL,10)==i)) {
                const native_qwen4_full_io *full=b->prefix->layers[i].full;
                if (!full) return 0;
                native_qwen4_attn_block *block=b->prefix->layers[i].context;
                if (!block) return 0;
                void *raw[]={block->x,full->q_gate,full->k,full->v,full->query,b->prefix->core};
                const size_t bytes[]={4096,16384,1024,1024,8192,8192};
                const char *names[]={"input","q_gate","k","v","query","core"};
                for (unsigned j=0;j<6;j++) {
                    id<MTLBuffer> buffer=(__bridge id<MTLBuffer>)raw[j];
                    if (!buffer || buffer.storageMode!=MTLStorageModeShared ||
                        !buffer.contents || buffer.length<bytes[j]) return 0;
                    char path[1024];
                    int n=snprintf(path,sizeof(path),"%s/step%04u-layer%02u-%s.bin",
                        dir,s->position,i,names[j]);
                    if (n<0 || (size_t)n>=sizeof(path)) return 0;
                    FILE *file=fopen(path,"wbx");
                    if (!file) return 0;
                    size_t wrote=fwrite(buffer.contents,1,bytes[j],file);
                    int failed=wrote!=bytes[j];
                    if (fclose(file)) failed=1;
                    if (failed) return 0;
                }
            }
            if (dir && wanted_position && wanted_layer &&
                strtoul(wanted_position,NULL,10)==s->position &&
                (!strcmp(wanted_layer,"all") || strtoul(wanted_layer,NULL,10)==i)) {
                void *raw[]={b->batch->x,b->prefix->moe_output,b->prefix->hidden,
                             b->prefix->hyper,b->prefix->inj,b->ids,b->batch->top_w,
                             b->logits,b->probs,b->batch->shared,b->batch->routes};
                const size_t bytes[]={4096,4096,16384,16384,8,32,32,1024,1024,4096,65536};
                const char *names[]={"mlp_input","mlp_output","attn_hidden","mlp_hyper",
                                     "mlp_inj","route_ids","route_weights","route_logits","route_probs",
                                     "shared","routes"};
                for (unsigned j=0;j<sizeof(raw)/sizeof(*raw);j++) {
                    id<MTLBuffer> buffer=(__bridge id<MTLBuffer>)raw[j];
                    if (!buffer || buffer.storageMode!=MTLStorageModeShared ||
                        !buffer.contents || buffer.length<bytes[j]) return 0;
                    char path[1024];
                    int n=snprintf(path,sizeof(path),"%s/step%04u-layer%02u-%s.bin",
                        dir,s->position,i,names[j]);
                    if (n<0 || (size_t)n>=sizeof(path)) return 0;
                    FILE *file=fopen(path,"wbx");
                    if (!file) return 0;
                    size_t wrote=fwrite(buffer.contents,1,bytes[j],file);
                    int failed=wrote!=bytes[j];
                    if (fclose(file)) failed=1;
                    if (failed) return 0;
                }
            }
#endif
            // Known input with no readout: layer 39 still owns a KV row.
            // Keep its complete prefix, omitting only stateless MoE and head.
            if (i==38 && !next) break;
        }
    }
    if (!next && !native_qwen4_routed_moe_drain(b->moe)) return 0;
    id<MTLCommandQueue> queue=(__bridge id<MTLCommandQueue>)b->queue;
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    if (!cmd) return 0;
    if (!next) {
        if (!native_qwen4_prefix_encode(b->prefix,(__bridge void *)cmd,39,b->batch->x)) return 0;
    } else if (!native_qwen4_tail_encode(b->tail,b->prefix,(__bridge void *)cmd)) return 0;
    s->tail=cmd;
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status!=MTLCommandBufferStatusCompleted) return 0;
    s->tail=nil;
    if (!next) return finish(s,1);
    id<MTLBuffer> out=(__bridge id<MTLBuffer>)b->tail->token;
    uint32_t prediction;
    memcpy(&prediction,out.contents,sizeof(prediction));
    if (prediction>=NATIVE_QWEN4_VOCAB_SIZE || !finish(s,1)) return 0;
    *next=prediction;
    return 1;
}

int native_qwen4_decode_step(native_qwen4_decode *s,unsigned position,unsigned token,uint32_t *next) {
    @autoreleasepool {
#if Q4_CHAIN_LAYERS
        // The experimental pipeline has a separate bulk ingestion path.
        if (!next) return 0;
#endif
        if (!s || s->pending || s->invalid || s->position!=position ||
            position>=s->b.capacity || token>=NATIVE_QWEN4_EMBED_VOCAB ||
            !s->b.begin(s->b.ple,position,token)) return 0;
        s->pending=1;
        s->b.prefix->position=position;
        s->b.prefix->token=token;
        if (traverse(s,next)) return 1;
        native_qwen4_decode_drain(s);
        return 0;
    }
}
