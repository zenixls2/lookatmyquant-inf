#import "native_model_checkpoint.h"
#include <stdlib.h>
#include <string.h>
#include "native_ssd_slot.h"

@interface ModelCheckpoint : NSObject {
@public
    native_model_checkpoint_plan plan;
    native_model_metal_pipelines pipelines;
    native_model_metal_bindings bindings;
    native_model_metal_workspace workspace;
    native_model_metal_pending pending;
    native_layer_checkpoint_pipelines *layer_pipelines;
    native_layer_checkpoint_weights **weights;
    native_layer_checkpoint_scratch *scratch;
    native_model_metal_layer *layers;
    native_layer_metal_bindings *visits;
    native_kv_transaction *kv;
    native_conv_transaction (*conv)[NLC_COUNT];
    id<MTLBuffer> __unsafe_unretained *queries;
    id<MTLBuffer> __unsafe_unretained (*kv_history)[2];
    id<MTLBuffer> __unsafe_unretained (*cold_history)[2];
    native_kv_tiers *tiers;
    native_ssd_slot **ssd_slots;
    native_layer_ssd_history *ssd_history;
    native_ssd_append_source *ssd_sources;
    native_ssd_stage *ssd_stage;
    native_ssd_sink_retention *ssd_retention;
    uint32_t ssd_sink, ssd_recent, ssd_width, ssd_resident_recent;
    size_t ssd_count;
}
@property(nonatomic,strong) id<MTLDevice> device;
@property(nonatomic,strong) NSMutableArray *owners;
@property(nonatomic,strong) id<MTLCommandBuffer> command;
@end
@implementation ModelCheckpoint
- (void)dealloc {
    if (weights) for (size_t i=0;i<plan.cache.layers;++i) native_layer_checkpoint_weights_free(weights[i]);
    native_layer_checkpoint_scratch_free(scratch);
    native_layer_checkpoint_pipelines_free(layer_pipelines);
    if (ssd_slots) for (size_t i=0;i<plan.cache.slot_count;++i)
        native_ssd_slot_destroy(ssd_slots[i]);
    native_ssd_stage_destroy(ssd_stage);
    free(ssd_slots); free(ssd_history); free(ssd_sources); free(ssd_retention);
    free(weights); free(layers); free(visits); free(kv); free(conv); free(queries); free(kv_history); free(cold_history); free(tiers);
    native_model_checkpoint_plan_free(&plan);
}
@end

static id<MTLBuffer> buffer(ModelCheckpoint *o, size_t bytes, const void *data) {
    if (!bytes || bytes>o.device.maxBufferLength) return nil;
    id<MTLBuffer> b=data?[o.device newBufferWithBytes:data length:bytes
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked]:
        [o.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
    if (b) [o.owners addObject:b];
    return b;
}
static id<MTLBuffer> shared_buffer(ModelCheckpoint *o,size_t bytes) {
    if (!bytes || bytes>o.device.maxBufferLength) return nil;
    id<MTLBuffer> b=[o.device newBufferWithLength:bytes
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    if (b) [o.owners addObject:b];
    return b;
}

static int ssd_option(const char *name,uint32_t fallback,uint32_t *out) {
    const char *text=getenv(name);
    if (!text) { *out=fallback; return 1; }
    char *end=NULL;
    unsigned long value=strtoul(text,&end,10);
    if (!*text || *end || value>UINT32_MAX) return 0;
    *out=(uint32_t)value;
    return 1;
}

static int setup_ssd(ModelCheckpoint *o,id<MTLLibrary> library) {
    const char *directory=getenv("NATIVE_SSD_DIR");
    if (!directory || !*directory) return 1;
    uint32_t workers, ordered, grouped, retain_sink;
    if (!ssd_option("NATIVE_SSD_ORDERED_SPLIT_K",0,&ordered) || ordered>1 ||
        !ssd_option("NATIVE_SSD_ORDERED_GROUPED",0,&grouped) || grouped>1 ||
        (grouped && !ordered) ||
        !ssd_option("NATIVE_SSD_SINK_TOKENS",32,&o->ssd_sink) ||
        !ssd_option("NATIVE_SSD_RECENT_PAGES",128,&o->ssd_recent) ||
        !ssd_option("NATIVE_SSD_READ_WORKERS",1,&workers) ||
        !ssd_option("NATIVE_SSD_RESIDENT_RECENT",0,&o->ssd_resident_recent) ||
        !ssd_option("NATIVE_SSD_RETAIN_SINK",0,&retain_sink) ||
        retain_sink>1 || (retain_sink && !o->ssd_resident_recent) ||
        o->ssd_resident_recent>1 ||
        !workers || workers>NATIVE_SSD_MAX_READ_WORKERS) return 0;
    uint64_t budget=((uint64_t)o->ssd_sink+7)/8+o->ssd_recent+1;
    if (budget*8>=o->plan.capacity) return 1;
    if (o->pipelines.layer.kv_tiered_attention || budget>UINT32_MAX/8) return 0;
    o->ssd_width=o->ssd_resident_recent ?
        (uint32_t)(((uint64_t)o->ssd_sink+7)/8+1) : (uint32_t)budget;
    size_t slots=o->plan.cache.slot_count;
    o->ssd_slots=calloc(slots,sizeof(*o->ssd_slots));
    o->ssd_history=calloc(slots,sizeof(*o->ssd_history));
    o->ssd_sources=calloc(slots,sizeof(*o->ssd_sources));
    if (retain_sink && !(o->ssd_retention=calloc(slots,sizeof(*o->ssd_retention)))) return 0;
    o->ssd_stage=native_ssd_stage_create(o->plan.rows*24,o->ssd_width,o->ssd_width*8);
    if (!o->ssd_slots || !o->ssd_history || !o->ssd_sources || !o->ssd_stage ||
        !native_ssd_stage_set_read_workers(o->ssd_stage,workers)) return 0;
    id<MTLFunction> f=[library newFunctionWithName:@"native_ssd_attention_ring"];
    if (!f) return 0;
    id<MTLComputePipelineState> pipeline=[o.device newComputePipelineStateWithFunction:f error:nil];
    if (!pipeline) return 0;
    [o.owners addObject:pipeline]; o->pipelines.layer.ssd_attention=pipeline;
    if (ordered) {
        // The dense ordered switch owns the shared scratch and reduction pipeline.
        if (!o->pipelines.layer.kv_partial || !o->pipelines.layer.kv_reduce) return 0;
        id<MTLFunction> compact=[library newFunctionWithName:@"native_ssd_attention_ordered_compact"];
        NSString *partial_name=grouped?@"native_ssd_attention_ordered_partial_pair":
            @"native_ssd_attention_ordered_partial";
        id<MTLFunction> partial=[library newFunctionWithName:partial_name];
        if (!compact || !partial) return 0;
        id<MTLComputePipelineState> cp=[o.device newComputePipelineStateWithFunction:compact error:nil];
        id<MTLComputePipelineState> pp=[o.device newComputePipelineStateWithFunction:partial error:nil];
        if (!cp || !pp) return 0;
        [o.owners addObjectsFromArray:@[cp,pp]];
        o->pipelines.layer.ssd_ordered_compact=cp;
        o->pipelines.layer.ssd_ordered_partial=pp;
        o->pipelines.layer.ssd_ordered_grouped=grouped;
    }
    return 1;
}

static int prepare_ssd(ModelCheckpoint *o,uint32_t rows) {
    if (!o->ssd_count) return 1;
    uint32_t base=o->conv[0][0].committed.old;
    if (o->ssd_resident_recent)
        for (size_t i=0;i<o->ssd_count;++i)
            o->ssd_sources[i].ring_start=base%o->ssd_sources[i].ring_capacity;
    native_ssd_visibility visibility[8];
    for (uint32_t i=0;i<rows;++i) visibility[i]=(native_ssd_visibility){base,base,base};
    for (size_t s=0;s<o->plan.cache.slot_count;++s) if (o->ssd_slots[s]) {
        native_layer_ssd_history *h=&o->ssd_history[s];
        native_kv_config k=o->kv[s].committed;
        native_ssd_staged staged;
        if (o->ssd_resident_recent) {
            uint32_t start=native_ssd_recent_start(base,o->ssd_sink,o->ssd_recent);
            h->ring_count=base-start;
            h->ring_start=start%h->ring_capacity;
            if (o->ssd_retention) {
                if (!native_ssd_stage_sink_retained(o->ssd_stage,o->ssd_slots[s],
                    rows,k.heads,k.dim,o->ssd_sink,&o->ssd_retention[s],
                    h->pages.contents,h->descriptors.contents,h->selection.contents,&staged))
                    return 0;
            } else if (!native_ssd_stage_sink(o->ssd_stage,o->ssd_slots[s],rows,k.heads,k.dim,
                o->ssd_sink,&staged)) return 0;
        } else if (!native_ssd_stage_prefetch(o->ssd_stage,o->ssd_slots[s],rows,k.heads,k.dim,
            visibility,o->ssd_sink,o->ssd_recent,&staged)) return 0;
        native_ssd_attention_config c={rows,k.heads,k.kv_heads,k.dim,staged.page_count,
            staged.selection_width,base,k.window,k.rel_extent,k.rel_dim,0};
        size_t bytes[8];
        if (!native_ssd_attention_sizes(&c,bytes) ||
            !native_ssd_attention_tail_validate((native_ssd_attention_tail_config){c,0},
                staged.descriptors,staged.selection)) return 0;
        if (!o->ssd_retention) {
            if (c.pages) {
                memcpy(h->pages.contents,staged.pages,bytes[1]);
                memcpy(h->descriptors.contents,staged.descriptors,bytes[2]);
            }
            memcpy(h->selection.contents,staged.selection,bytes[3]);
        }
        h->history=c;
    }
    return 1;
}
static id<MTLBuffer> upload_tensor(ModelCheckpoint *o, const initialized_tensor *t) {
    return buffer(o,t->count*sizeof(float),t->data);
}
static int arithmetic(ModelCheckpoint *o, id<MTLLibrary> library) {
    if (!library || library.device!=o.device) return 0;
    const char *depth=getenv("NATIVE_DECODER_DEPTH_SIMD");
    BOOL depth_simd=depth && !strcmp(depth,"1");
    const char *reuse=getenv("NATIVE_DECODER_DEPTH_REUSE");
    BOOL depth_reuse=reuse && !strcmp(reuse,"1");
    const char *rank64=getenv("NATIVE_DECODER_MESSAGE_RANK64");
    BOOL message_rank64=rank64 && !strcmp(rank64,"1");
    const char *half=getenv("NATIVE_DECODER_MESSAGE_FP16");
    BOOL message_half=half && !strcmp(half,"1");
    NSArray *depth_names;
    if (depth_reuse)
        depth_names=@[depth_simd?@"native_decoder_depth_scores_simd":@"native_decoder_depth_scores",
            depth_simd?@"native_decoder_depth_prepare_simd":@"native_decoder_depth_prepare",
            @"native_decoder_depth_blend_prepared"];
    else
        depth_names=depth_simd?@[@"native_decoder_depth_scores_simd",@"native_decoder_depth_blend_simd"]:
            @[@"native_decoder_depth_scores",@"native_decoder_depth_blend"];
    NSArray *names=@[@[@"native_decoder_copy"],@[@"native_decoder_add"],@[@"native_decoder_rms"],
        depth_names,
        message_half?@[@"native_decoder_message_half_cat",@"native_decoder_message_half_down",
            @"native_decoder_message_half_up",@"native_decoder_message_half_norm"]:
        @[@"native_decoder_message_cat",@"native_decoder_message_down",
            message_rank64?@"native_decoder_message_blend_rank64":@"native_decoder_message_blend"]];
    for (unsigned i=0;i<names.count;++i) {
        NSArray *ops=names[i];
        for (unsigned j=0;j<ops.count;++j) {
            id<MTLFunction> f=[library newFunctionWithName:ops[j]];
            if (!f) return 0;
            id<MTLComputePipelineState> p;
            if ((i==ND_DEPTH && (depth_simd || depth_reuse)) || (i==ND_MESSAGE && message_half)) {
                MTLComputePipelineDescriptor *descriptor=[MTLComputePipelineDescriptor new];
                descriptor.computeFunction=f;
                descriptor.label=ops[j];
                p=[o.device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone
                    reflection:nil error:nil];
            } else p=[o.device newComputePipelineStateWithFunction:f error:nil];
            if (!p) return 0;
            [o.owners addObject:p]; o->pipelines.arithmetic[i][j]=p;
        }
    }
    const char *depth_fused=getenv("NATIVE_DECODER_DEPTH_FUSED");
    if (depth_fused && !strcmp(depth_fused,"1")) {
        MTLComputePipelineDescriptor *descriptor=[MTLComputePipelineDescriptor new];
        descriptor.label=@"native_decoder_depth_fused";
        descriptor.computeFunction=[library newFunctionWithName:descriptor.label];
        if (!descriptor.computeFunction) return 0;
        id<MTLComputePipelineState> p=[o.device newComputePipelineStateWithDescriptor:descriptor
            options:MTLPipelineOptionNone reflection:nil error:nil];
        if (!p) return 0;
        [o.owners addObject:p]; o->pipelines.arithmetic[ND_DEPTH][3]=p;
    }
    const char *rms_simd=getenv("NATIVE_DECODER_RMS_SIMD");
    const char *rms_cache=getenv("NATIVE_DECODER_RMS_REGISTER_CACHE");
    NSString *cache_name=nil;
    if (rms_cache && !strcmp(rms_cache,"1")) cache_name=@"native_decoder_rms_cached_2304";
    if (rms_cache && !strcmp(rms_cache,"mlx")) cache_name=@"native_decoder_rms_cached_mlx_2304";
    if (cache_name) {
        MTLComputePipelineDescriptor *descriptor=[MTLComputePipelineDescriptor new];
        descriptor.computeFunction=[library newFunctionWithName:cache_name];
        descriptor.label=cache_name;
        if (!descriptor.computeFunction) return 0;
        id<MTLComputePipelineState> p=[o.device newComputePipelineStateWithDescriptor:descriptor
            options:MTLPipelineOptionNone reflection:nil error:nil];
        if (!p) return 0;
        [o.owners addObject:p]; o->pipelines.arithmetic[ND_RMS][1]=p;
    }
    if (rms_simd && rms_simd[0]=='1' && !rms_simd[1]) {
        id<MTLFunction> f=[library newFunctionWithName:@"native_decoder_rms_simd"];
        if (!f) return 0;
        id<MTLComputePipelineState> p=[o.device newComputePipelineStateWithFunction:f error:nil];
        if (!p) return 0;
        [o.owners addObject:p]; o->pipelines.arithmetic[ND_RMS][cache_name?2:1]=p;
    }
    return 1;
}
static id<MTLBuffer> upload_gate_half(ModelCheckpoint *o, const message_gate_tensor *a,
    const message_gate_tensor *b) {
    size_t count=a->count+(b?b->count:0);
    _Float16 *half=malloc(count*sizeof(*half));
    if (!half) return nil;
    const message_gate_tensor *t[]={a,b};
    size_t offset=0;
    for (unsigned j=0;j<(b?2:1);++j) {
        for (size_t i=0;i<t[j]->count;++i) {
            uint32_t bits=(uint32_t)t[j]->data[i]<<16;
            float value;
            memcpy(&value,&bits,sizeof(value));
            half[offset+i]=(_Float16)value;
        }
        offset+=t[j]->count;
    }
    id<MTLBuffer> result=buffer(o,count*sizeof(*half),half);
    free(half);
    return result;
}
static int layer_arithmetic(ModelCheckpoint *o, const initialized_model *m, size_t i) {
    native_model_metal_layer *l=&o->layers[i];
    const attention_steering *a=&m->attention[i]; const decoder_norms *n=&m->norms[i];
    if (a->has_attn_in_q && !(l->attention_query=upload_tensor(o,&a->attn_in_q))) return 0;
    l->mlp_query=upload_tensor(o,&a->mlp_in_q);
    if (!l->mlp_query) return 0;
    if (n->is_sliding) {
        l->norms[0]=l->norms[1]=l->norms[2]=upload_tensor(o,&n->in_ln);
    } else {
        l->norms[0]=upload_tensor(o,&n->q_in_ln); l->norms[1]=upload_tensor(o,&n->k_in_ln); l->norms[2]=upload_tensor(o,&n->v_in_ln);
    }
    l->norms[3]=upload_tensor(o,&n->post_attn_ln);
    for (unsigned j=0;j<4;++j) if (!l->norms[j]) return 0;
    const message_gate_state *g=&m->message_gates[i];
    if (g->is_loop) {
        const message_gate_weights *gs[]={&g->q,&g->k,&g->v,&g->mlp};
        for (unsigned j=0;j<4;++j) {
            const message_gate_weights *w=gs[j];
            if ([o->pipelines.arithmetic[ND_MESSAGE][0].label isEqualToString:@"native_decoder_message_half_cat"]) {
                if (w->down_proj.shape[0]!=64) return 0;
                l->gates[j]=(native_model_metal_gate){64,upload_gate_half(o,&w->down_proj,NULL),
                    upload_gate_half(o,&w->forget_proj,&w->message_proj),nil};
                if (!l->gates[j].down || !l->gates[j].forget) return 0;
                continue;
            }
            l->gates[j]=(native_model_metal_gate){(uint32_t)w->down_proj.shape[0],
                buffer(o,w->down_proj.count*2,w->down_proj.data),
                buffer(o,w->forget_proj.count*2,w->forget_proj.data),
                buffer(o,w->message_proj.count*2,w->message_proj.data)};
            if (!l->gates[j].down || !l->gates[j].forget || !l->gates[j].message) return 0;
        }
    }
    return 1;
}
static int allocate_workspace(ModelCheckpoint *o) {
    native_model_metal_workspace *w=&o->workspace;
    size_t row=o->plan.row_bytes, block=o->plan.block_bytes;
    #define ALLOC(field, bytes) if (!(w->field=buffer(o,bytes,NULL))) return 0
    ALLOC(hidden,row); ALLOC(saved,row); ALLOC(previous,row); ALLOC(output,row);
    ALLOC(blocks,block); ALLOC(previous_blocks,block); ALLOC(depth_raw,3*row);
    ALLOC(messages,4*row); ALLOC(scores,o->plan.score_bytes); ALLOC(gated,row);
    ALLOC(cat,2*row); ALLOC(down,o->plan.down_bytes); ALLOC(residual,row);
    for (unsigned i=0;i<3;++i) { ALLOC(qkv[i],row); }
    #undef ALLOC
    return 1;
}
static int resources(ModelCheckpoint *o, const initialized_model *m, int paired) {
    native_model_checkpoint_plan *p=&o->plan;
    size_t count=p->cache.layers, slots=p->cache.slot_count, messages=p->cache.loop_end-p->cache.loop_start;
    o->weights=calloc(count,sizeof(*o->weights)); o->layers=calloc(count,sizeof(*o->layers));
    o->visits=calloc(slots,sizeof(*o->visits)); o->kv=calloc(slots,sizeof(*o->kv));
    o->conv=calloc(slots,sizeof(*o->conv)); o->kv_history=(__unsafe_unretained id<MTLBuffer> (*)[2])calloc(slots,sizeof(*o->kv_history));
    BOOL tiered=o->pipelines.layer.kv_tiered_attention!=nil;
    if (tiered) {
        o->tiers=calloc(slots,sizeof(*o->tiers));
        o->cold_history=(__unsafe_unretained id<MTLBuffer> (*)[2])calloc(slots,sizeof(*o->cold_history));
        if (!o->tiers || !o->cold_history) return 0;
    }
    o->queries=messages?(__unsafe_unretained id<MTLBuffer> *)calloc(messages,sizeof(*o->queries)):NULL;
    if (!o->weights || !o->layers || !o->visits || !o->kv || !o->conv || !o->kv_history || (messages && !o->queries)) return 0;
    for (size_t i=0;i<count;++i) {
        if (!layer_arithmetic(o,m,i)) return 0;
        o->weights[i]=native_layer_checkpoint_weights_create(o->layer_pipelines,m,i,p->rows,p->capacity);
        if (!o->weights[i]) return 0;
    }
    o->scratch=native_layer_checkpoint_scratch_create(o->layer_pipelines,&p->layers[0]);
    if (!o->scratch) return 0;
    for (size_t s=0;s<slots;++s) if (p->kv_used[s]) {
        native_kv_config c=p->layers[p->visit_layers[s]].kv;
        size_t bytes[9];
        if (!native_kv_sizes(&c,1,bytes)) return 0;
        o->kv[s].committed=c;
        if (o->ssd_slots && !c.window) {
            native_layer_ssd_history *h=&o->ssd_history[s];
            o->ssd_slots[s]=native_ssd_slot_create(getenv("NATIVE_SSD_DIR"),p->capacity,0,1);
            h->ring_capacity=o->ssd_resident_recent?o->ssd_recent*8+7+p->rows:p->rows;
            h->pages=shared_buffer(o,(size_t)o->ssd_width*8*NATIVE_SSD_PAGE_BYTES);
            h->descriptors=shared_buffer(o,(size_t)o->ssd_width*8*sizeof(native_ssd_page));
            h->selection=shared_buffer(o,(size_t)p->rows*c.heads*o->ssd_width*sizeof(uint32_t));
            if (!o->ssd_slots[s] || !h->pages || !h->descriptors || !h->selection) return 0;
            for (unsigned i=0;i<2;++i)
                if (!(o->kv_history[s][i]=shared_buffer(o,(size_t)h->ring_capacity*c.kv_heads*c.dim*2))) return 0;
            o->ssd_sources[o->ssd_count++]=(native_ssd_append_source){o->ssd_slots[s],
                o->kv_history[s][0].contents,o->kv_history[s][1].contents,c.dim,h->ring_capacity,0};
            continue;
        }
        if (tiered && !c.window) {
            if (!native_kv_tiers_init(c,256,&o->tiers[s])) return 0;
            native_kv_tiers t=o->tiers[s];
            bytes[1]=bytes[2]=(size_t)t.hot_capacity*c.kv_heads*c.dim*2;
            size_t cold_bytes=(size_t)t.cold_capacity*c.kv_heads*c.dim;
            for (unsigned i=0;i<2;++i)
                if (!(o->cold_history[s][i]=buffer(o,cold_bytes,NULL))) return 0;
        }
        for (unsigned i=0;i<2;++i) if (!(o->kv_history[s][i]=buffer(o,bytes[i+1],NULL))) return 0;
    }
    for (size_t s=0;s<slots;++s) {
        size_t layer=p->visit_layers[s];
        id<MTLBuffer> conv_history[NLC_COUNT];
        for (unsigned i=0;i<NLC_COUNT;++i) {
            native_conv_config c=p->layers[layer].conv[i]; size_t bytes[NC_BUFFER_COUNT];
            if (!native_conv_sizes(&c,1,bytes)) return 0;
            o->conv[s][i].committed=c;
            if (!(conv_history[i]=buffer(o,bytes[NC_HISTORY],NULL))) return 0;
        }
        id<MTLBuffer> kv_history[2]={o->kv_history[p->visit_kv[s]][0],o->kv_history[p->visit_kv[s]][1]};
        size_t k=p->visit_kv[s];
        if (o->ssd_slots && o->ssd_slots[k]) {
            if (!native_layer_checkpoint_bind_ssd(&o->visits[s],o->weights[layer],o->scratch,
                kv_history,&o->ssd_history[k],conv_history,paired)) return 0;
        } else if (tiered && o->tiers[k].recent) {
            id<MTLBuffer> cold[2]={o->cold_history[k][0],o->cold_history[k][1]};
            if (!native_layer_checkpoint_bind_tiered(&o->visits[s],o->weights[layer],o->scratch,
                kv_history,cold,o->tiers[k],conv_history,paired)) return 0;
        } else if (!native_layer_checkpoint_bind(&o->visits[s],o->weights[layer],o->scratch,kv_history,conv_history,paired)) return 0;
    }
    for (size_t i=0;i<messages;++i) {
        if (!(o->queries[i]=buffer(o,4*2304*sizeof(float),m->global.message_in_q.data+i*4*2304))) return 0;
    }
    o->bindings=(native_model_metal_bindings){2304,p->eps,o->layers,o->visits,o->queries,messages,
        upload_tensor(o,&m->global.final_in_q),upload_tensor(o,&m->global.final_norm_w)};
    return o->bindings.final_query && o->bindings.final_norm && allocate_workspace(o);
}
native_model_checkpoint *native_model_checkpoint_create(id<MTLDevice> device,
    id<MTLLibrary> decoder,id<MTLLibrary> attention,id<MTLLibrary> kv,id<MTLLibrary> conv,
    const initialized_model *model,uint32_t rows,uint32_t capacity,int shared,int paired) {
    if (!device || (paired!=0 && paired!=1)) return NULL;
    @autoreleasepool { @try {
        ModelCheckpoint *o=[ModelCheckpoint new]; o.device=device; o.owners=[NSMutableArray array];
        if (!native_model_checkpoint_plan_init(&o->plan,model,rows,capacity,shared) || !arithmetic(o,decoder)) return NULL;
        o->layer_pipelines=native_layer_checkpoint_pipelines_create(device,attention,kv,conv);
        if (!o->layer_pipelines) return NULL;
        o->pipelines.layer=*native_layer_checkpoint_pipeline_view(o->layer_pipelines);
        if (!setup_ssd(o,kv) || !resources(o,model,paired)) return NULL;
        return (__bridge_retained void *)o;
    } @catch (NSException *e) { (void)e; return NULL; } }
}
void native_model_checkpoint_free(native_model_checkpoint *owner) { (void)CFBridgingRelease(owner); }
const native_model_checkpoint_plan *native_model_checkpoint_geometry(const native_model_checkpoint *owner) {
    return owner?&((__bridge ModelCheckpoint *)(void *)owner)->plan:NULL;
}
id<MTLBuffer> native_model_checkpoint_output(native_model_checkpoint *owner) {
    return owner?((__bridge ModelCheckpoint *)owner)->workspace.output:nil;
}
id<MTLBuffer> native_model_checkpoint_enable_dflash_taps(native_model_checkpoint *owner) {
    if (!owner) return nil;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->plan.cache.slot_count!=48) return nil;
    if (!o->workspace.dflash_taps) {
        id<MTLBuffer> taps=[o.device newBufferWithLength:4*o->plan.row_bytes
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        if (!taps) return nil;
        [o.owners addObject:taps];
        o->workspace.dflash_taps=taps;
    }
    return o->workspace.dflash_taps;
}
uint32_t native_model_checkpoint_position(const native_model_checkpoint *owner) {
    return owner?((__bridge ModelCheckpoint *)(void *)owner)->conv[0][0].committed.old:0;
}
int native_model_checkpoint_kv_memory(const native_model_checkpoint *owner, native_model_kv_memory *result) {
    if (!owner || !result) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)(void *)owner;
    native_model_kv_memory memory={0};
    memory.ssd_slots=(uint32_t)o->ssd_count;
    memory.ssd_sink_tokens=o->ssd_sink;
    memory.ssd_recent_pages=o->ssd_recent;
    memory.ssd_resident_recent=o->ssd_resident_recent;
    memory.ssd_cpu_staging_bytes=native_ssd_stage_allocated_bytes(o->ssd_stage);
    for (size_t s=0;s<o->plan.cache.slot_count;++s) {
        if (!o->plan.kv_used[s]) continue;
        uint64_t bytes=o->kv_history[s][0].length+o->kv_history[s][1].length;
        if (o->kv[s].committed.window) memory.sliding_bytes+=bytes;
        else memory.global_bytes+=bytes;
        if (o->cold_history)
            memory.cold_bytes+=o->cold_history[s][0].length+o->cold_history[s][1].length;
        if (o->ssd_slots && o->ssd_slots[s]) {
            native_ssd_stats stats;
            if (!native_ssd_slot_stats(o->ssd_slots[s],&stats)) return 0;
            native_layer_ssd_history *h=&o->ssd_history[s];
            memory.ssd_ring_bytes+=bytes;
            memory.ssd_staging_bytes+=h->pages.length+h->descriptors.length+h->selection.length;
            memory.ssd_index_allocated_bytes+=((uint64_t)o->plan.capacity+7)/8*
                NATIVE_SSD_HEADS*NATIVE_SSD_DIM*sizeof(uint16_t);
            memory.ssd_archive_bytes+=stats.file_bytes;
            memory.ssd_read_bytes+=stats.read_bytes;
            memory.ssd_write_bytes+=stats.write_bytes;
        }
    }
    *result=memory;
    return 1;
}
id<MTLBuffer> native_model_checkpoint_enable_visit_trace(native_model_checkpoint *owner) {
    if (!owner) return nil;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->plan.cache.slot_count>SIZE_MAX/3/o->plan.row_bytes) return nil;
    if (!o->workspace.visit_trace) {
        id<MTLBuffer> trace=[o.device newBufferWithLength:3*o->plan.cache.slot_count*o->plan.row_bytes
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        if (!trace) return nil;
        [o.owners addObject:trace];
        o->workspace.visit_trace=trace;
    }
    return o->workspace.visit_trace;
}
int native_model_checkpoint_reset(native_model_checkpoint *owner) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->pending.command) return 0;
    for (size_t i=0;i<o->plan.cache.slot_count;++i) {
        if (o->kv[i].active) return 0;
        for (unsigned j=0;j<NLC_COUNT;++j)
            if (o->conv[i][j].active) return 0;
    }
    for (size_t i=0;i<o->plan.cache.slot_count;++i) {
        if (o->ssd_retention) o->ssd_retention[i]=(native_ssd_sink_retention){0};
        if (o->ssd_slots && o->ssd_slots[i] && !native_ssd_slot_truncate(o->ssd_slots[i],0)) return 0;
        o->kv[i].committed.origin=0;
        o->kv[i].committed.old=0;
        o->kv[i].committed.position0=0;
        for (unsigned j=0;j<NLC_COUNT;++j) o->conv[i][j].committed.old=0;
    }
    return 1;
}
int native_model_checkpoint_encode(native_model_checkpoint *owner,id<MTLCommandBuffer> command,id<MTLBuffer> initial,uint32_t rows) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (!rows || rows>o->plan.rows || command.device!=o.device || o.command) return 0;
    @try {
        if (!prepare_ssd(o,rows)) return 0;
        if (!native_model_metal_encode(&o->plan.cache,o->plan.passes,o->plan.flags,rows,&o->pipelines,
            &o->bindings,&o->workspace,command,initial,o->kv,o->conv,&o->pending)) return 0;
    } @catch (NSException *exception) {
        (void)exception;
        if (o->pending.command) native_model_metal_finish(&o->pending,0);
        return 0;
    }
    o.command=command; return 1;
}
int native_model_checkpoint_finish(native_model_checkpoint *owner,uint32_t accepted) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o->ssd_count && accepted && o.command.status==MTLCommandBufferStatusCompleted &&
        accepted<=o->pending.rows &&
        !native_ssd_slot_group_append(o->ssd_sources,o->ssd_count,
            o->conv[0][0].committed.old,accepted)) {
        native_model_metal_finish(&o->pending,0);
        o.command=nil;
        return 0;
    }
    int ok=native_model_metal_finish(&o->pending,accepted);
    if (!o->pending.command) o.command=nil;
    return ok;
}
