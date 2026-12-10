#import "native_decoder_layer_checkpoint.h"
#include "native_rotation_shader.h"
#include <stdlib.h>
#include <string.h>

@interface LayerPipelines : NSObject {
@public
    native_layer_metal_pipelines view;
    packed_moe_region_pipelines *moe;
    bool attention_word_interleaved;
    bool attention_rtr4_word_interleaved;
}
@property(nonatomic,strong) id<MTLDevice> device;
@property(nonatomic,strong) NSArray *owners;
@end
@implementation LayerPipelines
- (void)dealloc { packed_moe_region_pipelines_free(moe); }
@end

@interface LayerWeights : NSObject {
@public
    native_layer_checkpoint_plan plan;
    id<MTLBuffer> dense[NLP_COUNT][NDP_BUFFER_COUNT];
    id<MTLBuffer> attention[NAP_BUFFER_COUNT];
    id<MTLBuffer> conv[NLC_COUNT][NC_BUFFER_COUNT];
    id<MTLBuffer> relative;
    packed_moe_region_layer *moe;
}
@property(nonatomic,strong) LayerPipelines *pipelines;
@end
@implementation LayerWeights
- (void)dealloc { packed_moe_region_layer_free(moe); }
@end

@interface LayerScratch : NSObject {
@public
    uint32_t tokens;
    id<MTLBuffer> dense[NLP_COUNT][NDP_BUFFER_COUNT];
    id<MTLBuffer> attention[NAP_BUFFER_COUNT];
    id<MTLBuffer> conv[NLC_COUNT][NC_BUFFER_COUNT];
    id<MTLBuffer> kv_output, kv_partial, gated, moe_input, moe_raw;
    packed_moe_region_workspace *workspace;
}
@property(nonatomic,strong) LayerPipelines *pipelines;
@end
@implementation LayerScratch
- (void)dealloc { packed_moe_region_workspace_free(workspace); }
@end

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name) {
    if (library.device!=device) return nil;
    id<MTLFunction> function=[library newFunctionWithName:name];
    if (!function) return nil;
    return [device newComputePipelineStateWithFunction:function error:nil];
}

native_layer_checkpoint_pipelines *native_layer_checkpoint_pipelines_create(
    id<MTLDevice> device, id<MTLLibrary> attention, id<MTLLibrary> kv, id<MTLLibrary> conv) {
    if (!device) return NULL;
    @autoreleasepool { @try {
        LayerPipelines *p=[LayerPipelines new];
        p.device=device;
        id<MTLLibrary> dense=native_dense_projection_library(device,NULL);
        id<MTLLibrary> libs[]={dense,dense,attention,attention,kv,kv,conv,conv,conv};
        NSArray *names=@[@"native_dense_rotate",@"native_dense_project",@"native_attention_prep",
            @"native_attention_gate",@"native_kv_attention",@"native_kv_append",@"native_conv_apply",
            @"native_conv_project",@"native_conv_append"];
        NSMutableArray *owners=[NSMutableArray array];
        for (unsigned i=0;i<names.count;++i) {
            id<MTLComputePipelineState> state=pipeline(device,libs[i],names[i]);
            if (!state) return NULL;
            [owners addObject:state];
        }
        p->view=(native_layer_metal_pipelines){.rotate=owners[0],.project=owners[1],
            .prep=owners[2],.gate=owners[3],.kv_attention=owners[4],.kv_append=owners[5],
            .convolution=owners[6],.dynamic=owners[7],.conv_append=owners[8]};
        int conv_simd=native_conv_project_mode(getenv("NATIVE_METAL_CONV_PROJECT_SIMD"));
        if (conv_simd) {
            NSArray *variants=@[@"native_conv_project",@"native_conv_project_simd",
                @"native_conv_project_simd_chunk4",@"native_conv_project_simd_split8"];
            id<MTLComputePipelineState> state=pipeline(device,conv,variants[conv_simd]);
            if (!state || state.threadExecutionWidth!=32 ||
                state.maxTotalThreadsPerThreadgroup<native_conv_project_threads(conv_simd)) return NULL;
            [owners addObject:state];
            p->view.dynamic_simd=state;
            p->view.dynamic_simd_mode=conv_simd;
        }
        const char *fp8=getenv("NATIVE_METAL_HIERARCHICAL_KV_BRANCHLESS_FP8");
        bool branchless=fp8 && !strcmp(fp8,"1");
        const char *tiered=getenv("NATIVE_METAL_HIERARCHICAL_KV");
        if (tiered && !strcmp(tiered,"1")) {
            id<MTLComputePipelineState> attn=pipeline(device,kv,branchless?@"native_kv_tiered_attention_branchless":@"native_kv_tiered_attention");
            id<MTLComputePipelineState> append=pipeline(device,kv,@"native_kv_tiered_append");
            if (!attn || !append) return NULL;
            [owners addObjectsFromArray:@[attn,append]];
            p->view.kv_tiered_attention=attn;
            p->view.kv_tiered_append=append;
        }
        const char *ordered=getenv("NATIVE_METAL_KV_ORDERED_SPLIT_K");
        if (ordered && !strcmp(ordered,"1")) {
            id<MTLComputePipelineState> compact=pipeline(device,kv,@"native_kv_compact");
            const char *segmented=getenv("NATIVE_METAL_KV_SEGMENTED_SPLIT");
            const char *vector_half=getenv("NATIVE_METAL_KV_VECTOR_HALF");
            NSString *partial_name=@"native_kv_ordered_partial";
            if (segmented && !strcmp(segmented,"1"))
                partial_name=vector_half && !strcmp(vector_half,"1")?
                    @"native_kv_ordered_partial_vector_half":@"native_kv_ordered_partial_segmented";
            id<MTLComputePipelineState> partial=pipeline(device,kv,partial_name);
            id<MTLComputePipelineState> reduce=pipeline(device,kv,@"native_kv_ordered_reduce");
            if (!compact || !partial || !reduce) return NULL;
            [owners addObjectsFromArray:@[compact,partial,reduce]];
            p->view.kv_compact=compact;
            p->view.kv_partial=partial;
            p->view.kv_reduce=reduce;
        }
        const char *tiered_ordered=getenv("NATIVE_METAL_HIERARCHICAL_KV_ORDERED_SPLIT_K");
        if (p->view.kv_tiered_attention && tiered_ordered && !strcmp(tiered_ordered,"1")) {
            const char *vector=getenv("NATIVE_METAL_HIERARCHICAL_KV_VECTOR_HISTORY");
            bool vector_history=vector && !strcmp(vector,"1");
            NSString *name=vector_history?@"native_kv_tiered_ordered_partial_vector_history":
                branchless?@"native_kv_tiered_ordered_partial_branchless":@"native_kv_tiered_ordered_partial";
            id<MTLComputePipelineState> mixed=pipeline(device,kv,name);
            id<MTLComputePipelineState> reduce=p->view.kv_reduce;
            if (!reduce) reduce=pipeline(device,kv,@"native_kv_ordered_reduce");
            if (!mixed || !reduce) return NULL;
            [owners addObjectsFromArray:@[mixed,reduce]];
            p->view.kv_tiered_partial=mixed;
            p->view.kv_reduce=reduce;
        }
        const char *optimized=getenv("NATIVE_METAL_T1_QKV7");
        if (optimized && !strcmp(optimized,"1")) {
            const char *interleaved=getenv("NATIVE_METAL_T1_ATTENTION_WORD_INTERLEAVED");
            p->attention_word_interleaved=interleaved && !strcmp(interleaved,"1");
            const char *rtr4_interleaved=getenv("NATIVE_METAL_T1_ATTENTION_RTR4_WORD_INTERLEAVED");
            p->attention_rtr4_word_interleaved=rtr4_interleaved && !strcmp(rtr4_interleaved,"1");
            id<MTLComputePipelineState> r=pipeline(device,dense,@"native_dense_attention_rotate");
            id<MTLComputePipelineState> q=pipeline(device,dense,@"native_dense_attention_project");
            id<MTLComputePipelineState> o=pipeline(device,dense,@"native_dense_project_window");
            float paley[72*72];
            native_rotation_paley72(paley);
            id<MTLBuffer> table=[device newBufferWithBytes:paley length:sizeof(paley)
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            if (!r || !q || !o || !table) return NULL;
            [owners addObjectsFromArray:@[r,q,o,table]];
            p->view.attention_rotate=r;
            p->view.attention_project=q;
            p->view.project_window=o;
            p->view.paley72=table;
        }
        const char *reuse4=getenv("NATIVE_METAL_DENSE_REUSE4");
        const char *align=getenv("NATIVE_METAL_ALIGN_ATTENTION");
        if ((reuse4 && !strcmp(reuse4,"1")) || (align && !strcmp(align,"1"))) {
            id<MTLComputePipelineState> project=pipeline(device,dense,@"native_dense_project_reuse4");
            if (!project) return NULL;
            [owners addObject:project];
            p->view.project_reuse4=project;
        }
        const char *optimized_o=getenv("NATIVE_METAL_T1_O_SIMD");
        if (optimized_o && !strcmp(optimized_o,"1")) {
            id<MTLComputePipelineState> r=pipeline(device,dense,@"native_dense_rotate3072");
            id<MTLComputePipelineState> o=pipeline(device,dense,@"native_dense_project_o");
            if (!r || !o) return NULL;
            [owners addObjectsFromArray:@[r,o]];
            p->view.rotate3072=r;
            p->view.project_o=o;
            const char *pair=getenv("NATIVE_METAL_O_SIMD_PAIR");
            if (pair && !strcmp(pair,"1")) {
                id<MTLComputePipelineState> op=pipeline(device,dense,@"native_dense_project_o_pair");
                if (!op) return NULL;
                [owners addObject:op];
                p->view.project_o_pair=op;
            }
        }
        p.owners=owners;
        const char *matrix_moe=getenv("NATIVE_METAL_MOE_ROTATION_MATRIX");
        p->moe=packed_moe_region_pipelines_create_with_rotation((__bridge void *)device,
            matrix_moe && !strcmp(matrix_moe,"1"));
        if (!p->moe) return NULL;
        const char *fuse=getenv("NATIVE_METAL_MOE_REDUCE_CONV_T1");
        p->view.moe_reduce_conv_t1=fuse && !strcmp(fuse,"1");
        return (__bridge_retained void *)p;
    } @catch (NSException *e) { (void)e; return NULL; } }
}

void native_layer_checkpoint_pipelines_free(native_layer_checkpoint_pipelines *p) { (void)CFBridgingRelease(p); }
void native_layer_checkpoint_weights_free(native_layer_checkpoint_weights *w) { (void)CFBridgingRelease(w); }
void native_layer_checkpoint_scratch_free(native_layer_checkpoint_scratch *s) { (void)CFBridgingRelease(s); }
const native_layer_metal_pipelines *native_layer_checkpoint_pipeline_view(const native_layer_checkpoint_pipelines *p) {
    return p?&((__bridge LayerPipelines *)(void *)p)->view:NULL;
}
const native_layer_checkpoint_plan *native_layer_checkpoint_weights_plan(const native_layer_checkpoint_weights *w) {
    return w?&((__bridge LayerWeights *)(void *)w)->plan:NULL;
}

static id<MTLBuffer> upload(id<MTLDevice> d, const void *data, size_t bytes) {
    if (!data || !bytes || bytes>d.maxBufferLength) return nil;
    return [d newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
}
static id<MTLBuffer> allocate(id<MTLDevice> d, size_t bytes) {
    if (!bytes || bytes>d.maxBufferLength) return nil;
    return [d newBufferWithLength:bytes options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
}
static id<MTLBuffer> upload_tensor(id<MTLDevice> d, const initialized_tensor *t, size_t bytes) {
    return t->count==bytes/4?upload(d,t->data,bytes):nil;
}

static int weights_upload(LayerWeights *w, const initialized_model *model, size_t layer,
                          const decoder_linears *linears) {
    id<MTLDevice> d=w.pipelines.device;
    const unsigned slots[NLP_COUNT]={0,1,2,5,4,3};
    size_t bytes[NAP_BUFFER_COUNT];
    for (unsigned i=0;i<NLP_COUNT;++i) {
        const initialized_linear *l=&linears->items[slots[i]];
        native_dense_projection_config *c=&w->plan.projection[i];
        c->word_interleaved=i<NLP_OUT &&
            (c->g==2 ? w.pipelines->attention_word_interleaved : w.pipelines->attention_rtr4_word_interleaved) &&
            native_dense_projection_interleave_supported(*c);
        if (!native_dense_projection_sizes(w->plan.projection[i],bytes)) return 0;
        const void *data[]={NULL,l->codes.data,l->scales.data,l->g?(void *)l->lut.data:l->levels.data,
            l->signs_in.data,l->signs_out.data};
        for (unsigned j=NDP_CODES;j<=NDP_SIGNS_OUT;++j) if (bytes[j]) {
            if (j==NDP_CODES && c->word_interleaved) {
                if (bytes[j]>d.maxBufferLength) return 0;
                w->dense[i][j]=[d newBufferWithLength:bytes[j]
                    options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
                if (!w->dense[i][j]) return 0;
                native_dense_projection_interleave_codes(w->dense[i][j].contents,data[j],*c);
            } else w->dense[i][j]=upload(d,data[j],bytes[j]);
            if (!w->dense[i][j]) return 0;
        }
    }
    const attention_steering *a=&model->attention[layer];
    if (!native_attention_prep_sizes(w->plan.prep,bytes)) return 0;
    w->attention[NAP_Q_SCALE]=upload_tensor(d,&a->q_scale,bytes[NAP_Q_SCALE]);
    w->attention[NAP_REL_SCALE]=upload_tensor(d,&a->rel_scale,bytes[NAP_REL_SCALE]);
    w->attention[NAP_SINK_WEIGHT]=upload_tensor(d,&a->sink_w,bytes[NAP_SINK_WEIGHT]);
    if (!w->attention[NAP_Q_SCALE] || !w->attention[NAP_REL_SCALE] || !w->attention[NAP_SINK_WEIGHT]) return 0;
    if (a->rel_proj.count!=1024*16 || !a->rel_proj.data) return 0;
    float relative[1024*16];
    for (unsigned i=0;i<1024;++i)
        for (unsigned j=0;j<16;++j) relative[i*16+j]=a->rel_proj.data[j*1024+i];
    w->relative=upload(d,relative,sizeof(relative));
    if (!w->relative) return 0;
    const initialized_conv_layer *c=&model->convolutions[layer];
    const initialized_tensor *static_weights[]={c->is_sliding?&c->k_conv:&c->k_dyn_static,
        c->is_sliding?&c->v_conv:&c->v_dyn_static,&c->post_attn_conv,&c->post_mlp_conv};
    const initialized_tensor *dynamic_weights[]={&c->k_dyn_proj,&c->v_dyn_proj};
    for (unsigned i=0;i<NLC_COUNT;++i) {
        if (!native_conv_sizes(&w->plan.conv[i],1,bytes)) return 0;
        w->conv[i][NC_WEIGHT]=upload_tensor(d,static_weights[i],bytes[NC_WEIGHT]);
        if (!w->conv[i][NC_WEIGHT]) return 0;
        if (bytes[NC_DYN_WEIGHT]) {
            w->conv[i][NC_DYN_WEIGHT]=upload_tensor(d,dynamic_weights[i],bytes[NC_DYN_WEIGHT]);
            if (!w->conv[i][NC_DYN_WEIGHT]) return 0;
        }
    }
    w->moe=packed_moe_region_layer_create(w.pipelines->moe,&model->experts[layer],
        &model->expert_fallbacks[layer],&model->routers[layer],&model->fast_routers[layer]);
    return w->moe!=NULL;
}

native_layer_checkpoint_weights *native_layer_checkpoint_weights_create(
    const native_layer_checkpoint_pipelines *pipelines, const initialized_model *model, size_t layer,
    uint32_t max_tokens, uint32_t capacity) {
    if (!pipelines || !model || layer>=model->count || !model->weights.layers ||
        !model->experts || !model->expert_fallbacks || !model->routers || !model->fast_routers) return NULL;
    decoder_linears linears={0};
    if (!decoder_linears_init(&linears,model->weights.layers[layer].packed,model->weights.luts)) return NULL;
    native_layer_checkpoint_weights *result=NULL;
    @autoreleasepool { @try {
        LayerWeights *w=[LayerWeights new];
        w.pipelines=(__bridge LayerPipelines *)(void *)pipelines;
        if (native_layer_checkpoint_plan_init(&w->plan,model,layer,&linears,max_tokens,capacity) &&
            weights_upload(w,model,layer,&linears)) result=(__bridge_retained void *)w;
    } @catch (NSException *e) { (void)e; } }
    decoder_linears_free(&linears);
    return result;
}

native_layer_checkpoint_scratch *native_layer_checkpoint_scratch_create(
    const native_layer_checkpoint_pipelines *pipelines, const native_layer_checkpoint_plan *plan) {
    if (!pipelines || !plan || !plan->prep.tokens || plan->prep.tokens>8) return NULL;
    @autoreleasepool { @try {
        LayerScratch *s=[LayerScratch new];
        s.pipelines=(__bridge LayerPipelines *)(void *)pipelines;
        id<MTLDevice> d=s.pipelines.device;
        s->tokens=plan->prep.tokens;
        size_t bytes[NAP_BUFFER_COUNT];
        for (unsigned i=0;i<NLP_COUNT;++i) {
            if (plan->projection[i].tokens!=s->tokens || !native_dense_projection_sizes(plan->projection[i],bytes)) return NULL;
            for (unsigned j=NDP_SCRATCH;j<=NDP_OUTPUT;++j) {
                s->dense[i][j]=allocate(d,bytes[j]);
                if (!s->dense[i][j]) return NULL;
            }
        }
        if (!native_attention_prep_sizes(plan->prep,bytes)) return NULL;
        for (unsigned i=NAP_OUT_Q;i<NAP_BUFFER_COUNT;++i) {
            s->attention[i]=allocate(d,bytes[i]);
            if (!s->attention[i]) return NULL;
        }
        for (unsigned i=0;i<NLC_COUNT;++i) {
            native_conv_config c=plan->conv[i];
            if (c.tokens!=s->tokens || !native_conv_sizes(&c,1,bytes)) return NULL;
            s->conv[i][NC_OUTPUT]=allocate(d,bytes[NC_OUTPUT]);
            if (!s->conv[i][NC_OUTPUT]) return NULL;
            // Reserve dynamic taps even for sliding plans, permitting serial reuse.
            if (i<=NLC_V) {
                s->conv[i][NC_DYN_TAPS]=allocate(d,s->tokens*8*4*4);
                if (!s->conv[i][NC_DYN_TAPS]) return NULL;
            }
        }
        s->kv_output=allocate(d,s->tokens*3072*4);
        if (s.pipelines->view.kv_partial || s.pipelines->view.kv_tiered_partial) {
            s->kv_partial=allocate(d,native_kv_ordered_bytes(plan->kv));
            if (!s->kv_partial) return NULL;
        }
        s->gated=allocate(d,s->tokens*3072*4);
        s->moe_input=allocate(d,s->tokens*2304*4);
        s->moe_raw=allocate(d,s->tokens*2304*4);
        s->workspace=packed_moe_region_workspace_create(s.pipelines->moe,s->tokens);
        if (!s->kv_output || !s->gated || !s->moe_input || !s->moe_raw || !s->workspace) return NULL;
        return (__bridge_retained void *)s;
    } @catch (NSException *e) { (void)e; return NULL; } }
}

static int valid_history(id<MTLBuffer> b, id<MTLDevice> d, size_t bytes) {
    return b && b.device==d && b.length>=bytes && b.hazardTrackingMode!=MTLHazardTrackingModeUntracked;
}
static int bind_history(native_layer_metal_bindings *dst,
    const native_layer_checkpoint_weights *weights, native_layer_checkpoint_scratch *scratch,
    id<MTLBuffer> const kv_history[2], id<MTLBuffer> const cold[2], native_kv_tiers tiers,
    id<MTLBuffer> const conv_history[NLC_COUNT], int paired, const native_layer_ssd_history *ssd) {
    if (!dst || !weights || !scratch || !kv_history || !conv_history || (paired!=0 && paired!=1)) return 0;
    LayerWeights *w=(__bridge LayerWeights *)(void *)weights;
    LayerScratch *s=(__bridge LayerScratch *)scratch;
    if (w.pipelines!=s.pipelines || s->tokens!=w->plan.prep.tokens) return 0;
    native_layer_metal_bindings b={0};
    size_t bytes[NAP_BUFFER_COUNT];
    native_kv_config k=w->plan.kv;
    if (!native_kv_sizes(&k,1,bytes)) return 0;
    if (ssd) {
        if (tiers.recent || k.window || ssd->ring_capacity<k.tokens) return 0;
        bytes[1]=bytes[2]=(size_t)ssd->ring_capacity*k.kv_heads*k.dim*2;
        b.ssd=ssd;
    }
    if (tiers.recent) {
        native_kv_tiers expected;
        if (!cold || !native_kv_tiers_init(k,tiers.recent,&expected) ||
            tiers.hot_capacity!=expected.hot_capacity || tiers.cold_capacity!=expected.cold_capacity || tiers.cold_len ||
            !s.pipelines->view.kv_tiered_attention || !s.pipelines->view.kv_tiered_append) return 0;
        bytes[1]=bytes[2]=(size_t)tiers.hot_capacity*k.kv_heads*k.dim*2;
        size_t cold_bytes=(size_t)tiers.cold_capacity*k.kv_heads*k.dim;
        for (unsigned i=0;i<2;++i) {
            if (!valid_history(cold[i],s.pipelines.device,cold_bytes)) return 0;
            b.cold[i]=cold[i];
        }
        b.tiers=tiers;
    }
    id<MTLBuffer> histories[2+NLC_COUNT]={kv_history[0],kv_history[1]};
    for (unsigned i=0;i<2;++i) if (!valid_history(histories[i],s.pipelines.device,bytes[i+1])) return 0;
    for (unsigned i=0;i<NLC_COUNT;++i) {
        native_conv_config c=w->plan.conv[i];
        histories[i+2]=conv_history[i];
        if (!native_conv_sizes(&c,1,bytes) || !valid_history(histories[i+2],s.pipelines.device,bytes[NC_HISTORY])) return 0;
        b.conv[i][NC_HISTORY]=histories[i+2];
        b.conv[i][NC_WEIGHT]=w->conv[i][NC_WEIGHT];
        b.conv[i][NC_DYN_WEIGHT]=w->conv[i][NC_DYN_WEIGHT];
        b.conv[i][NC_DYN_TAPS]=c.heads?s->conv[i][NC_DYN_TAPS]:nil;
        if (s->conv[i][NC_OUTPUT].length<bytes[NC_OUTPUT] ||
            (c.heads && s->conv[i][NC_DYN_TAPS].length<bytes[NC_DYN_TAPS])) return 0;
        b.conv[i][NC_OUTPUT]=s->conv[i][NC_OUTPUT];
    }
    for (unsigned i=0;i<2+NLC_COUNT;++i) {
        for (unsigned j=0;j<i;++j) if (histories[i]==histories[j]) return 0;
        if (tiers.recent && (histories[i]==cold[0] || histories[i]==cold[1])) return 0;
    }
    if (tiers.recent && cold[0]==cold[1]) return 0;
    for (unsigned i=0;i<NLP_COUNT;++i) {
        b.projection[i]=w->plan.projection[i];
        if (!native_dense_projection_sizes(b.projection[i],bytes) ||
            s->dense[i][NDP_SCRATCH].length<bytes[NDP_SCRATCH] ||
            s->dense[i][NDP_OUTPUT].length<bytes[NDP_OUTPUT]) return 0;
        for (unsigned j=NDP_CODES;j<=NDP_SIGNS_OUT;++j) b.dense[i][j]=w->dense[i][j];
        b.dense[i][NDP_SCRATCH]=s->dense[i][NDP_SCRATCH];
        b.dense[i][NDP_OUTPUT]=s->dense[i][NDP_OUTPUT];
    }
    b.prep=w->plan.prep;
    for (unsigned i=NAP_Q_SCALE;i<=NAP_SINK_WEIGHT;++i) b.attention[i]=w->attention[i];
    if (!native_attention_prep_sizes(b.prep,bytes)) return 0;
    for (unsigned i=NAP_OUT_Q;i<NAP_BUFFER_COUNT;++i) {
        if (s->attention[i].length<bytes[i]) return 0;
        b.attention[i]=s->attention[i];
    }
    b.kv[1]=kv_history[0]; b.kv[2]=kv_history[1]; b.kv[7]=w->relative; b.kv[8]=s->kv_output;
    b.kv_partial=s->kv_partial;
    b.gated=s->gated; b.moe_input=s->moe_input; b.moe_raw=s->moe_raw;
    b.moe=w->moe; b.workspace=s->workspace; b.gate_cap=w->plan.gate_cap; b.up_cap=w->plan.up_cap; b.paired=paired;
    *dst=b;
    return 1;
}

int native_layer_checkpoint_bind_tiered(native_layer_metal_bindings *dst,
    const native_layer_checkpoint_weights *weights, native_layer_checkpoint_scratch *scratch,
    id<MTLBuffer> const kv_history[2], id<MTLBuffer> const cold[2], native_kv_tiers tiers,
    id<MTLBuffer> const conv_history[NLC_COUNT], int paired) {
    return bind_history(dst,weights,scratch,kv_history,cold,tiers,conv_history,paired,NULL);
}

int native_layer_checkpoint_bind_ssd(native_layer_metal_bindings *dst,
    const native_layer_checkpoint_weights *weights, native_layer_checkpoint_scratch *scratch,
    id<MTLBuffer> const kv_history[2], const native_layer_ssd_history *ssd,
    id<MTLBuffer> const conv_history[NLC_COUNT], int paired) {
    return bind_history(dst,weights,scratch,kv_history,NULL,(native_kv_tiers){0},conv_history,paired,ssd);
}

int native_layer_checkpoint_bind(native_layer_metal_bindings *dst,
    const native_layer_checkpoint_weights *weights, native_layer_checkpoint_scratch *scratch,
    id<MTLBuffer> const kv_history[2], id<MTLBuffer> const conv_history[NLC_COUNT], int paired) {
    return native_layer_checkpoint_bind_tiered(dst,weights,scratch,kv_history,NULL,(native_kv_tiers){0},conv_history,paired);
}
