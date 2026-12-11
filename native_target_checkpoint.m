#import "native_stage_counters.h"
#import "native_target_checkpoint.h"
#include "native_dense_projection_metal.h"
#include <stdlib.h>
#include <string.h>

@interface TargetCheckpoint : NSObject {
@public
    native_target_checkpoint_plan plan;
    id<MTLBuffer> embedding[NTE_BUFFER_COUNT];
    native_target_head_binding *buckets;
    id<MTLBuffer> order, embedding_output, rotated, logits, best, ids, picks, eos, output;
    id<MTLComputePipelineState> embed_pipeline, rotate_pipeline, project_pipeline, reduce_pipeline, acceptance_pipeline;
    id<MTLLibrary> roots_library;
    id<MTLComputePipelineState> scatter_pipeline, paired_pipeline;
    uint32_t eos_count;
    native_model_checkpoint *pending_model;
    id<MTLCommandBuffer> pending_command;
    uint32_t pending_rows;
}
@end
@implementation TargetCheckpoint
- (void)dealloc {
    if (buckets) {
        for (uint32_t i=0;i<plan.head.buckets;++i)
            for (unsigned j=0;j<NTH_BUCKET_BUFFER_COUNT;++j) buckets[i].buffers[j]=nil;
        free(buckets);
    }
}
@end

static id<MTLComputePipelineState> pipeline(id<MTLDevice> d, id<MTLLibrary> lib,
    NSString *name, unsigned threads) {
    if (lib.device!=d) return nil;
    id<MTLFunction> f=[lib newFunctionWithName:name];
    if (!f) return nil;
    id<MTLComputePipelineState> p=[d newComputePipelineStateWithFunction:f error:nil];
    return p.maxTotalThreadsPerThreadgroup>=threads && (threads==1 || p.threadExecutionWidth==32)?p:nil;
}
static id<MTLBuffer> allocate(id<MTLDevice> d, size_t bytes, MTLResourceOptions storage) {
    if (!bytes || bytes>d.maxBufferLength) return nil;
    return [d newBufferWithLength:bytes options:storage|MTLResourceHazardTrackingModeTracked];
}
static id<MTLBuffer> upload(id<MTLDevice> d, const void *data, size_t bytes) {
    if (!data || !bytes || bytes>d.maxBufferLength) return nil;
    return [d newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
}

native_target_checkpoint *native_target_checkpoint_create(id<MTLDevice> d,
    id<MTLLibrary> acceptance_library, const initialized_model *model,
    uint32_t max_rows, const int32_t *eos, uint32_t eos_count) {
    native_target_checkpoint_plan plan;
    if (!d || acceptance_library.device!=d || (eos_count && !eos) ||
        !native_target_checkpoint_plan_init(&plan,model,max_rows)) return NULL;
    for (uint32_t i=0;i<eos_count;++i)
        if (eos[i]<0 || (uint32_t)eos[i]>=plan.head.vocabulary) return NULL;
    @autoreleasepool { @try {
        TargetCheckpoint *o=[TargetCheckpoint new];
        const char *tiled=getenv("NATIVE_TARGET_TILED_HEAD");
        const char *cached=getenv("NATIVE_TARGET_HEAD_REGISTER_CACHE");
        const char *interleaved=getenv("NATIVE_TARGET_HEAD_WORD_INTERLEAVED");
        plan.head.tiled=interleaved && !strcmp(interleaved,"1")?3:cached && !strcmp(cached,"1")?2:tiled && !strcmp(tiled,"1");
        const char *paired=getenv("NATIVE_TARGET_HEAD_PAIR_TOKENS");
        if (plan.head.tiled==1 && max_rows>1 && paired && !strcmp(paired,"1")) plan.head.tiled=4;
        const char *exact=getenv("NATIVE_TARGET_HEAD_EXACT_F16");
        uint32_t exact_f16=exact && !strcmp(exact,"1");
        o->plan=plan;
        o->eos_count=eos_count;
        id<MTLLibrary> roots=native_target_roots_library(d,NULL);
        o->roots_library=roots;
        id<MTLLibrary> dense=native_dense_projection_library(d,NULL);
        o->embed_pipeline=pipeline(d,roots,@"native_target_embedding",256);
        o->rotate_pipeline=pipeline(d,dense,@"native_dense_rotate",256);
        o->project_pipeline=pipeline(d,roots,plan.head.tiled==3?@"native_target_head_project_interleaved":
            plan.head.tiled==2?@"native_target_head_project_register_cached":
            plan.head.tiled?@"native_target_head_project_tiled":@"native_target_head_project",
            plan.head.tiled?256:128);
        if (plan.head.tiled==4) {
            o->paired_pipeline=pipeline(d,roots,@"native_target_head_project_paired",256);
            if (!o->paired_pipeline) return NULL;
        }
        o->reduce_pipeline=pipeline(d,roots,@"native_target_head_reduce",256);
        o->acceptance_pipeline=pipeline(d,acceptance_library,@"native_acceptance",1);
        if (!o->embed_pipeline || !o->rotate_pipeline || !o->project_pipeline ||
            !o->reduce_pipeline || !o->acceptance_pipeline) return NULL;
        if (!native_target_embedding_upload(d,&model->embedding,o->embedding)) return NULL;
        o->buckets=calloc(plan.head.buckets,sizeof(*o->buckets));
        if (!o->buckets) return NULL;
        for (uint32_t i=0;i<plan.head.buckets;++i)
            if (!native_target_head_upload_bucket_storage(d,plan.head.hidden,&model->head.buckets[i],o->buckets+i,plan.head.tiled==3,exact_f16)) return NULL;
        o->order=upload(d,model->head.order,(size_t)plan.head.vocabulary*4);
        size_t hidden_bytes=(size_t)max_rows*plan.head.hidden*4;
        o->embedding_output=allocate(d,hidden_bytes,MTLResourceStorageModePrivate);
        o->rotated=allocate(d,hidden_bytes,MTLResourceStorageModePrivate);
        o->logits=allocate(d,max_rows*plan.max_bucket_rows*4,MTLResourceStorageModePrivate);
        o->best=allocate(d,max_rows*4,MTLResourceStorageModePrivate);
        o->ids=allocate(d,max_rows*4,MTLResourceStorageModeShared);
        o->picks=allocate(d,max_rows*4,MTLResourceStorageModeShared);
        int32_t dummy=0;
        o->eos=upload(d,eos_count?eos:&dummy,(size_t)(eos_count?eos_count:1)*4);
        o->output=allocate(d,sizeof(native_acceptance_plan),MTLResourceStorageModeShared);
        if (!o->order || !o->embedding_output || !o->rotated || !o->logits || !o->best ||
            !o->ids || !o->picks || !o->eos || !o->output) return NULL;
        return (__bridge_retained void *)o;
    } @catch (NSException *e) { (void)e; return NULL; } }
}
void native_target_checkpoint_free(native_target_checkpoint *owner) { (void)CFBridgingRelease(owner); }
const native_target_checkpoint_plan *native_target_checkpoint_get_plan(const native_target_checkpoint *owner) {
    return owner?&((__bridge TargetCheckpoint *)(void *)owner)->plan:NULL;
}
id<MTLBuffer> native_target_checkpoint_ids(const native_target_checkpoint *owner) {
    return owner?((__bridge TargetCheckpoint *)(void *)owner)->ids:nil;
}
id<MTLBuffer> native_target_checkpoint_picks(const native_target_checkpoint *owner) {
    return owner?((__bridge TargetCheckpoint *)(void *)owner)->picks:nil;
}
int native_target_checkpoint_bind(const native_target_checkpoint *owner,
    const native_model_metal_pipelines *mp, const native_model_metal_bindings *mb,
    const native_model_metal_workspace *mw, native_target_metal_pipelines *p,
    native_target_metal_bindings *b, native_target_metal_workspace *w) {
    if (!owner || !mp || !mb || !mw || !p || !b || !w) return 0;
    TargetCheckpoint *o=(__bridge TargetCheckpoint *)(void *)owner;
    if (mb->width!=o->plan.head.hidden || !mw->output || mw->output.device!=o->ids.device ||
        mw->output.length<(size_t)o->plan.head.tokens*o->plan.head.hidden*4 ||
        mw->output.hazardTrackingMode==MTLHazardTrackingModeUntracked) return 0;
    native_target_metal_bindings binding={0};
    binding.embedding=o->plan.embedding;
    binding.code_words=o->plan.code_words;
    binding.scales=o->plan.scales;
    binding.levels=o->plan.levels;
    for (unsigned i=NTE_INVERSE;i<NTE_OUTPUT;++i) binding.embedding_weights[i]=o->embedding[i];
    binding.model=mb;
    binding.head=o->plan.head;
    binding.head_buckets=o->buckets;
    binding.head_order=o->order;
    *b=binding;
    *p=(native_target_metal_pipelines){o->embed_pipeline,mp,o->rotate_pipeline,
        o->project_pipeline,o->reduce_pipeline,o->acceptance_pipeline};
    *w=(native_target_metal_workspace){o->embedding_output,o->rotated,o->logits,o->best,mw};
    return 1;
}
int native_target_checkpoint_acceptance(const native_target_checkpoint *owner,
    native_acceptance_config config, native_target_metal_acceptance *dst) {
    if (!owner || !dst || !native_acceptance_config_valid(config)) return 0;
    TargetCheckpoint *o=(__bridge TargetCheckpoint *)(void *)owner;
    if (config.rows>o->plan.head.tokens || config.vocab!=o->plan.head.vocabulary ||
        config.eos_count!=o->eos_count) return 0;
    *dst=(native_target_metal_acceptance){config,o->eos,o->output};
    return 1;
}

static int encode_target(native_target_checkpoint *owner,
    native_model_checkpoint *model, id<MTLCommandBuffer> command, uint32_t rows,
    const native_acceptance_config *acceptance, id<MTLBuffer> full_logits, BOOL prefill,
    id<MTLCommandQueue> queue,native_model_split_ready_fn ready,void *user,
    id<MTLCommandBuffer> __strong *final_command) {
    if (!owner || !model || !command || !command.retainedReferences ||
        command.status!=MTLCommandBufferStatusNotEnqueued) return 0;
    TargetCheckpoint *o=(__bridge TargetCheckpoint *)owner;
    const native_model_checkpoint_plan *geometry=native_model_checkpoint_geometry(model);
    id<MTLBuffer> model_output=native_model_checkpoint_output(model);
    if (o->pending_model || !geometry || !rows || rows>o->plan.head.tokens ||
        rows>geometry->rows || command.device!=o->ids.device ||
        model_output.device!=command.device) return 0;
    if (full_logits && (full_logits.device!=command.device ||
        full_logits.hazardTrackingMode==MTLHazardTrackingModeUntracked ||
        full_logits.length<(size_t)rows*o->plan.head.vocabulary*sizeof(float) ||
        full_logits==o->ids || full_logits==o->picks || full_logits==model_output ||
        full_logits==o->eos || full_logits==o->output)) return 0;
    native_target_metal_acceptance a={0};
    if (acceptance && (!native_target_checkpoint_acceptance(owner,*acceptance,&a) ||
        a.config.rows!=rows || a.config.position!=native_model_checkpoint_position(model) ||
        a.config.context>geometry->capacity)) return 0;
    native_target_embedding_config ec=o->plan.embedding;
    native_target_head_config hc=o->plan.head;
    ec.tokens=hc.tokens=rows;
    if (hc.tiled==4 && rows==1) hc.tiled=1;
    id<MTLBuffer> embedding[NTE_BUFFER_COUNT]={nil};
    embedding[NTE_IDS]=o->ids;
    embedding[NTE_OUTPUT]=o->embedding_output;
    for (unsigned i=NTE_INVERSE;i<NTE_OUTPUT;++i) embedding[i]=o->embedding[i];
    int ok=0, started=0;
    @try {
        if (full_logits && !o->scatter_pipeline) {
            o->scatter_pipeline=pipeline(command.device,o->roots_library,@"native_target_head_scatter",256);
            if (!o->scatter_pipeline) return 0;
        }
        id<MTLComputeCommandEncoder> encoder=native_stage_encoder(command,@"embedding");
        if (!encoder) return 0;
        @try {
            ok=native_target_embedding_encode(encoder,o->embed_pipeline,ec,
                o->plan.code_words,o->plan.scales,o->plan.levels,embedding);
        } @finally { [encoder endEncoding]; }
        if (!ok) return 0;
        if (ready) {
            id<MTLCommandBuffer> continuation=nil;
            if (!native_model_checkpoint_encode_split(model,command,queue,
                o->embedding_output,rows,ready,user,&continuation)) return 0;
            command=continuation;
        } else if (!native_model_checkpoint_encode(model,command,o->embedding_output,rows)) return 0;
        started=1;
        if (!prefill) {
            ok=0;
            encoder=native_stage_encoder(command,@"head");
            if (encoder) {
                @try {
                    ok=native_target_head_encode_logits(encoder,o->rotate_pipeline,
                        hc.tiled==4?o->paired_pipeline:o->project_pipeline,
                        o->reduce_pipeline,hc,o->buckets,o->order,model_output,o->rotated,
                        o->logits,o->best,o->picks,o->scatter_pipeline,full_logits);
                    if (ok && acceptance)
                        ok=native_acceptance_encode(encoder,o->acceptance_pipeline,a.config,
                            o->ids,o->picks,a.eos,a.output);
                } @finally { [encoder endEncoding]; }
            }
        }
    } @catch (NSException *exception) {
        (void)exception;
        ok=0;
    }
    if (!ok) {
        if (started) native_model_checkpoint_finish(model,0);
        return 0;
    }
    o->pending_model=model;
    o->pending_command=command;
    o->pending_rows=rows;
    if (final_command) *final_command=command;
    return 1;
}

int native_target_checkpoint_encode_logits(native_target_checkpoint *owner,
    native_model_checkpoint *model, id<MTLCommandBuffer> command, uint32_t rows,
    const native_acceptance_config *acceptance, id<MTLBuffer> full_logits) {
    return encode_target(owner,model,command,rows,acceptance,full_logits,NO,nil,NULL,NULL,NULL);
}

int native_target_checkpoint_encode_prefill(native_target_checkpoint *owner,
    native_model_checkpoint *model, id<MTLCommandBuffer> command, uint32_t rows) {
    return encode_target(owner,model,command,rows,NULL,nil,YES,nil,NULL,NULL,NULL);
}

int native_target_checkpoint_encode_split(native_target_checkpoint *owner,
    native_model_checkpoint *model,id<MTLCommandBuffer> command,id<MTLCommandQueue> queue,
    uint32_t rows,const native_acceptance_config *acceptance,id<MTLBuffer> full_logits,int prefill,
    native_model_split_ready_fn ready,void *user,id<MTLCommandBuffer> __strong *final_command) {
    if (!final_command) return 0;
    *final_command=nil;
    if (!ready || !queue || (prefill && (acceptance || full_logits))) return 0;
    return encode_target(owner,model,command,rows,acceptance,full_logits,!!prefill,
        queue,ready,user,final_command);
}

int native_target_checkpoint_encode(native_target_checkpoint *owner,
    native_model_checkpoint *model, id<MTLCommandBuffer> command, uint32_t rows,
    const native_acceptance_config *acceptance) {
    return native_target_checkpoint_encode_logits(owner,model,command,rows,acceptance,nil);
}

int native_target_checkpoint_finish(native_target_checkpoint *owner, uint32_t accepted) {
    if (!owner) return 0;
    TargetCheckpoint *o=(__bridge TargetCheckpoint *)owner;
    if (!o->pending_model || accepted>o->pending_rows) return 0;
    int ok=native_model_checkpoint_finish(o->pending_model,accepted);
    if (ok || o->pending_command.status==MTLCommandBufferStatusError) {
        o->pending_model=NULL;
        o->pending_command=nil;
        o->pending_rows=0;
    }
    return ok;
}

int native_target_checkpoint_draft_embedding(native_target_checkpoint *owner,
    id<MTLCommandBuffer> command,uint32_t rows,id<MTLBuffer> output) {
    if (!owner || !command || !command.retainedReferences ||
        command.status!=MTLCommandBufferStatusNotEnqueued) return 0;
    TargetCheckpoint *o=(__bridge TargetCheckpoint *)owner;
    if (o->pending_model || !rows || rows>o->plan.embedding.tokens ||
        command.device!=o->ids.device || !output || output.device!=command.device ||
        output.hazardTrackingMode==MTLHazardTrackingModeUntracked) return 0;
    native_target_embedding_config ec=o->plan.embedding;
    ec.tokens=rows;
    id<MTLBuffer> embedding[NTE_BUFFER_COUNT]={nil};
    embedding[NTE_IDS]=o->ids;
    embedding[NTE_OUTPUT]=output;
    for (unsigned i=NTE_INVERSE;i<NTE_OUTPUT;++i) embedding[i]=o->embedding[i];
    id<MTLComputeCommandEncoder> encoder=native_stage_encoder(command,@"draft embedding");
    if (!encoder) return 0;
    int ok=native_target_embedding_encode(encoder,o->embed_pipeline,ec,
        o->plan.code_words,o->plan.scales,o->plan.levels,embedding);
    [encoder endEncoding];
    return ok;
}

int native_target_checkpoint_draft_head(native_target_checkpoint *owner,
    id<MTLCommandBuffer> command,uint32_t rows,id<MTLBuffer> hidden,id<MTLBuffer> logits) {
    if (!owner || !command || !command.retainedReferences ||
        command.status!=MTLCommandBufferStatusNotEnqueued) return 0;
    TargetCheckpoint *o=(__bridge TargetCheckpoint *)owner;
    if (o->pending_model || !rows || rows>o->plan.head.tokens ||
        command.device!=o->ids.device || !logits || !hidden ||
        hidden.device!=command.device ||
        hidden.hazardTrackingMode==MTLHazardTrackingModeUntracked) return 0;
    if (!o->scatter_pipeline)
        o->scatter_pipeline=pipeline(command.device,o->roots_library,@"native_target_head_scatter",256);
    if (!o->scatter_pipeline) return 0;
    native_target_head_config hc=o->plan.head;
    hc.tokens=rows;
    hc.cap=0;
    if (hc.tiled==4) hc.tiled=1;
    id<MTLComputeCommandEncoder> encoder=native_stage_encoder(command,@"draft head");
    if (!encoder) return 0;
    int ok=native_target_head_encode_logits(encoder,o->rotate_pipeline,o->project_pipeline,
        o->reduce_pipeline,hc,o->buckets,o->order,hidden,o->rotated,
        o->logits,o->best,o->picks,o->scatter_pipeline,logits);
    [encoder endEncoding];
    return ok;
}

int native_target_checkpoint_draft_pick(native_target_checkpoint *owner,
    id<MTLCommandBuffer> command,id<MTLBuffer> hidden,id<MTLBuffer> token) {
    if (!owner || !command || !command.retainedReferences ||
        command.status!=MTLCommandBufferStatusNotEnqueued) return 0;
    TargetCheckpoint *o=(__bridge TargetCheckpoint *)owner;
    if (o->pending_model || command.device!=o->ids.device || !hidden || !token ||
        hidden.device!=command.device || token.device!=command.device ||
        hidden.hazardTrackingMode==MTLHazardTrackingModeUntracked ||
        token.hazardTrackingMode==MTLHazardTrackingModeUntracked) return 0;
    native_target_head_config hc=o->plan.head;
    hc.tokens=1;
    hc.cap=0;
    if (hc.tiled==4) hc.tiled=1;
    id<MTLComputeCommandEncoder> encoder=native_stage_encoder(command,@"draft pick");
    if (!encoder) return 0;
    int ok=native_target_head_encode(encoder,o->rotate_pipeline,o->project_pipeline,
        o->reduce_pipeline,hc,o->buckets,o->order,hidden,o->rotated,
        o->logits,o->best,token);
    [encoder endEncoding];
    return ok;
}
