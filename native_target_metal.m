#import "native_stage_counters.h"
#import "native_target_metal.h"

static int tracked(id<MTLCommandBuffer> command, id<MTLBuffer> buffer) {
    return buffer && buffer.device==command.device &&
        buffer.hazardTrackingMode!=MTLHazardTrackingModeUntracked;
}

int native_target_metal_encode(const inference_cache *cache, size_t passes,
    const native_model_layer_schedule *flags, uint32_t rows,
    const native_target_metal_pipelines *p, const native_target_metal_bindings *b,
    const native_target_metal_workspace *w, const native_target_metal_acceptance *a,
    id<MTLCommandBuffer> command, id<MTLBuffer> ids, id<MTLBuffer> picks,
    native_kv_transaction *kv, native_conv_transaction (*conv)[NLC_COUNT],
    native_model_metal_pending *pending) {
    if (!cache || !cache->slot_count || !flags || !rows || rows>8 ||
        !p || !p->model || !b || !b->model || !w || !w->model ||
        !command || command.status!=MTLCommandBufferStatusNotEnqueued ||
        !command.retainedReferences || !kv || !conv || !pending || pending->command ||
        b->model->width!=2304 || b->head.hidden!=b->model->width ||
        b->embedding.vocabulary<b->head.vocabulary ||
        !b->head_buckets || !b->head.buckets || b->head.buckets>b->head.vocabulary)
        return 0;
    if (a && (!p->acceptance || !native_acceptance_config_valid(a->config) ||
        a->config.rows!=rows || a->config.vocab!=b->head.vocabulary ||
        a->config.position!=conv[0][0].committed.old)) return 0;

    id<MTLBuffer> live[]={ids,picks,w->embedding_output,w->model->output,
        w->head_rotated,w->head_logits,w->head_best,b->head_order,
        a?a->eos:nil,a?a->output:nil};
    unsigned count=a?10:8;
    for (unsigned i=0;i<count;++i) {
        if (!tracked(command,live[i])) return 0;
        for (unsigned j=0;j<i;++j) if (live[i]==live[j]) return 0;
    }
    id<MTLBuffer> embedding[NTE_BUFFER_COUNT]={nil};
    embedding[NTE_IDS]=ids;
    embedding[NTE_OUTPUT]=w->embedding_output;
    for (unsigned i=NTE_INVERSE;i<NTE_OUTPUT;++i) {
        embedding[i]=b->embedding_weights[i];
        if (!tracked(command,embedding[i])) return 0;
        for (unsigned j=0;j<count;++j) if (embedding[i]==live[j]) return 0;
    }
    for (uint32_t i=0;i<b->head.buckets;++i)
        for (unsigned j=0;j<NTH_BUCKET_BUFFER_COUNT;++j) {
            id<MTLBuffer> weight=b->head_buckets[i].buffers[j];
            if (!tracked(command,weight)) return 0;
            for (unsigned k=0;k<count;++k) if (weight==live[k]) return 0;
        }

    native_target_embedding_config ec=b->embedding;
    native_target_head_config hc=b->head;
    ec.tokens=hc.tokens=rows;
    int ok=0;
    @try {
        id<MTLComputeCommandEncoder> encoder=native_stage_encoder(command,@"embedding");
        if (!encoder) return 0;
        @try {
            ok=native_target_embedding_encode(encoder,p->embedding,ec,b->code_words,
                b->scales,b->levels,embedding);
        } @finally { [encoder endEncoding]; }
        if (!ok) return 0;
        ok=native_model_metal_encode(cache,passes,flags,rows,p->model,b->model,
            w->model,command,w->embedding_output,kv,conv,pending);
        if (!ok) {
            if (pending->command) native_model_metal_finish(pending,0);
            return 0;
        }
        ok=0;
        encoder=native_stage_encoder(command,@"head");
        if (encoder) {
            @try {
                ok=native_target_head_encode(encoder,p->head_rotate,p->head_project,
                    p->head_reduce,hc,b->head_buckets,b->head_order,w->model->output,
                    w->head_rotated,w->head_logits,w->head_best,picks);
                if (ok && a)
                    ok=native_acceptance_encode(encoder,p->acceptance,a->config,ids,
                        picks,a->eos,a->output);
            } @finally { [encoder endEncoding]; }
        }
    } @catch (NSException *exception) {
        (void)exception;
        ok=0;
    }
    if (!ok && pending->command) native_model_metal_finish(pending,0);
    return ok;
}
