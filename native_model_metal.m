#import "native_stage_counters.h"
#import "native_model_metal.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    const native_model_metal_pipelines *p;
    const native_model_metal_bindings *b;
    const native_model_metal_workspace *w;
    native_model_metal_pending *pending;
    size_t stride, offset;
    uint32_t rows, previous_count;
    const native_model_event *event;
    BOOL consolidate, carry_hidden, recurrent_seen;
    id<MTLBuffer> __unsafe_unretained carried;
    id<MTLComputeCommandEncoder> encoder;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> command_owner;
    native_model_split_ready_fn ready;
    void *ready_user;
} model_span;

static void end_arithmetic(model_span *s) {
    native_stage_end_ordered(s->pending->command,s->encoder);
    s->encoder=nil;
}

static native_decoder_view view(id<MTLBuffer> buffer, size_t offset) {
    return (native_decoder_view){buffer,offset};
}

static int arithmetic(model_span *s, native_decoder_op op, native_decoder_config c,
    const native_decoder_view v[ND_BUFFER_COUNT]) {
    id<MTLCommandBuffer> command=s->pending->command;
    size_t bytes[ND_BUFFER_COUNT];
    if (!native_decoder_sizes(op,c,bytes)) return 0;
    for (unsigned i=0;i<ND_BUFFER_COUNT;++i) {
        if (!bytes[i]) continue;
        if (!v[i].buffer || v[i].buffer.device!=command.device ||
            v[i].buffer.hazardTrackingMode==MTLHazardTrackingModeUntracked) return 0;
    }
    NSString *stages[]={@"copy",@"add",@"rms",@"depth",@"message"};
    int ok=0;
    @try {
        if (!s->encoder) s->encoder=native_stage_encoder(command,stages[op]);
        // native_decoder_encode ends every dispatch with a buffer barrier,
        // including the last dispatch of an operation.
        id<MTLComputePipelineState> const *pipelines=s->p->arithmetic[op];
        if (op==ND_DEPTH && native_decoder_depth_fused_shape(c) &&
            pipelines[3] && pipelines[3].threadExecutionWidth==32 &&
            pipelines[3].maxTotalThreadsPerThreadgroup>=256)
            pipelines+=3;
        if (s->encoder) ok=native_decoder_encode(s->encoder,op,c,pipelines,v);
    }
    @catch (NSException *exception) { (void)exception; }
    @finally { if (!s->consolidate || !ok) end_arithmetic(s); }
    return ok;
}

static native_decoder_config config(model_span *s) {
    return (native_decoder_config){.rows=s->rows,.width=s->b->width,
        .span_rows=s->pending->rows,.eps=s->b->eps};
}

static int copy(model_span *s, native_decoder_view input, native_decoder_view output) {
    native_decoder_view v[ND_BUFFER_COUNT]={input,output};
    return arithmetic(s,ND_COPY,config(s),v);
}

static int trace_visit_root(model_span *s, unsigned root, id<MTLBuffer> input) {
    return !s->w->visit_trace || copy(s,view(input,0),
        view(s->w->visit_trace,(3*s->event->visit+root)*s->stride+s->offset));
}

/* Visit outputs are compact, and remain live until the next visit consumes
 * them. Materialize the state-major row only when changing spans. */
static int flush_hidden(model_span *s) {
    if (!s->carried) return 1;
    if (!copy(s,view(s->carried,0),view(s->w->hidden,s->offset))) return 0;
    s->carried=nil;
    return 1;
}

static int depth(model_span *s, native_decoder_view blocks, uint32_t count,
    native_decoder_view partial, id<MTLBuffer> query, uint32_t queries,
    id<MTLBuffer> output) {
    native_decoder_config c=config(s);
    c.blocks=count; c.queries=queries;
    native_decoder_view v[ND_BUFFER_COUNT]={count?blocks:view(nil,0),partial,
        view(query,0),view(s->w->scores,0),view(output,0)};
    return arithmetic(s,ND_DEPTH,c,v);
}

static int norm(model_span *s, native_decoder_view input, id<MTLBuffer> weight,
    native_decoder_view output) {
    native_decoder_config c=config(s); c.weighted=1;
    native_decoder_view v[ND_BUFFER_COUNT]={input,view(weight,0),output};
    return arithmetic(s,ND_RMS,c,v);
}

static int gate_norm(model_span *s, native_decoder_view input, unsigned index,
    native_decoder_view output) {
    const native_model_metal_layer *layer=&s->b->layers[s->event->layer];
    if (s->event->has_messages) {
        native_model_metal_gate g=layer->gates[index];
        native_decoder_config c=config(s); c.rank=g.rank;
        if ([s->p->arithmetic[ND_MESSAGE][0].label isEqualToString:@"native_decoder_message_half_cat"]) {
            c.weighted=1;
            native_decoder_view v[ND_BUFFER_COUNT]={input,view(s->w->messages,index*s->stride),
                view(g.down,0),view(g.forget,0),view(layer->norms[index],0),view(s->w->cat,0),
                view(s->w->down,0),output};
            return arithmetic(s,ND_MESSAGE,c,v);
        }
        native_decoder_view v[ND_BUFFER_COUNT]={input,view(s->w->messages,index*s->stride),
            view(g.down,0),view(g.forget,0),view(g.message,0),view(s->w->cat,0),
            view(s->w->down,0),view(s->w->gated,0)};
        if (!arithmetic(s,ND_MESSAGE,c,v)) return 0;
        input=view(s->w->gated,0);
    }
    return norm(s,input,layer->norms[index],output);
}

static int mlp_input(void *user, id<MTLCommandBuffer> command, uint32_t tokens,
    id<MTLBuffer> residual, id<MTLBuffer> normalized) {
    model_span *s=user;
    const native_model_event *e=s->event;
    int ok=command==s->pending->command && tokens==s->rows &&
        depth(s,view(s->w->blocks,s->offset),(uint32_t)e->block_count+e->flags.is_block_boundary,
            view(residual,0),s->b->layers[e->layer].mlp_query,1,s->w->depth_raw) &&
        gate_norm(s,view(s->w->depth_raw,0),3,view(normalized,0)) &&
        trace_visit_root(s,0,residual) && trace_visit_root(s,1,normalized);
    // Release the arithmetic stage before MoE.
    end_arithmetic(s);
    return ok;
}

static int encode_span(void *user,const native_model_event *e,size_t first,size_t rows) {
    model_span *s=user;
    size_t offset=first*s->b->width*sizeof(float);
    if ((s->offset!=offset || s->rows!=rows) && !flush_hidden(s)) return 0;
    if ([native_stage_state(s->pending->command)[@"regions"] boolValue]) {
        NSString *region;
        if (s->pending->rows==1) region=@"serial";
        else if (rows<s->pending->rows) {
            s->recurrent_seen=YES;
            region=first==0?@"recurrent_row0":@"skip";
        } else region=s->recurrent_seen?@"suffix":@"prefix";
        native_stage_region(s->pending->command,region);
    }
    s->event=e; s->rows=(uint32_t)rows;
    s->offset=offset;
    const native_model_metal_workspace *w=s->w;
    native_decoder_view hidden=s->carried?view(s->carried,0):view(w->hidden,s->offset);
    native_decoder_view blocks=view(w->blocks,s->offset);
    if (w->dflash_taps && e->kind==NATIVE_MODEL_LAYER) {
        const size_t visits[]={5,23,41};
        for (unsigned i=0;i<3;++i)
            if (e->visit==visits[i] && !copy(s,hidden,
                view(w->dflash_taps,i*s->stride+s->offset))) return 0;
    }
    switch (e->kind) {
    case NATIVE_MODEL_SAVE_LOOP:
        return copy(s,hidden,view(w->saved,s->offset));
    case NATIVE_MODEL_RESTORE_LOOP:
        s->previous_count=(uint32_t)e->previous_block_count;
        if (!copy(s,hidden,view(w->previous,s->offset))) return 0;
        for (size_t i=0;i<e->previous_block_count;++i)
            if (!copy(s,view(w->blocks,(e->previous_block_start+i)*s->stride+s->offset),
                        view(w->previous_blocks,i*s->stride+s->offset))) return 0;
        /* Prefix blocks are immutable: visits only append after saved count. */
        s->carried=nil;
        return copy(s,view(w->saved,s->offset),view(w->hidden,s->offset));
    case NATIVE_MODEL_FINAL:
        return depth(s,blocks,(uint32_t)e->block_count,hidden,s->b->final_query,1,w->depth_raw) &&
            norm(s,view(w->depth_raw,0),s->b->final_norm,view(w->output,s->offset)) &&
            (!w->dflash_taps || copy(s,view(w->output,s->offset),
                view(w->dflash_taps,3*s->stride+s->offset)));
    case NATIVE_MODEL_LAYER: {
        const native_model_metal_layer *layer=&s->b->layers[e->layer];
        if (e->has_messages && (e->message_query>=s->b->message_query_count ||
            !s->b->message_queries || !depth(s,view(w->previous_blocks,s->offset),
                s->previous_count,view(w->previous,s->offset),
                s->b->message_queries[e->message_query],4,w->messages))) return 0;
        unsigned queries=e->flags.is_sliding?1:3;
        if (layer->attention_query && !depth(s,blocks,(uint32_t)e->block_count,hidden,
            layer->attention_query,queries,w->depth_raw)) return 0;
        for (unsigned i=0;i<3;++i) {
            native_decoder_view input=layer->attention_query?
                view(w->depth_raw,(queries==1?0:i)*s->stride):hidden;
            if (!gate_norm(s,input,i,view(w->qkv[i],0))) return 0;
        }
        if (e->flags.is_block_boundary && !copy(s,hidden,
            view(w->blocks,e->block_count*s->stride+s->offset))) return 0;
        id<MTLBuffer> residual=nil;
        if (!e->flags.is_block_boundary) {
            if (s->carry_hidden && !hidden.offset) residual=hidden.buffer;
            else {
                if (!copy(s,hidden,view(w->residual,0))) return 0;
                residual=w->residual;
            }
        }
        const native_layer_metal_bindings *visit=&s->b->visits[e->mapping.conv_slot];
        native_kv_transaction *kv=&s->pending->kv[e->mapping.kv_slot];
        native_conv_transaction *conv=s->pending->conv[e->mapping.conv_slot];
        if (kv->staged!=first) return 0;
        for (unsigned i=0;i<NLC_COUNT;++i) if (conv[i].staged!=first) return 0;
        // Release the arithmetic stage before attention.
        end_arithmetic(s);
        if (s->ready && visit->ssd && visit->prepared_q_capture) {
            __attribute__((objc_precise_lifetime)) id<MTLCommandBuffer> source=s->command_owner;
            native_layer_metal_split ticket={0};
            if (!native_decoder_layer_prepare_split(&ticket,&s->p->layer,visit,
                s->pending->command,kv,conv,s->rows,e->mapping.kv_commit,
                w->qkv[0],w->qkv[1],w->qkv[2],residual)) return 0;
            [s->command_owner commit];
            [s->command_owner waitUntilCompleted];
            if (s->command_owner.status!=MTLCommandBufferStatusCompleted ||
                !s->ready(s->ready_user,e,first,s->rows,visit)) return 0;
            id<MTLCommandBuffer> next=[s->queue commandBuffer];
            if (!next) return 0;
            // MLP arithmetic and all later visits must see the continuation.
            s->command_owner=next;
            s->pending->command=next;
            if (!native_decoder_layer_resume_split(&ticket,next,mlp_input,s)) return 0;
        } else if (!native_decoder_layer_encode(&s->p->layer,visit,s->pending->command,kv,conv,
                s->rows,e->mapping.kv_commit,w->qkv[0],w->qkv[1],w->qkv[2],
                residual,mlp_input,s)) return 0;
        if (visit->prepared_q_archive) {
            native_decoder_config capture=config(s);
            capture.width=visit->prep.heads*visit->prep.dim;
            native_decoder_view buffers[ND_BUFFER_COUNT]={
                view(visit->prepared_q_capture,0),
                view(visit->prepared_q_archive,first*capture.width*sizeof(float))};
            if (!arithmetic(s,ND_COPY,capture,buffers)) return 0;
        }
        id<MTLBuffer> output=visit->conv[NLC_MOE][NC_OUTPUT];
        if (!trace_visit_root(s,2,output)) return 0;
        if (s->carry_hidden) {
            s->carried=output;
            return 1;
        }
        return copy(s,view(output,0),hidden);
    }
    }
    return 0;
}

static int reserve(void *user,const native_model_event *e) {
    native_model_metal_pending *p=user;
    if (e->kind!=NATIVE_MODEL_LAYER) return 1;
    native_kv_transaction *kv=&p->kv[e->mapping.kv_slot];
    native_conv_transaction *conv=p->conv[e->mapping.conv_slot];
    if (!kv->active && !native_kv_group_begin(kv,1,p->rows)) return 0;
    if (!native_conv_group_begin(conv,NLC_COUNT,p->rows)) return 0;
    return conv[0].committed.old==kv->committed.position0 &&
        kv->committed.position0==p->conv[0][0].committed.old;
}

static void cancel(native_model_metal_pending *p) {
    for (size_t i=0;i<p->slots;++i) {
        if (p->kv[i].active) native_kv_finish(&p->kv[i],0);
        if (p->conv[i][0].active) native_conv_group_finish(p->conv[i],NLC_COUNT,0);
    }
    *p=(native_model_metal_pending){0};
}

static int encode_model(const inference_cache *cache,size_t passes,
    const native_model_layer_schedule *flags,uint32_t rows,
    const native_model_metal_pipelines *pipelines,const native_model_metal_bindings *bindings,
    const native_model_metal_workspace *workspace,id<MTLCommandBuffer> command,
    id<MTLBuffer> initial,native_kv_transaction *kv,native_conv_transaction (*conv)[NLC_COUNT],
    native_model_metal_pending *pending, id<MTLCommandQueue> queue,
    native_model_split_ready_fn ready, void *ready_user,
    id<MTLCommandBuffer> __strong *final_command) {
    if (!cache || !cache->slot_count || cache->layers>UINT32_MAX || !flags || !rows || rows>8 ||
        !pipelines || !bindings || bindings->width!=2304 || !isfinite(bindings->eps) || bindings->eps<=0 ||
        !bindings->layers || !bindings->visits || !workspace || !initial || !command ||
        (workspace->dflash_taps && cache->slot_count!=48) ||
        (workspace->visit_trace &&
            (cache->slot_count>SIZE_MAX/(3*rows*2304*sizeof(float)) ||
             workspace->visit_trace.length<cache->slot_count*3*rows*2304*sizeof(float))) ||
        command.status!=MTLCommandBufferStatusNotEnqueued || !command.retainedReferences ||
        !kv || !conv || !pending || pending->command ||
        (ready && (!queue || queue.device!=command.device || !final_command ||
            native_stage_state(command) || native_shared_encoder(command)))) return 0;
    for (size_t i=0;i<cache->slot_count;++i) {
        if (kv[i].active) return 0;
        for (unsigned j=0;j<NLC_COUNT;++j) if (conv[i][j].active) return 0;
    }
    *pending=(native_model_metal_pending){kv,conv,cache->slot_count,rows,command};
    const char *consolidate=getenv("NATIVE_METAL_CONSOLIDATE_DECODER");
    const char *carry=getenv("NATIVE_METAL_CARRY_HIDDEN");
    const char *rowwise=getenv("NATIVE_METAL_ROWWISE_VERIFY");
    model_span s={.p=pipelines,.b=bindings,.w=workspace,.pending=pending,
        .stride=(size_t)rows*bindings->width*sizeof(float),.rows=rows,
        .carry_hidden=carry && !strcmp(carry,"1"),
        .consolidate=consolidate && !strcmp(consolidate,"1") && !native_stage_state(command),
        .queue=queue,.command_owner=command,.ready=ready,.ready_user=ready_user};
    int ok=0;
    BOOL shared=NO;
    @try {
        shared=!ready && native_shared_begin(command);
        if (shared) s.consolidate=YES;
        ok=native_model_traverse(cache,passes,flags,reserve,pending) &&
            copy(&s,view(initial,0),view(workspace->hidden,0)) &&
            ((rowwise && !strcmp(rowwise,"1"))?
                native_metal_schedule_rowwise(cache,passes,flags,rows,encode_span,&s):
                native_metal_schedule(cache,passes,flags,rows,encode_span,&s)) &&
            flush_hidden(&s);
    } @catch (NSException *exception) {
        (void)exception;
        ok=0;
    } @finally {
        @try { end_arithmetic(&s); }
        @finally { if (shared) native_shared_finish(command); }
        native_stage_region(command,nil);
    }
    if (!ok) {
        // The split executor is the sole submitter. Drain before rollback/reuse,
        // including exceptions after commit but before the ordinary wait.
        if (ready && s.command_owner.status>=MTLCommandBufferStatusCommitted &&
            s.command_owner.status<MTLCommandBufferStatusCompleted)
            [s.command_owner waitUntilCompleted];
        cancel(pending); return 0;
    }
    for (size_t i=0;i<pending->slots;++i) {
        if (kv[i].active && kv[i].staged!=rows) { cancel(pending); return 0; }
        for (unsigned j=0;j<NLC_COUNT;++j)
            if (!conv[i][j].active || conv[i][j].staged!=rows) { cancel(pending); return 0; }
    }
    if (final_command) *final_command=s.command_owner;
    return 1;
}

int native_model_metal_encode(const inference_cache *cache,size_t passes,
    const native_model_layer_schedule *flags,uint32_t rows,
    const native_model_metal_pipelines *pipelines,const native_model_metal_bindings *bindings,
    const native_model_metal_workspace *workspace,id<MTLCommandBuffer> command,
    id<MTLBuffer> initial,native_kv_transaction *kv,native_conv_transaction (*conv)[NLC_COUNT],
    native_model_metal_pending *pending) {
    return encode_model(cache,passes,flags,rows,pipelines,bindings,workspace,command,
        initial,kv,conv,pending,nil,NULL,NULL,NULL);
}

int native_model_metal_encode_split(const inference_cache *cache,size_t passes,
    const native_model_layer_schedule *flags,uint32_t rows,
    const native_model_metal_pipelines *pipelines,const native_model_metal_bindings *bindings,
    const native_model_metal_workspace *workspace,id<MTLCommandBuffer> command,
    id<MTLCommandQueue> queue,id<MTLBuffer> initial,native_kv_transaction *kv,
    native_conv_transaction (*conv)[NLC_COUNT],native_model_metal_pending *pending,
    native_model_split_ready_fn ready,void *user,id<MTLCommandBuffer> __strong *final_command) {
    if (!final_command) return 0;
    *final_command=nil;
    if (!ready) return 0;
    return encode_model(cache,passes,flags,rows,pipelines,bindings,workspace,command,
        initial,kv,conv,pending,queue,ready,user,final_command);
}

int native_model_metal_finish(native_model_metal_pending *p,uint32_t accepted) {
    if (!p || !p->command || accepted>p->rows) return 0;
    MTLCommandBufferStatus status=p->command.status;
    if (status==MTLCommandBufferStatusError) { cancel(p); return 0; }
    if (status==MTLCommandBufferStatusNotEnqueued && !accepted) { cancel(p); return 1; }
    if (status!=MTLCommandBufferStatusCompleted) return 0;
    for (size_t i=0;i<p->slots;++i) {
        if (p->kv[i].active) native_kv_finish(&p->kv[i],accepted);
        native_conv_group_finish(p->conv[i],NLC_COUNT,accepted);
    }
    *p=(native_model_metal_pending){0};
    return 1;
}
