#import "native_stage_counters.h"
#import "native_decoder_layer_metal.h"
#include <stdlib.h>

static int aligned_attention(void) {
    const char *value=getenv("NATIVE_METAL_ALIGN_ATTENTION");
    return value && !strcmp(value,"1");
}

static int serial_attention_span(uint32_t tokens) {
    const char *value=getenv("NATIVE_METAL_ALIGN_ATTENTION_SERIAL");
    return tokens>1 && value && !strcmp(value,"1") && !aligned_attention();
}

static int usable(id<MTLCommandBuffer> command, id<MTLBuffer> buffer) {
    return !buffer || (buffer.device==command.device &&
        buffer.hazardTrackingMode!=MTLHazardTrackingModeUntracked);
}

static int project(const native_layer_metal_pipelines *p,
    const native_layer_metal_bindings *b, id<MTLComputeCommandEncoder> e,
    unsigned slot, uint32_t tokens, id<MTLBuffer> input) {
    native_dense_projection_config c=b->projection[slot];
    c.tokens=tokens;
    id<MTLBuffer> buffers[NDP_BUFFER_COUNT];
    for (unsigned i=0;i<NDP_BUFFER_COUNT;++i) buffers[i]=b->dense[slot][i];
    buffers[NDP_INPUT]=input;
    /* Use the identical rotation, lane assignment and reduction for every
     * width, including the scalar reference, without giving up weight reuse. */
    if (aligned_attention() && p->project_reuse4 && native_dense_projection_window_supported(c))
        return native_dense_projection_encode_reuse4(e,p->rotate,p->project_reuse4,c,buffers);
    if (slot==NLP_OUT && serial_attention_span(tokens) &&
        c.n==3072 && p->rotate3072 && p->project_o_pair)
        return native_dense_projection_encode_o_pair(e,p->rotate,p->rotate3072,p->project_o_pair,c,buffers);
    if (slot==NLP_OUT && (tokens==1 || serial_attention_span(tokens)) &&
        c.n==3072 && p->rotate3072 && p->project_o)
        return native_dense_projection_encode_o(e,p->rotate,p->rotate3072,p->project_o,c,buffers);
    if (tokens>=2 && tokens<=8 && p->project_reuse4 && native_dense_projection_window_supported(c))
        return native_dense_projection_encode_reuse4(e,p->rotate,p->project_reuse4,c,buffers);
    if ((tokens==1 || c.word_interleaved) && p->project_window && native_dense_projection_window_supported(c))
        return native_dense_projection_encode_window(e,p->rotate,p->project_window,c,buffers);
    return native_dense_projection_encode(e,p->rotate,p->project,c,buffers);
}

static int project_attention(const native_layer_metal_pipelines *p,
    const native_layer_metal_bindings *b, id<MTLComputeCommandEncoder> e,
    uint32_t tokens, id<MTLBuffer> const inputs[NLP_OUT]) {
    if ((tokens==1 || serial_attention_span(tokens)) &&
        !(aligned_attention() && p->project_reuse4) &&
        p->attention_rotate && p->attention_project && p->paley72) {
        native_dense_projection_config configs[NLP_OUT];
        id<MTLBuffer> buffers[NLP_OUT][NDP_BUFFER_COUNT];
        for (unsigned i=0;i<NLP_OUT;++i) {
            configs[i]=b->projection[i];
            configs[i].tokens=tokens;
            for (unsigned j=0;j<NDP_BUFFER_COUNT;++j) buffers[i][j]=b->dense[i][j];
            buffers[i][NDP_INPUT]=inputs[i];
        }
        return native_dense_attention_encode(e,p->rotate,p->attention_rotate,p->attention_project,
            p->paley72,configs,buffers);
    }
    for (unsigned i=0;i<NLP_OUT;++i)
        if (!project(p,b,e,i,tokens,inputs[i])) return 0;
    return 1;
}

static int convolve(const native_layer_metal_pipelines *p,
    const native_layer_metal_bindings *b, id<MTLComputeCommandEncoder> e,
    unsigned slot, native_conv_config c, id<MTLBuffer> input,
    id<MTLBuffer> dynamic, id<MTLBuffer> residual) {
    id<MTLBuffer> buffers[NC_BUFFER_COUNT];
    for (unsigned i=0;i<NC_BUFFER_COUNT;++i) buffers[i]=b->conv[slot][i];
    buffers[NC_INPUT]=input;
    buffers[NC_DYN_INPUT]=dynamic;
    buffers[NC_RESIDUAL]=residual;
    if (p->dynamic_simd && c.heads)
        return native_conv_encode_with_simd(e,p->convolution,p->dynamic_simd,p->conv_append,c,1,
            p->dynamic_simd_mode ? p->dynamic_simd_mode : 1,buffers);
    return native_conv_encode(e,p->convolution,p->dynamic,p->conv_append,c,1,buffers);
}

static int encode_layer(const native_layer_metal_pipelines *p,
    const native_layer_metal_bindings *b, id<MTLCommandBuffer> command,
    native_kv_transaction *kv, native_conv_transaction conv[NLC_COUNT],
    uint32_t tokens, int kv_commit, id<MTLBuffer> q, id<MTLBuffer> k,
    id<MTLBuffer> v, id<MTLBuffer> hidden, native_layer_mlp_input_fn mlp_input,
    void *user, int prepare_only, int resume) {
    if (!p || !b || !command || command.status!=MTLCommandBufferStatusNotEnqueued ||
        !command.retainedReferences || !kv || !conv || (!prepare_only && !mlp_input) || !b->moe ||
        !b->workspace || !tokens || tokens>8) return 0;
    native_kv_transaction next_kv=*kv;
    native_conv_transaction next_conv[NLC_COUNT];
    for (unsigned i=0;i<NLC_COUNT;++i) next_conv[i]=conv[i];
    native_kv_config kc;
    native_conv_config cc[NLC_COUNT];
    if (!native_layer_stage(&next_kv,next_conv,tokens,kv_commit,&kc,cc)) return 0;
    kc.align_rows=aligned_attention() || serial_attention_span(tokens);
    native_kv_tiers tiers=b->tiers;
    if (tiers.recent && !native_kv_tiers_visit(&tiers,kc,kv->committed.old)) return 0;
    native_attention_prep_config ac=b->prep;
    ac.tokens=tokens;
    ac.position0=kc.position0;
    size_t sizes[NAP_BUFFER_COUNT];
    if (ac.hidden!=2304 || ac.heads!=kc.heads || ac.kv_heads!=kc.kv_heads ||
        ac.dim!=kc.dim || ac.rel_dim!=kc.rel_dim || !native_attention_prep_sizes(ac,sizes)) return 0;
    uint32_t qw=ac.heads*ac.dim, kw=ac.kv_heads*ac.dim;
    uint32_t widths[NLP_COUNT]={qw,kw,kw,ac.heads*ac.rel_dim,qw,ac.hidden};
    for (unsigned i=0;i<NLP_COUNT;++i)
        if (b->projection[i].n!=(i==NLP_OUT?qw:ac.hidden) ||
            b->projection[i].m!=widths[i]) return 0;
    for (unsigned i=0;i<NLC_COUNT;++i) {
        if (cc[i].channels!=(i<=NLC_V?kw:ac.hidden) ||
            (cc[i].heads && (i>NLC_V || cc[i].heads!=ac.kv_heads || cc[i].hidden!=ac.hidden))) return 0;
    }
    if (cc[NLC_K].residual || cc[NLC_V].residual ||
        cc[NLC_ATTENTION].residual!=!!hidden || !cc[NLC_MOE].residual) return 0;
    if (!q || !k || !v || !b->gated || !b->moe_input || !b->moe_raw ||
        !usable(command,q) || !usable(command,k) || !usable(command,v) ||
        !usable(command,hidden) || !usable(command,b->gated) ||
        !usable(command,b->moe_input) || !usable(command,b->moe_raw) ||
        !usable(command,p->paley72)) return 0;
    for (unsigned i=0;i<NLP_COUNT;++i)
        for (unsigned j=0;j<NDP_BUFFER_COUNT;++j)
            if (!usable(command,b->dense[i][j])) return 0;
    for (unsigned i=0;i<NLC_COUNT;++i)
        for (unsigned j=0;j<NC_BUFFER_COUNT;++j)
            if (!usable(command,b->conv[i][j])) return 0;
    for (unsigned i=0;i<NAP_BUFFER_COUNT;++i)
        if (!usable(command,b->attention[i])) return 0;
    if (b->prepared_q_capture &&
        (!usable(command,b->prepared_q_capture) ||
         b->prepared_q_capture.storageMode!=MTLStorageModeShared ||
         b->prepared_q_capture.length<sizes[NAP_OUT_Q] ||
         b->prepared_q_capture==b->attention[NAP_OUT_Q])) return 0;
    for (unsigned i=0;i<9;++i)
        if (!usable(command,b->kv[i])) return 0;
    if (!usable(command,b->kv_partial) || !usable(command,b->cold[0]) || !usable(command,b->cold[1])) return 0;
    id<MTLComputeCommandEncoder> e=native_stage_encoder(command,
        resume?@"kv_attention":@"attention_input_projection");
    if (!e) return 0;
    id<MTLBuffer> inputs[NLP_OUT]={q,k,v,q,q};
    int ok=1;
    @try {
        id<MTLBuffer> a[NAP_BUFFER_COUNT];
        for (unsigned i=0;i<NAP_BUFFER_COUNT;++i) a[i]=b->attention[i];
        a[NAP_Q]=b->dense[NLP_Q][NDP_OUTPUT];
        a[NAP_K]=b->conv[NLC_K][NC_OUTPUT];
        a[NAP_V]=b->conv[NLC_V][NC_OUTPUT];
        a[NAP_REL]=b->dense[NLP_REL][NDP_OUTPUT];
        a[NAP_INPUT]=q;
        if (b->prepared_q_capture) a[NAP_OUT_Q]=b->prepared_q_capture;
        if (!resume) {
            ok=project_attention(p,b,e,tokens,inputs);
            if (ok) ok=native_stage_next(command,&e,@"attention_kv_convolution");
            if (ok) ok=convolve(p,b,e,NLC_K,cc[NLC_K],b->dense[NLP_K][NDP_OUTPUT],k,nil);
            if (ok) ok=convolve(p,b,e,NLC_V,cc[NLC_V],b->dense[NLP_V][NDP_OUTPUT],v,nil);
            if (ok) ok=native_stage_next(command,&e,@"attention_preparation");
            if (ok) ok=native_attention_prep_encode(e,p->prep,ac,a);
        }
        if (prepare_only) return ok;
        id<MTLBuffer> kb[9];
        for (unsigned i=0;i<9;++i) kb[i]=b->kv[i];
        kb[0]=a[NAP_OUT_Q]; kb[3]=a[NAP_OUT_K]; kb[4]=a[NAP_OUT_V];
        kb[5]=a[NAP_OUT_SINK]; kb[6]=a[NAP_OUT_REL];
        if (ok) ok=native_stage_next(command,&e,@"kv_attention");
        if (ok && b->ssd) {
            native_ssd_attention_ring_config sc={{b->ssd->history,kc.align_rows},
                b->ssd->ring_capacity,b->ssd->ring_count+kv->staged,b->ssd->ring_start};
            sc.tail.history.tokens=tokens;
            sc.tail.history.position0=kc.position0;
            id<MTLBuffer> sb[12]={kb[0],b->ssd->pages,b->ssd->descriptors,b->ssd->selection,
                kb[5],kb[6],kb[7],kb[8],kb[3],kb[4],kb[1],kb[2]};
            if (b->ssd->streamed_attention_ready)
                ok=resume;
            else if (p->ssd_ordered_partial)
                ok=native_ssd_attention_ring_ordered_encode(e,p->ssd_ordered_compact,
                    p->ssd_ordered_partial,p->kv_reduce,p->ssd_ordered_grouped,sc,sb,b->kv_partial);
            else ok=native_ssd_attention_ring_encode(e,p->ssd_attention,sc,sb);
            if (ok && kv_commit) {
                // The selected committed suffix and all earlier staged writers
                // occupy a protected ring prefix. Never append non-writer visits.
                native_kv_config ring=kc;
                ring.capacity=b->ssd->ring_capacity;
                ring.origin=sc.ring_start;
                ring.old=sc.ring_count;
                size_t bytes[9];
                ok=native_kv_sizes(&ring,1,bytes) && p->kv_append;
                if (ok) {
                    [e setComputePipelineState:p->kv_append];
                    for (unsigned i=1;i<=4;++i) [e setBuffer:kb[i] offset:0 atIndex:i];
                    [e setBytes:&ring length:sizeof(ring) atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(ring.kv_heads,tokens,1)
                        threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    native_buffer_barrier(e,kb,9);
                }
            }
        } else if (ok && tiers.recent)
            ok=native_kv_encode_tiered_ordered(e,p->kv_tiered_attention,p->kv_tiered_append,
                p->kv_tiered_partial,p->kv_reduce,kc,tiers,kv_commit,kb,b->cold,b->kv_partial);
        else if (ok && p->kv_compact)
            ok=native_kv_encode_ordered(e,p->kv_compact,p->kv_partial,p->kv_reduce,p->kv_append,kc,kv_commit,kb,b->kv_partial);
        else if (ok) ok=native_kv_encode(e,p->kv_attention,p->kv_append,kc,kv_commit,kb);
        if (ok) ok=native_stage_next(command,&e,@"attention_gate");
        if (ok) ok=native_attention_gate_encode(e,p->gate,tokens*qw,kb[8],b->dense[NLP_GATE][NDP_OUTPUT],b->gated);
        if (ok) ok=native_stage_next(command,&e,@"attention_output_projection");
        if (ok) ok=project(p,b,e,NLP_OUT,tokens,b->gated);
        if (ok) ok=native_stage_next(command,&e,@"attention_convolution");
        if (ok) ok=convolve(p,b,e,NLC_ATTENTION,cc[NLC_ATTENTION],b->dense[NLP_OUT][NDP_OUTPUT],nil,hidden);
    } @catch (NSException *exception) {
        (void)exception;
        ok=0;
    } @finally {
        native_stage_end_ordered(command,e);
    }
    id<MTLBuffer> residual=b->conv[NLC_ATTENTION][NC_OUTPUT];
    if (!ok || !mlp_input(user,command,tokens,residual,b->moe_input)) return 0;
    if (p->moe_reduce_conv_t1 && tokens==1 && !cc[NLC_MOE].heads) {
        const id<MTLBuffer> *buffers=b->conv[NLC_MOE];
        ok=packed_moe_region_encode_conv_t1(b->moe,b->workspace,(__bridge void *)command,
            (__bridge void *)b->moe_input,tokens,b->gate_cap,b->up_cap,b->paired,cc[NLC_MOE],
            (__bridge void *)buffers[NC_HISTORY],(__bridge void *)buffers[NC_WEIGHT],
            (__bridge void *)residual,(__bridge void *)buffers[NC_OUTPUT]);
    } else {
        if (!packed_moe_region_encode(b->moe,b->workspace,(__bridge void *)command,
                (__bridge void *)b->moe_input,(__bridge void *)b->moe_raw,tokens,b->gate_cap,b->up_cap,b->paired)) return 0;
        e=native_stage_encoder(command,@"moe_convolution");
        if (!e) return 0;
        @try {
            ok=convolve(p,b,e,NLC_MOE,cc[NLC_MOE],b->moe_raw,nil,residual);
        } @catch (NSException *exception) {
            (void)exception;
            ok=0;
        } @finally {
            native_stage_end_ordered(command,e);
        }
    }
    if (!ok) return 0;
    *kv=next_kv;
    for (unsigned i=0;i<NLC_COUNT;++i) conv[i]=next_conv[i];
    return 1;
}

int native_decoder_layer_encode(const native_layer_metal_pipelines *p,
    const native_layer_metal_bindings *b, id<MTLCommandBuffer> command,
    native_kv_transaction *kv, native_conv_transaction conv[NLC_COUNT],
    uint32_t tokens, int kv_commit, id<MTLBuffer> q, id<MTLBuffer> k,
    id<MTLBuffer> v, id<MTLBuffer> hidden, native_layer_mlp_input_fn mlp_input,
    void *user) {
    return encode_layer(p,b,command,kv,conv,tokens,kv_commit,q,k,v,hidden,mlp_input,user,0,0);
}

int native_decoder_layer_prepare_split(native_layer_metal_split *ticket,
    const native_layer_metal_pipelines *p, const native_layer_metal_bindings *b,
    id<MTLCommandBuffer> source, native_kv_transaction *kv,
    native_conv_transaction conv[NLC_COUNT], uint32_t tokens, int kv_commit,
    id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> hidden) {
    if (!ticket || ticket->active || !b || !b->prepared_q_capture ||
        native_shared_encoder(source)) return 0;
    if (!encode_layer(p,b,source,kv,conv,tokens,kv_commit,q,k,v,hidden,NULL,NULL,1,0)) return 0;
    *ticket=(native_layer_metal_split){.pipelines=p,.bindings=b,.source=source,
        .q=q,.k=k,.v=v,.hidden=hidden,.kv=kv,.conv=conv,.tokens=tokens,
        .kv_commit=kv_commit,.active=1};
    memcpy(&ticket->before_kv,kv,sizeof(*kv));
    memcpy(ticket->before_conv,conv,sizeof(ticket->before_conv));
    return 1;
}

int native_decoder_layer_resume_split(native_layer_metal_split *ticket,
    id<MTLCommandBuffer> destination, native_layer_mlp_input_fn mlp_input, void *user) {
    if (!ticket || !ticket->active || !destination || !mlp_input ||
        ticket->source.status!=MTLCommandBufferStatusCompleted ||
        destination==ticket->source || destination.device!=ticket->source.device ||
        destination.status!=MTLCommandBufferStatusNotEnqueued || !destination.retainedReferences ||
        native_shared_encoder(destination) ||
        memcmp(ticket->kv,&ticket->before_kv,sizeof(ticket->before_kv)) ||
        memcmp(ticket->conv,ticket->before_conv,sizeof(ticket->before_conv))) return 0;
    ticket->active=0;
    return encode_layer(ticket->pipelines,ticket->bindings,destination,ticket->kv,ticket->conv,
        ticket->tokens,ticket->kv_commit,ticket->q,ticket->k,ticket->v,ticket->hidden,
        mlp_input,user,0,1);
}
