#ifndef NATIVE_DECODER_LAYER_METAL_H
#define NATIVE_DECODER_LAYER_METAL_H

#include "native_attention_prep_metal.h"
#include "native_conv_metal.h"
#include "native_dense_projection_metal.h"
#include "native_kv_metal.h"
#include "native_ssd_attention_metal.h"

/* Physical convolution slots are ordered K, V, post-attention, post-MoE.
 * KV may be shared by recurrent visits; convolution slots are per visit.
 * All metadata is caller-owned, reserved before encoding, and exclusive
 * until the entire command buffer completes. */
enum native_layer_conv { NLC_K, NLC_V, NLC_ATTENTION, NLC_MOE, NLC_COUNT };
enum native_layer_projection { NLP_Q, NLP_K, NLP_V, NLP_REL, NLP_GATE, NLP_OUT, NLP_COUNT };

/* Validate and stage metadata on copies. Noncommitting KV visits still
 * append convolution history. The caller publishes these copies only if
 * the entire visit encoded successfully. */
static inline int native_layer_stage(native_kv_transaction *kv,
    native_conv_transaction conv[NLC_COUNT], uint32_t tokens, int kv_commit,
    native_kv_config *kv_view, native_conv_config views[NLC_COUNT]) {
    if (!kv || !conv || !kv_view || !views || (kv_commit!=0 && kv_commit!=1)) return 0;
    native_kv_transaction next_kv=*kv;
    native_conv_transaction next_conv[NLC_COUNT];
    if (!native_kv_visit(kv,tokens,kv_commit,kv_view) ||
        (kv_commit && !native_kv_stage(&next_kv,tokens))) return 0;
    for (unsigned i=0;i<NLC_COUNT;++i) {
        next_conv[i]=conv[i];
        if (!native_conv_visit(&conv[i],tokens,1,&views[i]) ||
            views[i].old!=kv_view->position0 || !native_conv_stage(&next_conv[i],tokens)) return 0;
    }
    *kv=next_kv;
    for (unsigned i=0;i<NLC_COUNT;++i) conv[i]=next_conv[i];
    return 1;
}

#ifdef __OBJC__
#include "packed_moe_region.h"

typedef struct {
    id<MTLComputePipelineState> __unsafe_unretained rotate, project, prep, gate;
    id<MTLComputePipelineState> __unsafe_unretained kv_attention, kv_append;
    id<MTLComputePipelineState> __unsafe_unretained convolution, dynamic, conv_append;
    id<MTLComputePipelineState> __unsafe_unretained attention_rotate, attention_project, project_window;
    id<MTLComputePipelineState> __unsafe_unretained project_reuse4;
    id<MTLBuffer> __unsafe_unretained paley72;
    id<MTLComputePipelineState> __unsafe_unretained rotate3072, project_o, project_o_pair;
    id<MTLComputePipelineState> __unsafe_unretained kv_compact, kv_partial, kv_reduce;
    id<MTLComputePipelineState> __unsafe_unretained kv_tiered_attention, kv_tiered_append, kv_tiered_partial;
    int moe_reduce_conv_t1;
    id<MTLComputePipelineState> __unsafe_unretained dynamic_simd;
    int dynamic_simd_mode;
    id<MTLComputePipelineState> __unsafe_unretained ssd_attention;
    id<MTLComputePipelineState> __unsafe_unretained ssd_ordered_compact, ssd_ordered_partial;
    int ssd_ordered_grouped;
} native_layer_metal_pipelines;

typedef struct {
    native_ssd_attention_config history;
    id<MTLBuffer> __unsafe_unretained pages, descriptors, selection;
    uint32_t ring_capacity, ring_count, ring_start;
    /* Diagnostic split readiness may supply a completed streaming result in
     * kv[8]. Only resume may consume it; append/metadata still run normally. */
    int streamed_attention_ready;
} native_layer_ssd_history;

/* Borrowed, offset-zero tracked buffers. Arrays contain caller-provided
 * weights, scratch and outputs; the orchestrator supplies connected input
 * slots automatically. KV slot 7 holds the distance-major relative table
 * (transpose of checkpoint rel_proj); other weight layouts follow the
 * underlying APIs. Keep all writable buffers disjoint from weights,
 * history and other live buffers across stages. */
typedef struct {
    native_dense_projection_config projection[NLP_COUNT];
    id<MTLBuffer> __unsafe_unretained dense[NLP_COUNT][NDP_BUFFER_COUNT];
    native_attention_prep_config prep;
    id<MTLBuffer> __unsafe_unretained attention[NAP_BUFFER_COUNT];
    id<MTLBuffer> __unsafe_unretained kv[9];
    id<MTLBuffer> __unsafe_unretained conv[NLC_COUNT][NC_BUFFER_COUNT];
    id<MTLBuffer> __unsafe_unretained gated, moe_input, moe_raw;
    const packed_moe_region_layer *moe;
    packed_moe_region_workspace *workspace;
    float gate_cap, up_cap;
    int paired;
    id<MTLBuffer> __unsafe_unretained kv_partial;
    native_kv_tiers tiers;
    id<MTLBuffer> __unsafe_unretained cold[2];
    const native_layer_ssd_history *ssd;
    /* Optional distinct tracked shared FP32 [tokens,heads,dim] destination.
     * Prep writes directly here instead of reusable Q scratch; attention also
     * reads this buffer. Allocate one per visit, not per shared KV slot.
     * Read only after successful command completion; ingest accepted rows only.
     * nil preserves the original path without extra dispatches or allocations. */
    id<MTLBuffer> __unsafe_unretained prepared_q_capture;
    /* Optional full-window archive populated by model_span's diagnostic copy
     * after each visit using its explicit first-row offset. Required when
     * recurrent spans reuse offset-zero capture scratch for several rows. */
    id<MTLBuffer> __unsafe_unretained prepared_q_archive;
} native_layer_metal_bindings;

/* Encode block/message residual processing and normalization on command,
 * writing normalized MLP input from the post-attention residual. Callback
 * must end its own encoders and leave residual intact for post-MoE add. */
typedef int (*native_layer_mlp_input_fn)(void *user, id<MTLCommandBuffer> command,
    uint32_t tokens, id<MTLBuffer> residual, id<MTLBuffer> normalized);

/* Input Q/K/V already normalized and message-gated; may be shared. Hidden
 * is the pre-attention residual (nil at block boundaries). Output is the
 * bound conv[NLC_MOE][NC_OUTPUT]. No submission, wait, or host reads.
 * Before calling reserve KV and conv transactions using their group APIs.
 * On any failure discard the entire command buffer and cancel ALL active
 * transactions with accepted=0. On successful GPU completion publish the
 * same accepted prefix across all physical slots. No concurrent reuse. */
int native_decoder_layer_encode(const native_layer_metal_pipelines *pipelines,
    const native_layer_metal_bindings *bindings, id<MTLCommandBuffer> command,
    native_kv_transaction *kv, native_conv_transaction conv[NLC_COUNT],
    uint32_t tokens, int kv_commit, id<MTLBuffer> q, id<MTLBuffer> k,
    id<MTLBuffer> v, id<MTLBuffer> hidden, native_layer_mlp_input_fn mlp_input,
    void *user);

/* Opt-in two-command readiness contract. Zero-initialize this caller-owned
 * ticket. It borrows all objects: retain source command, pipelines, bindings,
 * transactions and buffers until resume/cancel. No heap allocation, submission
 * or waiting is performed by either API.
 *
 * prepare encodes through prepared Q/K/V only; no attention, no metadata
 * publication. A distinct shared prepared_q_capture is REQUIRED. The caller
 * must close any shared-encoder scope BEFORE prepare (both split APIs reject
 * open shared scopes), end ALL other encoders, submit source, and wait for
 * successful completion before reading Q or reusing it.
 * After Q completion, rank/stage the required SSD pages and make their payload,
 * descriptors and selection CPU writes ready before resume. Only the SSD
 * history contents may change between calls; all other bindings stay fixed.
 *
 * resume rejects an incomplete/failed source, reused/foreign destination,
 * changed transactions, or open shared encoders. It encodes attention and the
 * remainder into a fresh retained command, then publishes staged metadata.
 * A successful resume consumes the ticket; an encoding failure also consumes
 * it and requires discarding the destination and cancelling ALL transactions.
 * Invalid readiness checks leave the ticket live for retry. Cancellation must
 * first drain any submitted command before releasing ticket resources or
 * scratch, then cancel all active group transactions with accepted=0.
 * Prepared K/V convolution writes remain uncommitted until whole-model finish.
 * This is a building block, not a complete split model/target executor. */
typedef struct {
    const native_layer_metal_pipelines *pipelines;
    const native_layer_metal_bindings *bindings;
    id<MTLCommandBuffer> __unsafe_unretained source;
    id<MTLBuffer> __unsafe_unretained q, k, v, hidden;
    native_kv_transaction *kv;
    native_conv_transaction *conv;
    native_kv_transaction before_kv;
    native_conv_transaction before_conv[NLC_COUNT];
    uint32_t tokens;
    int kv_commit, active;
} native_layer_metal_split;

int native_decoder_layer_prepare_split(native_layer_metal_split *ticket,
    const native_layer_metal_pipelines *pipelines,
    const native_layer_metal_bindings *bindings, id<MTLCommandBuffer> source,
    native_kv_transaction *kv, native_conv_transaction conv[NLC_COUNT],
    uint32_t tokens, int kv_commit, id<MTLBuffer> q, id<MTLBuffer> k,
    id<MTLBuffer> v, id<MTLBuffer> hidden);
int native_decoder_layer_resume_split(native_layer_metal_split *ticket,
    id<MTLCommandBuffer> destination, native_layer_mlp_input_fn mlp_input, void *user);
#endif
#endif
