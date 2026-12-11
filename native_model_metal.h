#ifndef NATIVE_MODEL_METAL_H
#define NATIVE_MODEL_METAL_H

#include "native_metal_schedule.h"
#include "native_decoder_metal.h"
#include "native_decoder_layer_metal.h"

#ifdef __OBJC__
typedef struct {
    uint32_t rank;
    /* FP16 mode stores packed forget/message rows in forget; message is nil. */
    id<MTLBuffer> __unsafe_unretained down, forget, message;
} native_model_metal_gate;

typedef struct {
    id<MTLBuffer> __unsafe_unretained attention_query, mlp_query;
    id<MTLBuffer> __unsafe_unretained norms[4]; /* Q, K, V, MLP */
    native_model_metal_gate gates[4];
} native_model_metal_layer;

typedef struct {
    /* ND_* order; depth slot 3 optionally holds the fused bridge kernel. */
    id<MTLComputePipelineState> __unsafe_unretained arithmetic[5][4];
    native_layer_metal_pipelines layer;
} native_model_metal_pipelines;

/* All buffers borrowed and tracked. State buffers are state-major FP32:
 * hidden/saved/previous/output hold rows*width; blocks/previous_blocks hold
 * layers*rows*width. Other scratch is sized for the largest span:
 * depth_raw (3*rows*width), messages (4*rows*width), scores (4*(layers+1)*rows*8
 * bytes), gated (rows*width), cat (2*rows*width), down (rows*max_rank), qkv[3] (rows*width each),
 * residual (one). All writable buffers must be disjoint from live state,
 * weights, layer scratch and cache histories. */
typedef struct {
    id<MTLBuffer> __unsafe_unretained hidden, saved, previous, output;
    id<MTLBuffer> __unsafe_unretained blocks, previous_blocks;
    id<MTLBuffer> __unsafe_unretained depth_raw, messages, scores, gated, cat, down;
    id<MTLBuffer> __unsafe_unretained qkv[3], residual;
    /* Optional DFlash2 taps [4,rows,width]: incoming visits 5,23,41
     * and final normalized state at visit 48. Requires 48 visits. */
    id<MTLBuffer> __unsafe_unretained dflash_taps;
    /* Optional diagnostic [visit,3,rows,width] FP32 buffer. Roots:
     * post-attention residual, normalized MoE input, post-MoE hidden. */
    id<MTLBuffer> __unsafe_unretained visit_trace;
} native_model_metal_workspace;

typedef struct {
    uint32_t width;
    float eps;
    const native_model_metal_layer *layers; /* logical layer order */
    const native_layer_metal_bindings *visits; /* conv_slot order; KV buffers mapped by caller */
    id<MTLBuffer> __unsafe_unretained const *message_queries;
    size_t message_query_count;
    id<MTLBuffer> __unsafe_unretained final_query, final_norm;
} native_model_metal_bindings;

/* Arrays indexed by physical slot; unused shared KV entries remain inactive.
 * Initialize pending to zero. Hold exclusive ownership of arrays, command,
 * bindings and workspace from encode until finish. */
typedef struct {
    native_kv_transaction *kv;
    native_conv_transaction (*conv)[NLC_COUNT];
    size_t slots;
    uint32_t rows;
    id<MTLCommandBuffer> __unsafe_unretained command;
} native_model_metal_pending;

/* Encode initial FP32 hidden -> final normalized hidden. No submission or
 * readback. On failure discard the command; metadata remains committed at
 * its original position. Caller owns submission and speculative acceptance.
 * Set NATIVE_METAL_CONSOLIDATE_DECODER=1 to reuse compute encoders across
 * adjacent decoder arithmetic operations; stage-counter profiling takes
 * precedence and retains one encoder per operation.
 * NATIVE_METAL_CARRY_HIDDEN=1 keeps the compact post-MoE activation
 * live across visits in the same span and materializes it at span changes.
 * This requires the layer output scratch to remain intact until the next
 * visit's attention input and residual have been consumed, as in the
 * checkpoint layer bindings.
 * NATIVE_METAL_ROWWISE_VERIFY=1 encodes every visit at width one, within
 * the same multirow command and cache transaction, for arithmetic isolation. */
int native_model_metal_encode(const inference_cache *cache, size_t passes,
    const native_model_layer_schedule *flags, uint32_t rows,
    const native_model_metal_pipelines *pipelines,
    const native_model_metal_bindings *bindings,
    const native_model_metal_workspace *workspace, id<MTLCommandBuffer> command,
    id<MTLBuffer> initial, native_kv_transaction *kv,
    native_conv_transaction (*conv)[NLC_COUNT], native_model_metal_pending *pending);

/* Explicit diagnostic executor, unlike the encode-only API above. At every
 * nonresident SSD visit with prepared_q_capture, submits/waits through Q preparation, calls
 * ready with COMPLETED actual Q, then continues on a fresh command from queue.
 * ready must stage the final actual-Q demand set (with prediction only as
 * advisory cache warming), never submit GPU work or alter transaction metadata.
 * first/rows identify recurrent/rowwise spans in the current verification.
 * No SSD history or capture => no split/callback/extra command allocation.
 * No stage-counter/shared-encoder scope may be attached to the initial command.
 *
 * All submitted segments are drained on failure before cancellation. Committed
 * prefix remains unchanged until finish. On success final_command is retained
 * for the caller, unsubmitted, and equals pending.command; append target head
 * and acceptance to THAT command, not necessarily the initial command.
 * Caller discards the final command when cancelling an unsubmitted tail.
 * Per-visit waits make this diagnostic, not production latency hiding. */
typedef int (*native_model_split_ready_fn)(void *user, const native_model_event *event,
    size_t first, uint32_t rows, const native_layer_metal_bindings *visit);
int native_model_metal_encode_split(const inference_cache *cache, size_t passes,
    const native_model_layer_schedule *flags, uint32_t rows,
    const native_model_metal_pipelines *pipelines,
    const native_model_metal_bindings *bindings,
    const native_model_metal_workspace *workspace, id<MTLCommandBuffer> initial_command,
    id<MTLCommandQueue> queue, id<MTLBuffer> initial, native_kv_transaction *kv,
    native_conv_transaction (*conv)[NLC_COUNT], native_model_metal_pending *pending,
    native_model_split_ready_fn ready, void *user,
    id<MTLCommandBuffer> __strong *final_command);

/* Return 1 when a completed command publishes accepted rows, or when zero
 * cancels an unsubmitted command (which must be discarded). GPU error cancels
 * all slots and returns 0. In-flight commands cannot be finished. */
int native_model_metal_finish(native_model_metal_pending *pending, uint32_t accepted);
#endif
#endif
