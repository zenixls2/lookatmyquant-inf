#ifndef NATIVE_TARGET_METAL_H
#define NATIVE_TARGET_METAL_H

#include "native_target_roots_metal.h"
#include "native_model_metal.h"
#include "native_acceptance.h"

#ifdef __OBJC__
/* Borrowed checkpoint data; the embedding array's IDS and OUTPUT slots
 * are ignored, and tokens in both root configs are supplied per invocation. */
typedef struct {
    native_target_embedding_config embedding;
    size_t code_words, scales, levels;
    id<MTLBuffer> __unsafe_unretained embedding_weights[NTE_BUFFER_COUNT];
    const native_model_metal_bindings *model;
    native_target_head_config head;
    const native_target_head_binding *head_buckets;
    id<MTLBuffer> __unsafe_unretained head_order;
} native_target_metal_bindings;

typedef struct {
    id<MTLComputePipelineState> __unsafe_unretained embedding;
    const native_model_metal_pipelines *model;
    id<MTLComputePipelineState> __unsafe_unretained head_rotate, head_project, head_reduce;
    id<MTLComputePipelineState> __unsafe_unretained acceptance;
} native_target_metal_pipelines;

typedef struct {
    id<MTLBuffer> __unsafe_unretained embedding_output, head_rotated, head_logits, head_best;
    const native_model_metal_workspace *model;
} native_target_metal_workspace;

/* Optional speculative policy. Window and picks are the input and output
 * token buffers, respectively. The GPU writes the final plan to output. */
typedef struct {
    native_acceptance_config config;
    id<MTLBuffer> __unsafe_unretained eos, output;
} native_target_metal_acceptance;

/* Encode packed I32 IDs -> embedding -> model -> greedy I32 picks, and
 * optionally acceptance, in a single caller-owned retained command.
 * All resources must be offset-zero, tracked and on the command's device.
 * Writable root buffers must be distinct from all other live resources,
 * including model scratch/history/weights; the only stage connections
 * are embedding_output, model->output, and picks. Arrays, resources and
 * pending must remain exclusively available until finish. Initialize
 * pending to zero. On ANY failure discard the command (never submit it);
 * any transaction started by this call is canceled. An existing pending
 * transaction is untouched by a rejected second invocation.
 *
 * Caller alone submits/waits and calls native_model_metal_finish with
 * the accepted prefix after completion (zero on invalid acceptance or
 * cancellation). No intermediate host reads, submission, or waits. */
int native_target_metal_encode(const inference_cache *cache, size_t passes,
    const native_model_layer_schedule *flags, uint32_t rows,
    const native_target_metal_pipelines *pipelines,
    const native_target_metal_bindings *bindings,
    const native_target_metal_workspace *workspace,
    const native_target_metal_acceptance *acceptance,
    id<MTLCommandBuffer> command, id<MTLBuffer> ids, id<MTLBuffer> picks,
    native_kv_transaction *kv, native_conv_transaction (*conv)[NLC_COUNT],
    native_model_metal_pending *pending);
#endif
#endif
