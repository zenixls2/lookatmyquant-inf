#ifndef NATIVE_MODEL_SCHEDULE_H
#define NATIVE_MODEL_SCHEDULE_H

#include "native_inference_cache.h"

typedef struct {
    int is_sliding;
    int is_block_boundary;
} native_model_layer_schedule;

typedef enum {
    NATIVE_MODEL_SAVE_LOOP,
    NATIVE_MODEL_RESTORE_LOOP,
    NATIVE_MODEL_LAYER,
    NATIVE_MODEL_FINAL
} native_model_event_kind;

/* Row-independent shared-weight stage. The batched call receives contiguous
 * [batch,width] rows; individual calls receive one row. */
typedef int (*native_model_row_stage_fn)(const void *, const float *, size_t, float *);
typedef int (*native_model_batch_stage_fn)(void *, native_model_row_stage_fn,
    const void *, const float *, size_t, float *);
struct lamq_mlx_array;
struct lamq_packed_linear_gpu;
/* Independent borrowed device rows and individually owned result roots. */
typedef int (*native_model_root_forward_fn)(const struct lamq_packed_linear_gpu *,
    const void *, size_t, const struct lamq_mlx_array *const *, size_t,
    struct lamq_mlx_array **);
typedef int (*native_model_root_stage_fn)(void *, native_model_root_forward_fn,
    const struct lamq_packed_linear_gpu *, const void *, size_t,
    const struct lamq_mlx_array *, struct lamq_mlx_array **);
typedef struct {
    native_model_root_stage_fn forward;
    void *user;
} native_model_root_stage;

typedef struct {
    native_model_event_kind kind;
    size_t visit;
    size_t pass;
    size_t block_count;
    /* LAYER only. Capture the incoming hidden state before the decoder;
     * append that same input to the block list if is_block_boundary. */
    size_t layer;
    native_model_layer_schedule flags;
    inference_cache_mapping mapping;
    int has_messages;
    size_t message_query; /* index into message_in_q if has_messages */
    /* RESTORE only: capture the outgoing hidden state and this slice of
     * the outgoing block list before restoring SAVE_LOOP's state. */
    size_t previous_block_start, previous_block_count;
    /* Optional execution-owned normalized input blocks followed by the
     * normalized incoming hidden state; unused by traversal itself. */
    const float *normalized_blocks;
    /* Optional model execution rendezvous for shared-weight stages. */
    void (*stage_ready)(void *);
    void *stage_ready_user;
    native_model_batch_stage_fn batch_stage;
    void *batch_stage_user;
    native_model_root_stage root_stage;
#ifdef NATIVE_MLX_ATTENTION
    struct native_mlx_device_kv *device_kv;
#endif
} native_model_event;

typedef int (*native_model_visit_fn)(void *context, const native_model_event *event);

/* requested_passes is the upstream config value. Its first pass is
 * unconditional; cache therefore uses max(1, requested_passes) passes,
 * or one pass if the loop range is empty. Flags contains cache->layers
 * entries. SAVE_LOOP snapshots h and blocks; RESTORE_LOOP snapshots the
 * previous pass sources, then restores that saved h and block list.
 * LAYER block_count describes the input list. FINAL is the final logical
 * tap index and describes the inputs to final attention residual/norm.
 * The callback owns all activations, cache mutation, taps and head policy.
 * Return 1 on complete traversal, 0 for invalid input or callback failure;
 * failure stops immediately and the caller must invalidate/rollback any
 * partially updated request. The event pointer expires on callback return.
 */
int native_model_traverse(const inference_cache *cache, size_t requested_passes,
                          const native_model_layer_schedule *flags,
                          native_model_visit_fn callback, void *context);

/* Immutable host traversal plan. Only static schedule metadata is retained;
 * no activation or cache payload is captured. */
typedef struct native_model_plan native_model_plan;
native_model_plan *native_model_plan_create(const inference_cache *cache,
    size_t requested_passes, const native_model_layer_schedule *flags);
void native_model_plan_free(native_model_plan *plan);
int native_model_plan_replay(const native_model_plan *plan, const inference_cache *cache,
    size_t requested_passes, const native_model_layer_schedule *flags,
    native_model_visit_fn callback, void *context);

#endif
