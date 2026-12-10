#ifndef NATIVE_MODEL_CHECKPOINT_H
#define NATIVE_MODEL_CHECKPOINT_H
#include "native_model_metal.h"
#include "native_decoder_layer_checkpoint.h"

/* CPU-only validated resource geometry. Zero-initialize before init. */
typedef struct {
    inference_cache cache;
    size_t passes;
    uint32_t rows, capacity, max_rank;
    float eps;
    native_model_layer_schedule *flags;
    native_layer_checkpoint_plan *layers;
    size_t *visit_layers, *visit_kv;
    unsigned char *kv_used;
    size_t row_bytes, block_bytes, score_bytes, down_bytes;
} native_model_checkpoint_plan;
int native_model_checkpoint_plan_init(native_model_checkpoint_plan *, const initialized_model *,
    uint32_t rows, uint32_t capacity, int shared);
void native_model_checkpoint_plan_free(native_model_checkpoint_plan *);

#ifdef __OBJC__
/* Owns immutable snapshots, physical history, transactions and reusable scratch.
 * No GPU commands are submitted. One in-flight encode per owner; finish before
 * freeing. The initialized model and shader libraries may be released after create. */
typedef struct native_model_checkpoint native_model_checkpoint;
native_model_checkpoint *native_model_checkpoint_create(id<MTLDevice>,
    id<MTLLibrary> arithmetic, id<MTLLibrary> attention, id<MTLLibrary> kv,
    id<MTLLibrary> conv, const initialized_model *, uint32_t rows, uint32_t capacity,
    int shared, int paired);
void native_model_checkpoint_free(native_model_checkpoint *);
int native_model_checkpoint_encode(native_model_checkpoint *, id<MTLCommandBuffer>,
    id<MTLBuffer> initial, uint32_t rows);
int native_model_checkpoint_finish(native_model_checkpoint *, uint32_t accepted);
/* Output is compact FP32 [rows,2304] and expires at the next encode.
 * Committed position excludes staged/rejected rows. */
id<MTLBuffer> native_model_checkpoint_output(native_model_checkpoint *);
/* Opt-in shared tap buffer, valid after command completion only. */
id<MTLBuffer> native_model_checkpoint_enable_dflash_taps(native_model_checkpoint *);
/* Opt-in diagnostic roots, compact [visit,3,actual_rows,2304] after completion. */
id<MTLBuffer> native_model_checkpoint_enable_visit_trace(native_model_checkpoint *);
uint32_t native_model_checkpoint_position(const native_model_checkpoint *);
/* Allocated KV buffer lengths, counted once per physical slot. These are
 * logical GPU allocations, not a measurement of physical page residency. */
typedef struct {
    uint64_t global_bytes, sliding_bytes, cold_bytes;
    uint64_t ssd_ring_bytes, ssd_staging_bytes, ssd_cpu_staging_bytes;
    uint64_t ssd_index_allocated_bytes, ssd_archive_bytes, ssd_read_bytes, ssd_write_bytes;
    uint32_t ssd_slots, ssd_sink_tokens, ssd_recent_pages, ssd_resident_recent;
} native_model_kv_memory;
int native_model_checkpoint_kv_memory(const native_model_checkpoint *, native_model_kv_memory *);
/* Discard the entire committed prefix without reallocating immutable weights
 * or cache slabs. Only valid while idle; stale physical rows are invisible. */
int native_model_checkpoint_reset(native_model_checkpoint *);
const native_model_checkpoint_plan *native_model_checkpoint_geometry(const native_model_checkpoint *);
#endif
#endif
