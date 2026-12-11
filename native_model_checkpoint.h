#ifndef NATIVE_MODEL_CHECKPOINT_H
#define NATIVE_MODEL_CHECKPOINT_H
#include "native_model_metal.h"
#include "native_decoder_layer_checkpoint.h"
#include "native_ssd_feature_predictor.h"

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
 * Ordinary encode submits nothing; only explicit encode_split submits prefixes.
 * One in-flight encode per owner; finish before
 * freeing. The initialized model and shader libraries may be released after create. */
typedef struct native_model_checkpoint native_model_checkpoint;
native_model_checkpoint *native_model_checkpoint_create(id<MTLDevice>,
    id<MTLLibrary> arithmetic, id<MTLLibrary> attention, id<MTLLibrary> kv,
    id<MTLLibrary> conv, const initialized_model *, uint32_t rows, uint32_t capacity,
    int shared, int paired);
void native_model_checkpoint_free(native_model_checkpoint *);
int native_model_checkpoint_encode(native_model_checkpoint *, id<MTLCommandBuffer>,
    id<MTLBuffer> initial, uint32_t rows);
/* Opt-in diagnostic execution; see native_model_metal_encode_split. Uses the
 * current history policy before invoking ready (does not itself implement a
 * new selector). Propagates the final unsubmitted command and retains it until
 * finish. Existing encode remains encode-only. */
int native_model_checkpoint_encode_split(native_model_checkpoint *,
    id<MTLCommandBuffer>, id<MTLCommandQueue>, id<MTLBuffer> initial, uint32_t rows,
    native_model_split_ready_fn ready, void *user,
    id<MTLCommandBuffer> __strong *final_command);
int native_model_checkpoint_finish(native_model_checkpoint *, uint32_t accepted);
/* CPU SSD lookahead for a known verification window. Call while idle, before
 * submitting drafter work; encode consumes the prepared selection automatically.
 * This preserves the synchronous sink/recent policy exactly, not query ranking.
 * Non-SSD/memory-fit owners succeed without starting work. Calls on an owner
 * must be serialized; reset/free/finish join before changing archive state. */
int native_model_checkpoint_ssd_prefetch(native_model_checkpoint *, uint32_t rows);
/* Join without consuming. encode may subsequently consume the same window. */
int native_model_checkpoint_ssd_prefetch_wait(native_model_checkpoint *);
typedef struct {
    /* completed/failures and worker time are accounted on join. consumed counts
     * successful matching encodes; discarded includes reset/mismatched windows.
     * ready_before_wait counts joins whose CPU worker had already completed.
     * wait_seconds measures pthread join latency, never a GPU wait. */
    uint64_t submitted, completed, consumed, discarded, failures, ready_before_wait;
    double worker_seconds, wait_seconds;
} native_model_ssd_prefetch_stats;
int native_model_checkpoint_ssd_prefetch_stats(const native_model_checkpoint *,
    native_model_ssd_prefetch_stats *);
/* Advisory experimental ranked preload only; never changes attention pages.
 * SSD/memory-fit gating is inherited from the owner: no SSD => success/no
 * allocation. Enable once while idle, before any feature-prefetch requests.
 * Exemplars 1..64, top_pages 1..16; capacity is bounded independently of context.
 * Captures real per-visit Q and learns accepted same-input-row final hidden/Q.
 */
int native_model_checkpoint_ssd_feature_enable(native_model_checkpoint *,
    uint32_t exemplars, float threshold, uint32_t top_pages);
/* features[r] approximates target final hidden at verification INPUT row r.
 * Parent passes DFlash hidden rows 1..n-1 as target rows 0..n-2; DSpark backbone
 * rows 1..n-1 are explicitly domain-shifted proxies (not Markov-corrected Q).
 * Source GPU production must have completed. Snapshot is copied before return.
 * Cold/weak/missing signal succeeds as baseline/noop. Calls must be serialized.
 */
int native_model_checkpoint_ssd_feature_prefetch(native_model_checkpoint *,
    const float *features, uint32_t rows, size_t feature_stride);
typedef struct {
    uint64_t submitted, completed, fallback, failures, requested_rows, predicted_rows;
    uint64_t evaluated_rows, actual_pages, predicted_pages, matched_pages;
    uint64_t index_pages, index_matched_pages;
    uint64_t extra_read_bytes, diagnostic_read_bytes, allocated_bytes, capture_bytes;
    uint64_t hot_cache_bytes, hot_cache_hits, slot_read_bytes;
    uint64_t exemplar_count, exemplar_capacity, top_pages, visits, enabled;
    uint64_t covered_rows, covered_actual_pages, observed_rows;
    double prediction_seconds, worker_seconds, wait_seconds, diagnostic_seconds;
    double similarity_sum;
} native_model_ssd_feature_stats;
int native_model_checkpoint_ssd_feature_stats(const native_model_checkpoint *,
    native_model_ssd_feature_stats *);
/* Experimental actual-Q attention, selected at completed split boundaries.
 * Set NATIVE_SSD_ACTUAL_Q_RANKED=1 before create. Requires nonresident SSD
 * history and feature_enable(top_pages == configured recent_pages).
 * Both comparison arms must use this callback and the same allocation policy.
 * It joins advisory reads before any cache access, then loads every required
 * page with demand fallback. No explicit C allocations in this callback;
 * opt-in streaming additionally creates/submits/waits for Metal commands. */
int native_model_checkpoint_ssd_ranked_ready(void *owner,
    const native_model_event *, size_t first, uint32_t rows,
    const native_layer_metal_bindings *);
typedef struct {
    uint64_t enabled, visits, failures, demand_read_bytes, demand_hits, demand_misses;
    uint64_t selection_hash, payload_hash;
    uint64_t archive_read_bytes;
    uint64_t preload_joins_at_q, preload_inflight_at_q;
    double preload_wait_at_q_seconds;
    double demand_seconds;
    uint64_t streaming_enabled, stream_chunks, stream_pages, stream_allocated_bytes;
} native_model_ssd_ranked_stats;
/* Idle-only diagnostic, after feature enable. Zero omission tolerance only.
 * Uses bounded slabs and persistent state; callback drains every command before
 * reuse/return. Library must contain native_ssd_stream_attention. Memory-fit
 * owners return success before any allocation. Not a throughput-qualified API. */
int native_model_checkpoint_ssd_stream_enable(native_model_checkpoint *,
    id<MTLLibrary>, id<MTLCommandQueue>, uint32_t chunk_pages);
int native_model_checkpoint_ssd_ranked_stats(const native_model_checkpoint *,
    native_model_ssd_ranked_stats *);
/* Diagnostic ONLY: enable frozen captured-Q CPU replay after feature_enable,
 * while idle, before benchmarking. No-op/no allocation on memory-fit owners.
 * This is not end-to-end actual-Q attention: the GPU still uses sink/recent.
 * finish replays accepted trace rows before publishing the archive, using the
 * same context/top-page/hot budget for cold baseline and predicted-preload arms.
 * Invalidates application hot cache; do not enable in production timing runs.
 * Demand counters exclude both predictor preload and ordinary GPU policy reads.
 */
int native_model_checkpoint_ssd_feature_replay_enable(native_model_checkpoint *);
int native_model_checkpoint_ssd_feature_replay_stats(const native_model_checkpoint *,
    native_ssd_feature_replay_stats *);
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
