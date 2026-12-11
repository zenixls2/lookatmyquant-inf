#ifndef NATIVE_SSD_FEATURE_PREDICTOR_H
#define NATIVE_SSD_FEATURE_PREDICTOR_H
#include <stdint.h>
#include <stddef.h>
#include "native_ssd_slot.h"

/* Experimental non-trained cosine nearest-exemplar transfer.
 *
 * A feature is NOT a target attention query. Each exemplar pairs one committed
 * target feature with its actual prepared target Q, captured from that same
 * target input row. Prediction transfers Q from the nearest feature exemplar.
 * Input draft features must have the same semantic head-input representation
 * as training features; equal width alone is not evidence of that equivalence.
 * In particular DSpark backbone-only versus Markov-corrected hidden is an
 * explicit domain-shift experiment, not an exact hidden->Q transformation.
 *
 * query_width may flatten multiple visits in a caller-defined stable order.
 * Use per-visit captures: shared KV slots can serve distinct target queries.
 * All strides are in floats. Calls are serialized; no GPU or archive access.
 */
typedef struct native_ssd_feature_predictor native_ssd_feature_predictor;
native_ssd_feature_predictor *native_ssd_feature_predictor_create(
    uint32_t feature_width, uint32_t query_width, uint32_t capacity);
void native_ssd_feature_predictor_destroy(native_ssd_feature_predictor *);
void native_ssd_feature_predictor_reset(native_ssd_feature_predictor *);
uint32_t native_ssd_feature_predictor_count(const native_ssd_feature_predictor *);
size_t native_ssd_feature_predictor_bytes(const native_ssd_feature_predictor *);
/* Call only after target command completion and prefix acceptance. Rows must
 * exclude rejected/speculative rows and pair feature/Q at the same position.
 * Rejects nonfinite/zero-norm features and nonfinite Q without partial ingest.
 * At capacity the oldest exemplar is evicted. */
int native_ssd_feature_predictor_observe(native_ssd_feature_predictor *,
    const float *features, size_t feature_stride,
    const float *queries, size_t query_stride, uint32_t accepted_rows);
/* Returns 1 iff every row has an exemplar with cosine >= min_cosine.
 * Returns 0 (baseline fallback) for cold start or invalid/weak features.
 * On fallback outputs are unchanged. similarities and exemplar_indices are
 * optional. Result Q is an approximate proxy, never the real future target Q.
 * Input/output slabs must not overlap. Snapshot output before handing it to
 * an asynchronous staging worker. */
int native_ssd_feature_predictor_predict(const native_ssd_feature_predictor *,
    const float *features, size_t feature_stride, uint32_t rows,
    float min_cosine, float *queries, size_t query_stride,
    float *similarities, uint32_t *exemplar_indices);
typedef struct {
    uint64_t predicted_pages, actual_pages, matched_pages;
} native_ssd_feature_recall;
/* CPU trace only: compare row-wise (page position, KV head) membership.
 * Both results must use identical committed visibility and row/head ordering.
 * Excludes mandatory sink and partial boundary pages so recall is not inflated
 * by policy overlap.
 * Intended for boundary snapshots (local_start == historical_end == base);
 * only a partial final page can be mandatory local. Use separate stages or copied results,
 * because running a stage again invalidates its previous result pointers.
 * Does not alter page selection, residency, archives or attention bindings. */
int native_ssd_feature_predictor_recall(const native_ssd_staged *predicted,
    const native_ssd_staged *actual, uint32_t query_rows, uint32_t sink_tokens,
    native_ssd_feature_recall *);

/* Frozen-query CPU trace replay, NOT end-to-end ranked model attention.
 * Three persistent stages allocated at setup; run never allocates. Baseline:
 * cold application cache -> captured actual Q. Advisory arm: cold application
 * cache -> predicted Q preload -> the IDENTICAL captured actual Q ranker.
 * Compares required descriptors, selection ordering AND payload byte-for-byte.
 * Both arms use the same archive, visibility, page budget and hot capacity.
 * Slot must be idle/exclusive. Clears its application cache before/after each
 * arm, preserving allocation, archive/index and counters, not OS cache state.
 * Captured Q reflects the policy that produced the trace, NOT the hypothetical
 * Q that a different attention policy would generate at later visits.
 */
typedef struct native_ssd_feature_replay native_ssd_feature_replay;
typedef struct {
    uint64_t visits, failures, parity_failures;
    uint64_t baseline_read_bytes, preload_read_bytes, demand_read_bytes;
    uint64_t baseline_cache_hits, preload_cache_hits, demand_cache_hits;
    /* Successful whole-page preads, separated from cache hits. */
    uint64_t baseline_cache_misses, preload_cache_misses, demand_cache_misses;
    double baseline_seconds, preload_seconds, demand_seconds;
} native_ssd_feature_replay_stats;
native_ssd_feature_replay *native_ssd_feature_replay_create(
    uint32_t max_rows, uint32_t max_width, uint32_t max_pages);
void native_ssd_feature_replay_destroy(native_ssd_feature_replay *);
uint64_t native_ssd_feature_replay_bytes(const native_ssd_feature_replay *);
int native_ssd_feature_replay_run(native_ssd_feature_replay *, native_ssd_slot *,
    const float *actual_queries, const float *predicted_queries,
    uint32_t tokens, uint32_t heads, uint32_t dim,
    const native_ssd_visibility *, uint32_t sink_tokens, uint32_t top_pages,
    native_ssd_feature_replay_stats *);
#endif
