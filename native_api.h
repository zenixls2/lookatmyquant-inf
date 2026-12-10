#ifndef NATIVE_API_H
#define NATIVE_API_H

#include "native_generation.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_api_model native_api_model;
typedef struct native_api_session native_api_session;
typedef struct native_api_snapshot native_api_snapshot;

/* CPU fallback by default. In a --mlx-graph-bridge build, NATIVE_MODEL_GRAPH=1
 * at model open selects the experimental single-session FP32 graph path;
 * requires NATIVE_LINEAR_RESIDENT=1 and NATIVE_LINEAR_FUSED=0. Unsupported
 * models or graph requests in a CPU-only build fail open. Graph sessions
 * use separate device cache roots, and do not support INT8 KV, snapshots,
 * prompt lookup, GPU greedy selection or lookahead. Set
 * NATIVE_GRAPH_VISITS_PER_SEGMENT (1..128, default 4), NATIVE_GRAPH_FUSED_DEPTH
 * (0 or 1), and NATIVE_GRAPH_QUEUE_DEPTH (1..8, default 2) before opening.
 * Graph submissions must stay on one thread. A failed queue wait retains
 * the session/model until reset or a subsequent close can retire its roots.
 * Returns NULL on failure. Sessions retain their model,
 * so closing the caller's model handle does not invalidate existing sessions.
 * All handles must be closed once. Lifecycle operations on the same model
 * and operations on the same session must be externally serialized. */
native_api_model *native_api_model_open(const char *directory,
    const char *override_path);
void native_api_model_close(native_api_model *model);
size_t native_api_model_vocabulary(const native_api_model *model);

/* Optional symbols exported by --gpu-pipeline builds. Distinct sessions can
 * execute concurrently in those builds; model lifecycle calls must still
 * be externally serialized. Counters are cumulative device-lane wall time,
 * including host preparation and synchronous readback, not GPU hardware time.
 * Read at quiescence for a consistent snapshot. */
int native_api_pipeline_supported(void);
void native_api_pipeline_stats(uint64_t *count, uint64_t *service_ns,
    uint64_t *wait_ns);
/* 5 rows (gate, linear, GU, DN, head), 7 columns (count, service,
 * queue/slot wait, preparation, sync, readback, device execution). Times in ns.
 * Asynchronous stages report overlapping service time independently of the
 * global serial lane counters.
 * The linear row includes optional MLX attention lane calls; dense path and
 * workspace counters still describe only their original operations.
 * Uninstrumented phases report zero. */
void native_api_pipeline_stage_stats(uint64_t *out);
/* Six MLX lane operation rows, three columns: count, service ns, queue wait ns.
 * Projection, RMS root, RMS readback, convolution, attention, attention readback.
 * These are subsets of the linear stage counters. */
void native_api_pipeline_mlx_operation_stats(uint64_t *out);
/* Three counters: selected hot-path malloc calls, requested bytes, elapsed ns. */
void native_api_pipeline_allocation_stats(uint64_t *out);
/* Serial lane completions with another stage queued, and without one. */
void native_api_pipeline_readiness_stats(uint64_t *out);
/* Five stage rows, six columns: acquisitions, contended acquisitions,
 * releases with/without same-stage demand, encoded commands, encoding ns. */
void native_api_pipeline_workspace_stats(uint64_t *out);
/* Set logical admission limits (gate, linear, GU, DN, head), 1–8.
 * First call must occur at quiescence. GU/DN share the GU limit.
 * Physical workspace capacities still bound allocations. */
int native_api_pipeline_set_workspace_limits(const unsigned *limits);
/* Six cumulative dense batch counters: successful synchronous fused Metal,
 * asynchronous fused Metal, MLX, CPU; failed fused Metal and MLX attempts.
 * Unbatched CPU projections count as individual batches. */
void native_api_linear_path_stats(uint64_t *out);

native_api_session *native_api_session_open(native_api_model *model,
    size_t max_tokens, int shared_loop_kv);
/* Opt in to omitting discarded head projections on non-final prompt tokens.
 * Decoder work, token boundaries and sampling are unchanged. Head errors
 * on skipped tokens are consequently not observed. */
native_api_session *native_api_session_open_prefill(native_api_model *model,
    size_t max_tokens, int shared_loop_kv, int skip_prefill_head);
/* Opt in to contiguous multi-token prompt forwards and omission of discarded
 * head projections. 1 <= prefill_chunk <= max_tokens. Shared global loop KV
 * with multiple passes falls back to single-token prefill because earlier
 * passes require previous tokens' final-pass history. Chunked arithmetic
 * (including unrounded within-chunk K/V) can differ numerically from serial.
 * Historical K/V storage and decode behavior are unchanged. */
native_api_session *native_api_session_open_chunked(native_api_model *model,
    size_t max_tokens, int shared_loop_kv, size_t prefill_chunk);
/* Effective maximum prompt forward width. Zero for a NULL session. */
size_t native_api_session_prefill_chunk(const native_api_session *session);
/* Counters for the most recent admitted generation call, readable while idle. */
int native_api_session_lookup_stats(const native_api_session *session,
    native_generation_lookup_stats *stats);
int native_api_session_lookup_commit_stats(const native_api_session *session,
    native_generation_lookup_commit_stats *stats);
void native_api_session_close(native_api_session *session);
int native_api_session_reset(native_api_session *session);
/* Return 1 for a usable cache and write its committed absolute position.
 * Return 0 for an invalid cache (reset required). */
int native_api_session_position(const native_api_session *session,
    size_t *position);

/* Forward an exact prefix of complete prefill chunks, without sampling.
 * Cancellation may leave a partial prefix committed; return zero in that case.
 * Failure in decoder invalidates the session. */
int native_api_session_prefill(native_api_session *session, const size_t *ids,
    size_t count, native_generation_cancel_fn cancel, void *cancel_context);
/* Experimental verification prerequisite: forward a candidate chunk and
 * return one vocabulary row per input token, predicting the following token.
 * Always roll back the entire chunk, including on decoder failure. Width
 * must fit the effective prefill chunk (shared global loop KV may limit it
 * to one). undo_limit bounds copied cache history and undo metadata.
 * Graph verification charges slot metadata and logical bytes of retained
 * cache roots conservatively, without copying their storage; this is not
 * a limit on transient graph/device allocations.
 * Return 1 on success; on failure logits are unspecified. Chunk arithmetic
 * may differ from serial and must not be assumed exact for greedy decoding. */
int native_api_session_verify_chunk(native_api_session *session,
    const size_t *ids, size_t count, float *logits, size_t logits_count,
    size_t undo_limit);
/* Graph-only exact greedy verification. The first input is already accepted.
 * Execute in dependency order, commit through the first mismatch-predicting
 * row, and return that prefix's logits. At most eight inputs per call.
 * On failure the committed position and cache remain unchanged. */
int native_api_session_verify_greedy(native_api_session *session,
    const size_t *ids, size_t count, float *logits, size_t logits_count,
    size_t *accepted);
/* Same transaction, returning vocabulary-order greedy IDs only. */
int native_api_session_verify_greedy_ids(native_api_session *session,
    const size_t *ids, size_t count, size_t *predictions, size_t predictions_count,
    size_t *accepted);
/* Commit a caller-chosen prefix using ordinary serial forwards, irrespective
 * of configured chunk width. Return the logits after its final token.
 * A decoder failure invalidates the cache as in ordinary generation. */
int native_api_session_replay_serial(native_api_session *session,
    const size_t *ids, size_t count, float *logits, size_t logits_count);
/* Diagnostic graph-only one-token committed replay. Each callback receives a
 * contiguous borrowed float32 array (IDs exactly represented as floats).
 * Return 0 to abort and invalidate the session. Final norm uses visit SIZE_MAX.
 * Callback must not reenter the session. */
typedef int (*native_api_visit_trace_fn)(void *user, size_t visit, size_t layer,
    size_t kv_slot, int kv_commit, const char *name, const float *data,
    const int32_t *dims, size_t ndim, size_t count);
int native_api_session_replay_trace(native_api_session *session, size_t id,
    float *logits, size_t logits_count, native_api_visit_trace_fn trace, void *user);
/* Immutable deep snapshot, bound to model and session configuration. Capture
 * only valid idle sessions. Byte limit includes snapshot and cache payload.
 * Restore is transactional; snapshot retains the model until closed. */
native_api_snapshot *native_api_session_snapshot(native_api_session *session,
    size_t limit, size_t *bytes);
int native_api_session_restore(native_api_session *session,
    const native_api_snapshot *snapshot);
void native_api_snapshot_close(native_api_snapshot *snapshot);

/* Synchronous streaming, using a nonempty uncached prompt suffix.
 * options.vocab_size and start_position must match the model and committed
 * cache position. The worst-case number of forwards (prompt_count plus
 * max_new_tokens minus one, for a positive generation limit) must fit
 * the session's remaining capacity. Decode always forwards one token at a
 * time. Prefill uses the session's effective chunk size. Cancellation is
 * checked before each forward and before sampling; a completed chunk is
 * committed in full. seed initializes the RNG for this call. The caller owns
 * output and all callback contexts. No session operation or destruction
 * may occur recursively from callbacks. Cancellation is cooperative via
 * cancel or emit; a foreign thread can signal its own cancellation flag
 * read by cancel. No callback is retained after this function returns.
 * The emitted last token may be pending (not yet forwarded); consult
 * result.next_position before continuing. Forward errors invalidate the
 * cache; result.forward_status is 2 for unsupported NVFP4, 0 otherwise.
 * NATIVE_DECODE_COHORT=2..8 optionally joins concurrent ordinary single-token
 * decodes of the same model and loop configuration. Each visit batches the
 * row-independent MoE using [batch,H] input/output; attention and convolution
 * history remain session-local. Incomplete or failed batches fall back to
 * individual execution. Sampling and callbacks remain session-local.
 * NATIVE_DECODE_LOOKAHEAD=1 optionally overlaps a nonterminal token's emit
 * callback with its next forward on a worker thread. Callbacks remain on the
 * caller thread; cancellation discards that speculative forward before
 * returning. At most one token is outstanding. Resource allocation failure
 * when launching speculative work uses ordinary synchronous generation.
 * The worker is lazily started and reused until session close; reusable
 * cache undo storage is limited to 16 MiB per session.
 * NATIVE_PROMPT_LOOKUP=1 enables experimental prompt lookup for greedy
 * requests with effective chunk width >1, unless GPU greedy or asynchronous
 * lookahead is active. It verifies at most eight input tokens in a rolled
 * back chunk, with separate 16 MiB limits for logits and undo storage.
 * Accepted candidates are replayed serially, including the head; numerical
 * disagreements discard the remaining candidates. This is a parity-testing
 * path. Additionally setting NATIVE_PROMPT_LOOKUP_FAST_COMMIT=1 permits
 * greedy generation (including streaming) to commit fully accepted batches without
 * serial replay. Internal EOS, invalid logits, near ties, and partial
 * acceptance fall back to replay. This approximate experimental path may
 * change greedy output or subsequent cache numerics; the logit margin does
 * not establish serial parity. A callback stop inside a batch restores the
 * original cache and replays only consumed inputs without repeating callbacks.
 * Length, EOS and cancellation return 1; all errors return 0. */
int native_api_session_generate(native_api_session *session,
    const native_generation_options *options, const size_t *prompt,
    size_t prompt_count, uint64_t seed,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    size_t *output, size_t output_capacity, native_generation_result *result);

/* Native nonstreaming greedy speculation. A NULL drafter selects prompt
 * lookup; custom drafters must implement the native_spec_draft_fn contract.
 * The CPU backend verifies with bounded serial transactions, the graph
 * backend uses its existing exact dependency-ordered verifier.
 * This entry does not enable approximate fast commits or lookahead.
 * schedule is one of NATIVE_SPEC_FIXED, NATIVE_SPEC_MEASURED or
 * NATIVE_SPEC_ADAPTIVE. Callbacks must not reenter the session.
 * Capacity, pending-token and error contracts match ordinary generation. */
int native_api_session_generate_speculative(native_api_session *session,
    const native_generation_options *options, const size_t *prompt,
    size_t prompt_count, native_spec_draft_fn draft, void *draft_context,
    size_t width, int schedule, size_t *output, size_t output_capacity,
    native_generation_result *result, native_spec_stats *stats);

#ifdef __cplusplus
}
#endif
#endif
