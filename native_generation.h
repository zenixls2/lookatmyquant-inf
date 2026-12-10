#ifndef NATIVE_GENERATION_H
#define NATIVE_GENERATION_H

#include "sampling.h"

typedef enum {
    NATIVE_GENERATION_INVALID,
    NATIVE_GENERATION_LENGTH,
    NATIVE_GENERATION_EOS,
    NATIVE_GENERATION_CANCELLED,
    NATIVE_GENERATION_FORWARD_ERROR,
    NATIVE_GENERATION_SAMPLING_ERROR
} native_generation_stop;

typedef struct {
    size_t vocab_size;
    size_t start_position;
    size_t max_new_tokens;
    const size_t *eos_tokens;
    size_t eos_count;
    double temperature;
    double top_p;
    size_t top_k;
} native_generation_options;

typedef struct {
    native_generation_stop stop;
    size_t prompt_forwarded;
    size_t generated;
    size_t next_position;
    int forward_status; /* callback return value on FORWARD_ERROR */
} native_generation_result;

/* Draft from the original prompt using the suffix of prompt + generated.
 * Prefer the longest matching suffix, then the latest prompt occurrence
 * with a nonempty continuation. Copy at most capacity continuation tokens.
 * Returns zero when there is no draft. No allocation or cache mutation.
 * The generated history may include the pending (not yet forwarded) token.
 * Input and output arrays must not overlap. */
size_t native_generation_prompt_lookup(const size_t *prompt, size_t prompt_count,
    const size_t *generated, size_t generated_count, size_t max_ngram,
    size_t *draft, size_t capacity);

/* Verify draft[i] against logits row i, which must predict that token from
 * the prefix including draft[0..i-1]. Rows must have ordinary serial greedy
 * semantics; this function does not establish numerical parity of batched
 * forwards. Stop at the first mismatch or invalid logits row. Return 1 on
 * success (including mismatch), 0 on invalid input/logits. accepted counts
 * matching tokens and correction is SIZE_MAX unless a mismatch was found.
 * The caller owns cache transactions and must handle EOS/length/cancellation
 * before committing or emitting any accepted tokens. */
int native_generation_verify_draft(const size_t *draft, size_t draft_count,
    const float *logits, size_t logits_count, size_t vocab_size,
    size_t *accepted, size_t *correction);

/* On entry, context owns a cache representing precisely the prefix before
 * position. On return 1, commit token at position to that cache and fill
 * all vocab_size logits for the following token (already softcapped if
 * applicable). Intermediate prompt logits are discarded. Any other return value
 * stops generation and is preserved in forward_status; the caller must
 * invalidate or roll back a potentially partially modified cache.
 * All positions are absolute, including when a prefix is already cached.
 * The callback must not retain the logits buffer. */
typedef int (*native_generation_forward_fn)(void *context, size_t token,
    size_t position, float *logits, size_t vocab_size);
/* Commit a contiguous prompt chunk with the same transaction contract as
 * forward. NULL logits for intermediate chunks; otherwise write only the
 * final token's logits. Cancellation is checked between chunks. */
typedef int (*native_generation_chunk_fn)(void *context, const size_t *tokens,
    size_t count, size_t position, float *logits, size_t vocab_size);
typedef int (*native_generation_cancel_fn)(void *context);
/* Called immediately after each token is written to output, including EOS.
 * Return nonzero to request cancellation. EOS and length take precedence
 * when the same token reaches either terminal condition. */
typedef int (*native_generation_token_fn)(void *context, size_t token);

enum { NATIVE_SPEC_MAX_WIDTH = 8 };
enum {
    NATIVE_SPEC_FIXED = 0,
    NATIVE_SPEC_MEASURED = 1,
    NATIVE_SPEC_ADAPTIVE = 2
};

/* Propose continuation IDs after the last generated (pending) token.
 * History includes the uncached prompt suffix and all emitted tokens.
 * position is the absolute target cache position before the pending token.
 * Return the number written, at most capacity. Zero requests serial decode.
 * The drafter must derive its state from committed history, never from an
 * unconfirmed proposal. */
typedef size_t (*native_spec_draft_fn)(void *context,
    const size_t *prompt, size_t prompt_count, const size_t *output,
    size_t generated, size_t position, size_t *draft, size_t capacity);

/* Exact greedy transaction. Commit through the first mismatch-predicting
 * input row, or all count rows if they match. Return predictions for the
 * committed rows and their count; on failure restore the original cache.
 * All rows must have serial greedy semantics. */
typedef int (*native_spec_verify_fn)(void *context, const size_t *ids,
    size_t count, size_t position, size_t *predictions, size_t *accepted);

typedef struct {
    size_t samples, last_round;
    double accepted, seconds;
} native_spec_estimate;

typedef struct {
    size_t rounds, fallbacks;
    native_spec_estimate widths[NATIVE_SPEC_MAX_WIDTH];
} native_spec_stats;

/* Greedy-only nonstreaming generation. Measured mode uses EWMA round cost
 * per committed token; adaptive mode expands/contracts by accepted rows;
 * fixed mode always attempts max_width. A failed
 * transaction falls back to serial. All early EOS/length stops consume
 * exactly the input rows preceding the final pending token. */
int native_generation_run_speculative(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_spec_draft_fn draft, void *draft_context,
    native_spec_verify_fn verify, size_t max_width, int schedule,
    float *logits, size_t logits_count, size_t *output, size_t output_capacity,
    native_generation_result *result, native_spec_stats *stats);

/* Generate from a nonempty uncached prompt suffix. Caller supplies a logits
 * workspace of vocab_size floats and output capacity >= max_new_tokens
 * (neither is required for a zero-token limit).
 * Prompt, EOS, logits, output, options, RNG and result must not overlap.
 * A NULL cancel callback disables cancellation. A nonzero cancel return
 * is checked at token boundaries (before forwards and before sampling).
 * The final sampled token (including EOS) is included in output, but is
 * never forwarded unless another sample is needed. next_position counts
 * successful forwards only; output may therefore contain one pending
 * token at that position, including on cancellation or forward failure.
 * On sampling error or cancellation the cache remains at next_position;
 * on forward error it must be treated as potentially invalid.
 * max_new_tokens == 0 is a length stop without prefill or RNG changes.
 * Return 1 for length, EOS, or cancellation; 0 for errors. On all returns
 * with non-NULL result, counts describe the completed work. */
int native_generation_run(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_cancel_fn cancel, void *cancel_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result);

int native_generation_run_stream(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result);

/* Optional prefill callback uses the same transaction/status contract as
 * forward, but receives NULL logits for each non-final prompt token. */
int native_generation_run_stream_prefill(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result);

/* Opt-in multi-token prefill; max_chunk must be positive and chunk non-NULL.
 * Decode still uses forward one token at a time. A failed chunk contributes
 * no committed tokens to the result and may invalidate the cache. */
int native_generation_run_stream_chunked(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result);

/* For greedy forwards, selected points to callback-owned storage updated on
 * every final-prompt or decode forward. SIZE_MAX-1 requests ordinary sampling
 * from logits; SIZE_MAX means invalid logits. Other values are token IDs. */
int native_generation_run_stream_select(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result,
    const size_t *selected);

/* Start one speculative forward; return zero to use the ordinary path.
 * Finish joins it and either commits its status or discards all changes.
 * Both callbacks run on the generation caller's thread. */
typedef int (*native_generation_lookahead_start_fn)(void *, size_t, size_t,
    float *, size_t);
typedef int (*native_generation_lookahead_finish_fn)(void *, int commit);
/* Experimental batched verifier must always restore the input cache, even
 * on failure. Each row predicts the token following its corresponding ID.
 * A failed verification is an ordinary serial fallback. */
typedef int (*native_generation_verify_fn)(void *, const size_t *, size_t,
    size_t, float *, size_t);
/* A successful begin leaves a bounded transaction open and returns its
 * handle. NULL means failure with restoration already complete. Finish
 * must commit all rows or restore the original position and cache. */
typedef void *(*native_generation_verify_begin_fn)(void *, const size_t *,
    size_t, size_t, float *, size_t);
typedef void (*native_generation_verify_finish_fn)(void *, void *, size_t, int);
typedef struct {
    /* Rounds attempted, rounds with usable draft verification, proposed
     * continuation tokens, replay rows agreeing/disagreeing with serial. */
    size_t rounds, verified_rounds, drafted, matched, disagreements;
} native_generation_lookup_stats;
typedef struct {
    size_t committed_rounds, committed_rows;
} native_generation_lookup_commit_stats;
/* Bounded prompt lookup with serial replay and a serial greedy parity guard.
 * Only greedy requests are eligible. The caller supplies disjoint workspace
 * for width token IDs and width*vocab_size floats. No speculative cache
 * changes are visible to cancellation or emission callbacks. */
int native_generation_run_stream_prompt_lookup(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result,
    native_generation_verify_fn verify, size_t *draft, float *rows, size_t width,
    native_generation_lookup_stats *stats);

/* Experimental approximate greedy mode. Fully accepted batches can commit
 * with callbacks; callbacks run in token order on the caller's thread
 * and must not access the speculative forward cache while it is open.
 * An early stop restores the transaction and serially replays only consumed
 * inputs, without repeating callbacks. Batched numerical results may differ
 * from serial even with a logit margin. */
int native_generation_run_prompt_lookup_fast(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result,
    native_generation_verify_fn verify, size_t *draft, float *rows, size_t width,
    native_generation_lookup_stats *stats, native_generation_lookup_commit_stats *commit_stats,
    native_generation_verify_begin_fn begin, native_generation_verify_finish_fn finish);

int native_generation_run_stream_lookahead(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result,
    const size_t *selected, native_generation_lookahead_start_fn start,
    native_generation_lookahead_finish_fn finish);

#endif
