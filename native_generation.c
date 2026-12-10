#define _POSIX_C_SOURCE 200809L
#include "native_generation.h"

#include <math.h>
#include <string.h>
#include <time.h>

size_t native_generation_prompt_lookup(const size_t *prompt, size_t prompt_count,
    const size_t *generated, size_t generated_count, size_t max_ngram,
    size_t *draft, size_t capacity)
{
    if (!prompt || prompt_count < 2 || (generated_count && !generated) ||
        generated_count > SIZE_MAX - prompt_count || !draft || !capacity)
        return 0;
    size_t total = prompt_count + generated_count;
    size_t limit = max_ngram < prompt_count - 1 ? max_ngram : prompt_count - 1;
    for (size_t length = limit; length; --length) {
        size_t suffix = total - length;
        /* end is exclusive; leave at least one prompt continuation token. */
        for (size_t end = prompt_count - 1; end >= length; --end) {
            size_t match = 0;
            while (match < length) {
                size_t index = suffix + match;
                size_t token = index < prompt_count ? prompt[index] :
                    generated[index - prompt_count];
                if (prompt[end - length + match] != token)
                    break;
                ++match;
            }
            if (match == length) {
                size_t count = prompt_count - end;
                if (count > capacity) count = capacity;
                for (size_t i = 0; i < count; ++i)
                    draft[i] = prompt[end + i];
                return count;
            }
        }
    }
    return 0;
}

int native_generation_verify_draft(const size_t *draft, size_t draft_count,
    const float *logits, size_t logits_count, size_t vocab_size,
    size_t *accepted, size_t *correction)
{
    if (!accepted || !correction || accepted == correction)
        return 0;
    *accepted = 0;
    *correction = SIZE_MAX;
    if (!vocab_size || draft_count > logits_count / vocab_size ||
        (draft_count && (!draft || !logits)))
        return 0;
    for (size_t i = 0; i < draft_count; ++i) {
        size_t token;
        if (draft[i] >= vocab_size ||
            !sampling_next(logits + i * vocab_size, vocab_size, 0, 1, 0,
                NULL, &token))
            return 0;
        if (token != draft[i]) {
            *correction = token;
            return 1;
        }
        ++*accepted;
    }
    return 1;
}

typedef struct {
    native_generation_verify_fn verify;
    native_generation_verify_begin_fn begin;
    native_generation_verify_finish_fn finish;
    size_t *draft;
    float *rows;
    size_t width, next, count;
    native_generation_lookup_stats *stats;
    native_generation_lookup_commit_stats *commit_stats;
} prompt_lookup_state;

static int is_eos(const native_generation_options *options, size_t token)
{
    for (size_t i = 0; i < options->eos_count; ++i)
        if (token == options->eos_tokens[i]) return 1;
    return 0;
}

/* Reject near ties, including the last row that produces the pending token.
 * This heuristic is not a bound on differences from serial arithmetic. */
static int confident_row(const float *row, size_t vocabulary, size_t *winner)
{
    if (!sampling_next(row, vocabulary, 0, 1, 0, NULL, winner) ||
        !isfinite(row[*winner]))
        return 0;
    double margin = 1e-4 * (1 + fabs(row[*winner]));
    for (size_t i = 0; i < vocabulary; ++i)
        if (i != *winner && (double)row[*winner] - row[i] <= margin)
            return 0;
    return 1;
}

/* The cache contains the entire speculative batch until finish. On a stop
 * inside the batch restore the original cache and replay only the consumed
 * inputs, without emitting or polling again. The last emitted token remains
 * pending unless cancellation occurred after its forward. */
static int deliver_lookup(prompt_lookup_state *lookup, void *context,
    void *transaction, size_t count, size_t winner,
    const native_generation_options *options, native_generation_forward_fn forward,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    size_t *output, native_generation_result *result, size_t *token, float *logits)
{
    size_t position = result->next_position;
    size_t consumed = 0;
    int stopped = 0;
    for (size_t i = 0; i <= count; ++i) {
        if (i && cancel && cancel(cancel_context)) {
            result->stop = NATIVE_GENERATION_CANCELLED;
            stopped = 1;
            break;
        }
        ++consumed;
        ++result->next_position;
        memcpy(logits, lookup->rows + i * options->vocab_size,
            options->vocab_size * sizeof(float));
        if (cancel && cancel(cancel_context)) {
            result->stop = NATIVE_GENERATION_CANCELLED;
            stopped = 1;
            break;
        }
        *token = i < count ? lookup->draft[i + 1] : winner;
        output[result->generated++] = *token;
        int cancelled = emit && emit(emit_context, *token);
        if (is_eos(options, *token))
            result->stop = NATIVE_GENERATION_EOS;
        else if (result->generated == options->max_new_tokens)
            result->stop = NATIVE_GENERATION_LENGTH;
        else if (cancelled)
            result->stop = NATIVE_GENERATION_CANCELLED;
        else
            continue;
        stopped = 1;
        break;
    }
    int commit = consumed == count + 1;
    lookup->finish(context, transaction, position, commit);
    ++lookup->stats->verified_rounds;
    if (commit) {
        ++lookup->commit_stats->committed_rounds;
        lookup->commit_stats->committed_rows += consumed;
    } else {
        result->next_position = position;
        for (size_t i = 0; i < consumed; ++i) {
            int status = forward(context, lookup->draft[i], result->next_position,
                logits, options->vocab_size);
            if (status != 1) {
                result->stop = NATIVE_GENERATION_FORWARD_ERROR;
                result->forward_status = status;
                return -1;
            }
            ++result->next_position;
        }
    }
    return stopped ? 2 : 1;
}

static int prepare_lookup(prompt_lookup_state *lookup, void *context,
    const native_generation_options *options, const size_t *prompt,
    size_t prompt_count, size_t *output, native_generation_result *result,
    size_t *token, float *logits, native_generation_forward_fn forward,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context)
{
    size_t remaining = options->max_new_tokens - result->generated;
    size_t width = remaining < lookup->width ? remaining : lookup->width;
    if (width < 2) return 0;
    size_t count = native_generation_prompt_lookup(prompt, prompt_count,
        output, result->generated, 4, lookup->draft + 1, width - 1);
    if (!count) return 0;
    lookup->draft[0] = output[result->generated - 1];
    ++lookup->stats->rounds;
    lookup->stats->drafted += count;
    void *transaction = NULL;
    if (lookup->begin) {
        transaction = lookup->begin(context, lookup->draft, count + 1,
            result->next_position, lookup->rows, options->vocab_size);
        if (!transaction) return 0;
    } else if (!lookup->verify(context, lookup->draft, count + 1,
            result->next_position, lookup->rows, options->vocab_size))
        return 0;
    size_t accepted, correction;
    int verified = native_generation_verify_draft(lookup->draft + 1, count,
            lookup->rows, (count + 1) * options->vocab_size,
            options->vocab_size, &accepted, &correction);
    if (transaction) {
        int commit = verified && accepted == count;
        size_t winner = SIZE_MAX;
        for (size_t i = 0; commit && i <= count; ++i) {
            commit = confident_row(lookup->rows + i * options->vocab_size,
                options->vocab_size, &winner);
            if (commit && i < count && is_eos(options, winner))
                commit = 0;
        }
        if (commit)
            return deliver_lookup(lookup, context, transaction, count, winner,
                options, forward, cancel, cancel_context, emit, emit_context,
                output, result, token, logits);
        lookup->finish(context, transaction, result->next_position, 0);
    }
    if (!verified) return 0;
    lookup->next = 0;
    lookup->count = accepted + 1;
    ++lookup->stats->verified_rounds;
    return 0;
}

static int run_stream(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result,
    const size_t *selected, native_generation_lookahead_start_fn start,
    native_generation_lookahead_finish_fn finish, prompt_lookup_state *lookup)
{
    if (!result) return 0;
    *result = (native_generation_result){.stop = NATIVE_GENERATION_INVALID};
    if (!options) return 0;
    result->next_position = options->start_position;
    if (!prompt || !prompt_count || !options->vocab_size ||
        (options->eos_count && !options->eos_tokens) ||
        !isfinite(options->temperature) || options->temperature < 0 ||
        !isfinite(options->top_p) || options->top_p < 0 || options->top_p > 1)
        return 0;
    for (size_t i = 0; i < prompt_count; ++i)
        if (prompt[i] >= options->vocab_size) return 0;
    for (size_t i = 0; i < options->eos_count; ++i)
        if (options->eos_tokens[i] >= options->vocab_size) return 0;
    if (!options->max_new_tokens) {
        result->stop = NATIVE_GENERATION_LENGTH;
        return 1;
    }
    if (!forward || !logits || logits_count < options->vocab_size ||
        !output || output_capacity < options->max_new_tokens ||
        (options->temperature > 0 && !rng) ||
        prompt_count > SIZE_MAX - options->start_position ||
        options->max_new_tokens - 1 > SIZE_MAX - options->start_position - prompt_count)
        return 0;

    size_t token = prompt[0];
    int ready = 0, ready_status = 0;
    for (;;) {
        if (!ready && cancel && cancel(cancel_context)) {
            result->stop = NATIVE_GENERATION_CANCELLED;
            return 1;
        }
        size_t count = 1;
        size_t remaining = prompt_count - result->prompt_forwarded;
        if (lookup && !remaining && !lookup->count) {
            int delivered = prepare_lookup(lookup, forward_context, options, prompt,
                prompt_count, output, result, &token, logits, forward,
                cancel, cancel_context, emit, emit_context);
            if (delivered < 0) return 0;
            if (delivered == 2) return 1;
            if (delivered == 1) continue;
        }
        int status;
        if (ready) {
            status = ready_status;
            ready = 0;
        } else if (chunk && remaining) {
            count = remaining < max_chunk ? remaining : max_chunk;
            status = chunk(forward_context, prompt + result->prompt_forwarded,
                count, result->next_position, remaining > count ? NULL : logits,
                options->vocab_size);
        } else {
            int skip_head = prefill && remaining > 1;
            status = (skip_head ? prefill : forward)(forward_context, token,
                result->next_position, skip_head ? NULL : logits, options->vocab_size);
        }
        if (status != 1) {
            result->stop = NATIVE_GENERATION_FORWARD_ERROR;
            result->forward_status = status;
            return 0;
        }
        result->next_position += count;
        if (result->prompt_forwarded < prompt_count) {
            result->prompt_forwarded += count;
            if (result->prompt_forwarded < prompt_count) {
                token = prompt[result->prompt_forwarded];
                continue;
            }
        }
        if (cancel && cancel(cancel_context)) {
            result->stop = NATIVE_GENERATION_CANCELLED;
            return 1;
        }
        if (selected && options->temperature == 0 && *selected != SIZE_MAX-1) {
            token = *selected;
            if (token >= options->vocab_size) {
                result->stop = NATIVE_GENERATION_SAMPLING_ERROR;
                return 0;
            }
        } else if (!sampling_next(logits, options->vocab_size, options->temperature,
                options->top_p, options->top_k, rng, &token)) {
            result->stop = NATIVE_GENERATION_SAMPLING_ERROR;
            return 0;
        }
        if (lookup && lookup->count) {
            size_t predicted;
            /* Replay is deliberately serial, including its head. Until
             * batched numerical parity is established, never emit a token
             * that disagrees with the serial greedy result. */
            int matches = sampling_next(lookup->rows +
                lookup->next * options->vocab_size, options->vocab_size,
                0, 1, 0, NULL, &predicted) && predicted == token;
            if (matches) token = predicted;
            if (matches) ++lookup->stats->matched;
            else ++lookup->stats->disagreements;
            if (!matches || ++lookup->next == lookup->count)
                lookup->count = 0;
        }
        output[result->generated++] = token;
        int eos = is_eos(options, token);
        int length = result->generated == options->max_new_tokens;
        int pending = start && finish && emit && !eos && !length &&
            start(forward_context, token, result->next_position, logits, options->vocab_size);
        int cancelled = emit && emit(emit_context, token);
        if (eos) {
            result->stop = NATIVE_GENERATION_EOS;
            return 1;
        }
        if (length) {
            result->stop = NATIVE_GENERATION_LENGTH;
            return 1;
        }
        if (pending) {
            if (!cancelled && cancel) cancelled = cancel(cancel_context);
            ready_status = finish(forward_context, !cancelled);
            ready = 1;
        }
        if (cancelled) {
            result->stop = NATIVE_GENERATION_CANCELLED;
            return 1;
        }
    }
}

int native_generation_run_stream_prefill(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result)
{
    return run_stream(options, prompt, prompt_count, forward, forward_context,
        prefill, NULL, 1, cancel, cancel_context, emit, emit_context,
        rng, logits, logits_count, output, output_capacity, result, NULL, NULL, NULL, NULL);
}

int native_generation_run_stream_chunked(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result)
{
    if (!chunk || !max_chunk) {
        if (result)
            *result = (native_generation_result){.stop = NATIVE_GENERATION_INVALID,
                .next_position = options ? options->start_position : 0};
        return 0;
    }
    return run_stream(options, prompt, prompt_count, forward, forward_context,
        NULL, chunk, max_chunk, cancel, cancel_context, emit, emit_context,
        rng, logits, logits_count, output, output_capacity, result, NULL, NULL, NULL, NULL);
}

int native_generation_run_stream_select(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result,
    const size_t *selected)
{
    return native_generation_run_stream_lookahead(options, prompt, prompt_count,
        forward, forward_context, prefill, chunk, max_chunk, cancel, cancel_context,
        emit, emit_context, rng, logits, logits_count, output, output_capacity,
        result, selected, NULL, NULL);
}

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
    native_generation_lookahead_finish_fn finish)
{
    if ((chunk && !max_chunk) || (!!start != !!finish)) {
        if (result)
            *result = (native_generation_result){.stop = NATIVE_GENERATION_INVALID,
                .next_position = options ? options->start_position : 0};
        return 0;
    }
    return run_stream(options, prompt, prompt_count, forward, forward_context,
        prefill, chunk, max_chunk, cancel, cancel_context, emit, emit_context,
        rng, logits, logits_count, output, output_capacity, result, selected, start, finish, NULL);
}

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
    native_generation_lookup_stats *stats)
{
    return native_generation_run_prompt_lookup_fast(options, prompt, prompt_count,
        forward, forward_context, prefill, chunk, max_chunk, cancel, cancel_context,
        emit, emit_context, rng, logits, logits_count, output, output_capacity,
        result, verify, draft, rows, width, stats, NULL, NULL, NULL);
}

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
    native_generation_verify_begin_fn begin, native_generation_verify_finish_fn finish)
{
    native_generation_lookup_stats local = {0};
    if (!stats) stats = &local;
    *stats = local;
    native_generation_lookup_commit_stats local_commits = {0};
    if (!commit_stats) commit_stats = &local_commits;
    *commit_stats = local_commits;
    prompt_lookup_state lookup = {.verify = verify, .draft = draft,
        .rows = rows, .width = width, .stats = stats, .commit_stats = commit_stats};
    if (begin && finish) {
        lookup.begin = begin;
        lookup.finish = finish;
    }
    int enabled = options && options->temperature == 0 && options->vocab_size &&
        verify && draft && rows && width > 1 && width <= max_chunk &&
        width <= SIZE_MAX / sizeof(float) / options->vocab_size;
    if (chunk && !max_chunk)
        return native_generation_run_stream_lookahead(options, prompt, prompt_count,
            forward, forward_context, prefill, chunk, max_chunk, cancel, cancel_context,
            emit, emit_context, rng, logits, logits_count, output, output_capacity,
            result, NULL, NULL, NULL);
    return run_stream(options, prompt, prompt_count, forward, forward_context,
        prefill, chunk, max_chunk, cancel, cancel_context, emit, emit_context,
        rng, logits, logits_count, output, output_capacity, result, NULL, NULL,
        NULL, enabled ? &lookup : NULL);
}

int native_generation_run_stream(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result)
{
    return native_generation_run_stream_prefill(options, prompt, prompt_count,
        forward, forward_context, NULL, cancel, cancel_context, emit, emit_context,
        rng, logits, logits_count, output, output_capacity, result);
}

int native_generation_run(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_cancel_fn cancel, void *cancel_context,
    sampling_rng *rng, float *logits, size_t logits_count,
    size_t *output, size_t output_capacity, native_generation_result *result)
{
    return native_generation_run_stream(options, prompt, prompt_count,
        forward, forward_context, cancel, cancel_context, NULL, NULL,
        rng, logits, logits_count, output, output_capacity, result);
}

static double spec_now(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) return 0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t spec_width(const native_spec_stats *stats, size_t limit)
{
    if (!stats->widths[0].samples) return 1;
    for (size_t i = limit; i > 0; --i)
        if (!stats->widths[i-1].samples) return i;
    size_t best = 0;
    for (size_t i = 1; i < limit; ++i) {
        const native_spec_estimate *a = &stats->widths[i];
        const native_spec_estimate *b = &stats->widths[best];
        if (stats->rounds % 8 == 0 ?
            a->last_round < b->last_round :
            a->seconds / a->accepted < b->seconds / b->accepted)
            best = i;
    }
    return best + 1;
}

int native_generation_run_speculative(const native_generation_options *options,
    const size_t *prompt, size_t prompt_count,
    native_generation_forward_fn forward, void *forward_context,
    native_generation_forward_fn prefill,
    native_generation_chunk_fn chunk, size_t max_chunk,
    native_spec_draft_fn draft, void *draft_context,
    native_spec_verify_fn verify, size_t max_width, int schedule,
    float *logits, size_t logits_count, size_t *output, size_t output_capacity,
    native_generation_result *result, native_spec_stats *stats)
{
    native_spec_stats local = {0};
    if (!stats) stats = &local;
    *stats = local;
    if (!result) return 0;
    *result = (native_generation_result){.stop = NATIVE_GENERATION_INVALID,
        .next_position = options ? options->start_position : 0};
    if (!options || options->temperature != 0 || !max_width ||
        max_width > NATIVE_SPEC_MAX_WIDTH || !draft || !verify ||
        schedule < NATIVE_SPEC_FIXED || schedule > NATIVE_SPEC_ADAPTIVE ||
        output_capacity < options->max_new_tokens ||
        prompt_count > SIZE_MAX - options->start_position ||
        (options->max_new_tokens && options->max_new_tokens - 1 >
            SIZE_MAX - options->start_position - prompt_count))
        return 0;
    native_generation_options initial = *options;
    if (initial.max_new_tokens) initial.max_new_tokens = 1;
    if (!native_generation_run_stream_select(&initial, prompt, prompt_count,
            forward, forward_context, prefill, chunk, max_chunk, NULL, NULL,
            NULL, NULL, NULL, logits, logits_count, output, output_capacity,
            result, NULL))
        return 0;
    if (result->stop == NATIVE_GENERATION_EOS) return 1;
    size_t next_width = max_width, serial_steps = 0;
    while (result->generated < options->max_new_tokens) {
        size_t limit = options->max_new_tokens - result->generated;
        if (limit > max_width) limit = max_width;
        size_t width = schedule == NATIVE_SPEC_MEASURED ? spec_width(stats, limit) :
            next_width < limit ? next_width : limit;
        size_t ids[NATIVE_SPEC_MAX_WIDTH], predictions[NATIVE_SPEC_MAX_WIDTH];
        ids[0] = output[result->generated - 1];
        double started = spec_now();
        size_t count = 1, accepted = 0;
        if (width > 1) {
            size_t proposed = draft(draft_context, prompt, prompt_count, output,
                result->generated, result->next_position, ids + 1, width - 1);
            if (proposed < width) {
                for (size_t i = 1; i <= proposed; ++i) {
                    if (ids[i] >= options->vocab_size || is_eos(options, ids[i]))
                        break;
                    ++count;
                }
            }
        }
        if (count > 1) {
            if (!verify(forward_context, ids, count, result->next_position,
                    predictions, &accepted)) {
                ++stats->fallbacks;
                accepted = 0;
            } else if (!accepted || accepted > count) {
                result->stop = NATIVE_GENERATION_FORWARD_ERROR;
                return 0;
            } else {
                for (size_t i = 0; i < accepted; ++i) {
                    if (predictions[i] >= options->vocab_size ||
                        (i+1 < accepted && predictions[i] != ids[i+1])) {
                        result->stop = NATIVE_GENERATION_FORWARD_ERROR;
                        return 0;
                    }
                }
            }
        }
        if (!accepted) {
            int status = forward(forward_context, ids[0], result->next_position,
                logits, options->vocab_size);
            if (status != 1) {
                result->stop = NATIVE_GENERATION_FORWARD_ERROR;
                result->forward_status = status;
                return 0;
            }
            ++result->next_position;
            if (!sampling_next(logits, options->vocab_size, 0, 1, 0,
                    NULL, predictions)) {
                result->stop = NATIVE_GENERATION_SAMPLING_ERROR;
                return 0;
            }
            accepted = 1;
        } else {
            result->next_position += accepted;
        }
        native_spec_estimate *estimate = &stats->widths[width-1];
        double weight = estimate->samples ? 0.25 : 1.0;
        estimate->seconds += weight * (spec_now() - started - estimate->seconds);
        estimate->accepted += weight * ((double)accepted - estimate->accepted);
        ++estimate->samples;
        estimate->last_round = ++stats->rounds;
        if (schedule == NATIVE_SPEC_ADAPTIVE) {
            if (width == 1)
                next_width = ++serial_steps % 4 == 0 && max_width > 1 ? 2 : 1;
            else
                next_width = accepted > 1 ? accepted + 1 : 1;
            if (next_width > max_width) next_width = max_width;
        }
        for (size_t i = 0; i < accepted; ++i) {
            output[result->generated++] = predictions[i];
            if (is_eos(options, predictions[i])) {
                result->stop = NATIVE_GENERATION_EOS;
                return 1;
            }
        }
    }
    result->stop = NATIVE_GENERATION_LENGTH;
    return 1;
}
