#include "block_attention_residual.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef NATIVE_SMALL_ROW_REDUCTIONS
#include "native_small_row_reduction.h"
#endif

static float inverse_rms(const float *row, size_t hidden, float eps) {
#ifdef NATIVE_SMALL_ROW_REDUCTIONS
    float sum = native_small_sum_squares(row, hidden);
#else
    float sum = 0.0f;
    for (size_t h = 0; h < hidden; ++h)
        sum += row[h] * row[h];
#endif
    return 1.0f / sqrtf(sum / (float)hidden + eps);
}

#ifdef NATIVE_SMALL_ROW_REDUCTIONS
/* Normalize and reduce directly from state storage, avoiding a temporary
 * normalized row. Independent lanes expose SIMD to the compiler. */
static float normalized_dot(const float *query, const float *row,
    size_t hidden, float inverse) {
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
    size_t h = 0;
    for (; hidden - h >= 4; h += 4) {
        a += query[h] * (row[h] * inverse);
        b += query[h + 1] * (row[h + 1] * inverse);
        c += query[h + 2] * (row[h + 2] * inverse);
        d += query[h + 3] * (row[h + 3] * inverse);
    }
    float dot = (a + b) + (c + d);
    for (; h < hidden; ++h)
        dot += query[h] * (row[h] * inverse);
    return dot;
}
#endif

static const float *state_row(const float *blocks, const float *partial,
    size_t state, size_t block_count, size_t token, size_t row_stride,
    size_t hidden) {
    if (state == block_count)
        return partial + token * hidden;
    return blocks + state * row_stride + token * hidden;
}

static int residual(const float *query, const float *blocks,
    const float *partial, size_t queries, size_t block_count, size_t tokens,
    size_t hidden, const float *norm_weight, float norm_eps, float *output,
    int normalized_blocks, int normalized_partial) {
    const size_t max_floats = SIZE_MAX / sizeof(float);
    if (!query || !partial || !output || (!blocks && block_count) ||
        !queries || !tokens || !hidden || hidden > max_floats / tokens ||
        block_count == SIZE_MAX ||
        (norm_weight && (!isfinite(norm_eps) || norm_eps <= 0.0f)))
        return 0;
    size_t row_stride = tokens * hidden;
    size_t states = block_count + 1;
    if (queries > max_floats / row_stride ||
        block_count > max_floats / row_stride || states > max_floats / 2)
        return 0;

    float local[128];
    float *scratch = states <= 64 ? local : malloc(2 * states * sizeof(float));
    if (!scratch)
        return 0;
    float *inverse = scratch;
    float *scores = scratch + states;
    /* Upstream computes H ** -0.5 in Python before casting to float32. */
    float scale = (float)(1.0 / sqrt((double)hidden));

    for (size_t t = 0; t < tokens; ++t) {
        for (size_t s = 0; s < states; ++s) {
            const float *row = state_row(blocks, partial, s, block_count,
                t, row_stride, hidden);
            inverse[s] = (s == block_count ? normalized_partial : normalized_blocks)
                ? 1.0f : inverse_rms(row, hidden, 1e-6f);
        }
        for (size_t q = 0; q < queries; ++q) {
            const float *query_row = query + q * hidden;
            float *out = output + q * row_stride + t * hidden;
            float maximum = -INFINITY;
            for (size_t s = 0; s < states; ++s) {
                const float *row = state_row(blocks, partial, s, block_count,
                    t, row_stride, hidden);
#ifdef NATIVE_SMALL_ROW_REDUCTIONS
                float dot = normalized_dot(query_row, row, hidden, inverse[s]);
#else
                float dot = 0.0f;
                if (s == block_count ? normalized_partial : normalized_blocks) {
                    for (size_t h = 0; h < hidden; ++h)
                        dot += query_row[h] * row[h];
                } else {
                    for (size_t h = 0; h < hidden; ++h)
                        dot += query_row[h] * (row[h] * inverse[s]);
                }
#endif
                scores[s] = dot * scale;
                maximum = fmaxf(maximum, scores[s]);
            }
#ifdef NATIVE_SMALL_ROW_REDUCTIONS
            /* A finite singleton softmax is exactly one. Retain the
             * original path for overflowed scores (including NaN). */
            if (states == 1 && isfinite(scores[0])) {
                const float *row = partial + t * hidden;
                for (size_t h = 0; h < hidden; ++h)
                    out[h] = row[h] * inverse[0] + 0.0f;
                if (norm_weight) {
                    float inv = inverse_rms(out, hidden, norm_eps);
                    for (size_t h = 0; h < hidden; ++h)
                        out[h] = out[h] * inv * norm_weight[h];
                }
                continue;
            }
#endif
            float total = 0.0f;
            for (size_t s = 0; s < states; ++s) {
                scores[s] = expf(scores[s] - maximum);
                total += scores[s];
            }
            for (size_t h = 0; h < hidden; ++h)
                out[h] = 0.0f;
            for (size_t s = 0; s < states; ++s) {
                const float *row = state_row(blocks, partial, s, block_count,
                    t, row_stride, hidden);
                float weight = scores[s] / total;
                if (s == block_count ? normalized_partial : normalized_blocks) {
                    for (size_t h = 0; h < hidden; ++h)
                        out[h] += weight * row[h];
                } else {
                    for (size_t h = 0; h < hidden; ++h)
                        out[h] += weight * (row[h] * inverse[s]);
                }
            }
            if (norm_weight) {
                float inv = inverse_rms(out, hidden, norm_eps);
                for (size_t h = 0; h < hidden; ++h)
                    out[h] = out[h] * inv * norm_weight[h];
            }
        }
    }
    if (scratch != local) free(scratch);
    return 1;
}

int block_attention_residual(const float *query, const float *blocks,
    const float *partial, size_t queries, size_t block_count, size_t tokens,
    size_t hidden, const float *norm_weight, float norm_eps, float *output) {
    return residual(query, blocks, partial, queries, block_count, tokens, hidden,
                    norm_weight, norm_eps, output, 0, 0);
}

void block_attention_normalize(const float *state, size_t tokens, size_t hidden,
    float *output) {
    for (size_t t = 0; t < tokens; ++t) {
        float inv = inverse_rms(state + t * hidden, hidden, 1e-6f);
        for (size_t h = 0; h < hidden; ++h)
            output[t * hidden + h] = state[t * hidden + h] * inv;
    }
}

int block_attention_residual_normalized(const float *query, const float *blocks,
    const float *partial, size_t queries, size_t block_count, size_t tokens,
    size_t hidden, int normalized_partial, const float *norm_weight,
    float norm_eps, float *output) {
    return residual(query, blocks, partial, queries, block_count, tokens, hidden,
                    norm_weight, norm_eps, output, 1, normalized_partial);
}
