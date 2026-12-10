#include "native_gqa_reference.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef NATIVE_MLX_ATTENTION
#include "runtime_mlx/native_metal_bridge/attention.h"
#include "native_gpu_lane.h"
#endif

static int valid_shape(size_t rows, size_t heads, size_t width) {
    return rows && heads && width && heads <= SIZE_MAX / width &&
        rows <= (SIZE_MAX / sizeof(float)) / (heads * width);
}

/* Keep two query heads that share a KV head together. Each accumulator
 * retains the reference's dimension/key order and FP32 arithmetic. */
#define SHORT_GQA_KEYS 128
static void short_gqa(const float *q, const float *k, const float *v,
    const float *relative, const float *sinks, int32_t position,
    size_t heads, size_t keys, size_t repeats, size_t stride, size_t dim,
    size_t extent, int32_t start, size_t window, float *output) {
    const float scale = (float)(1.0 / sqrt((double)dim));
    for (size_t h = 0; h < heads; h += 2) {
        const float *q0 = q + h * dim, *q1 = q0 + dim;
        const float *rel0 = relative + h * extent, *rel1 = rel0 + extent;
        const size_t offset = (h / repeats) * stride * dim;
        float scores0[SHORT_GQA_KEYS], scores1[SHORT_GQA_KEYS];
        float max0 = sinks[h], max1 = sinks[h+1];
        for (size_t j = 0; j < keys; ++j) {
            int64_t distance = (int64_t)position - start - (int64_t)j;
            float score0 = -1e9f, score1 = -1e9f;
            if (distance >= 0 && (!window || (size_t)distance < window)) {
                const float *kr = k + offset + j * dim;
                float dot0 = 0.0f, dot1 = 0.0f;
                for (size_t d = 0; d < dim; ++d) {
                    float key = kr[d];
                    dot0 += q0[d] * key;
                    dot1 += q1[d] * key;
                }
                score0 = dot0 * scale;
                score1 = dot1 * scale;
                if ((size_t)distance < extent) {
                    score0 += rel0[distance];
                    score1 += rel1[distance];
                }
            }
            scores0[j] = score0;
            scores1[j] = score1;
            max0 = fmaxf(max0, score0);
            max1 = fmaxf(max1, score1);
        }
        float total0 = expf(sinks[h] - max0);
        float total1 = expf(sinks[h+1] - max1);
        for (size_t j = 0; j < keys; ++j) {
            scores0[j] = expf(scores0[j] - max0);
            scores1[j] = expf(scores1[j] - max1);
            total0 += scores0[j];
            total1 += scores1[j];
        }
        float *out0 = output + h * dim, *out1 = out0 + dim;
        for (size_t d = 0; d < dim; ++d) out0[d] = out1[d] = 0.0f;
        for (size_t j = 0; j < keys; ++j) {
            const float *vr = v + offset + j * dim;
            float prob0 = scores0[j] / total0, prob1 = scores1[j] / total1;
            for (size_t d = 0; d < dim; ++d) {
                float value = vr[d];
                out0[d] += prob0 * value;
                out1[d] += prob1 * value;
            }
        }
    }
}

int native_gqa_attention(const float *q, const float *k, const float *v,
    const float *relative_logits, const float *sink_logits,
    const int32_t *query_positions, size_t query_tokens, size_t query_heads,
    size_t kv_tokens, size_t kv_heads, size_t kv_stride, size_t head_dim,
    size_t rel_extent, int32_t kv_start, size_t window, float *output) {
    if (!q || !k || !v || !relative_logits || !sink_logits ||
        !query_positions || !output ||
        !valid_shape(query_tokens, query_heads, head_dim) ||
        !valid_shape(query_tokens, query_heads, rel_extent) ||
        !valid_shape(kv_stride, kv_heads, head_dim) ||
        query_heads % kv_heads || !kv_tokens || kv_tokens > kv_stride ||
        kv_start < 0 || kv_tokens - 1 > (size_t)(INT32_MAX - kv_start))
        return 0;
    for (size_t t = 0; t < query_tokens; ++t)
        if (query_positions[t] < 0)
            return 0;

#ifdef NATIVE_MLX_ATTENTION
    if (native_mlx_attention_enabled())
        return NATIVE_GPU_STAGE(GPU_LINEAR, native_mlx_gqa_attention(q, k, v, relative_logits, sink_logits,
        query_positions, query_tokens, query_heads, kv_tokens, kv_heads,
        kv_stride, head_dim, rel_extent, kv_start, window, output));
#endif
    const char *short_mode = getenv("NATIVE_SHORT_GQA");
    const size_t grouped_repeats = query_heads / kv_heads;
    if (short_mode && !strcmp(short_mode, "1") && query_tokens == 1 &&
        kv_tokens <= SHORT_GQA_KEYS && grouped_repeats % 2 == 0) {
        short_gqa(q, k, v, relative_logits, sink_logits, query_positions[0],
            query_heads, kv_tokens, grouped_repeats, kv_stride, head_dim,
            rel_extent, kv_start, window, output);
        return 1;
    }
    float *scores = malloc(kv_tokens * sizeof(float));
    if (!scores)
        return 0;
    /* Upstream computes D ** -0.5 in Python before casting to float32. */
    const float scale = (float)(1.0 / sqrt((double)head_dim));
    const size_t repeats = query_heads / kv_heads;

    for (size_t t = 0; t < query_tokens; ++t) {
        for (size_t h = 0; h < query_heads; ++h) {
            size_t row = t * query_heads + h;
            const float *qr = q + row * head_dim;
            const float *rel = relative_logits + row * rel_extent;
            size_t kv_offset = (h / repeats) * kv_stride * head_dim;
            float sink = sink_logits[row];
            float maximum = sink;

            for (size_t j = 0; j < kv_tokens; ++j) {
                int64_t distance = (int64_t)query_positions[t] - kv_start -
                    (int64_t)j;
                // Match upstream's finite mask sentinel.
                float score = -1e9f;
                if (distance >= 0 && (!window || (size_t)distance < window)) {
                    const float *kr = k + kv_offset + j * head_dim;
                    float dot = 0.0f;
                    for (size_t d = 0; d < head_dim; ++d)
                        dot += qr[d] * kr[d];
                    score = dot * scale;
                    if ((size_t)distance < rel_extent)
                        score += rel[distance];
                }
                scores[j] = score;
                maximum = fmaxf(maximum, score);
            }

            float total = expf(sink - maximum);
            for (size_t j = 0; j < kv_tokens; ++j) {
                scores[j] = expf(scores[j] - maximum);
                total += scores[j];
            }
            float *out = output + row * head_dim;
            for (size_t d = 0; d < head_dim; ++d)
                out[d] = 0.0f;
            for (size_t j = 0; j < kv_tokens; ++j) {
                const float *vr = v + kv_offset + j * head_dim;
                float prob = scores[j] / total;
                for (size_t d = 0; d < head_dim; ++d)
                    out[d] += prob * vr[d];
            }
        }
    }
    free(scores);
    return 1;
}
