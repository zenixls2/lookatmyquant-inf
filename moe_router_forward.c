#include "moe_router_forward.h"
#include "native_ordered_dot.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef NATIVE_MLX_ROUTER
#include "runtime_mlx/native_metal_bridge/bridge.h"

static float *gpu_logits(const moe_router_init *router, const float *hidden,
                         size_t tokens)
{
    size_t h = router->hidden_size, e = router->experts;
    if (!router->gpu_weight || tokens > INT32_MAX || h > INT32_MAX ||
        e > INT32_MAX || e > SIZE_MAX / sizeof(float) / tokens)
        return NULL;
    float *logits = malloc(tokens * e * sizeof(float));
    if (!logits) return NULL;
    int32_t dims[] = {(int32_t)tokens, (int32_t)h};
    lamq_mlx_array *input = NULL, *output = NULL;
    int ok = !lamq_mlx_array_from_host(hidden, tokens * h * sizeof(float),
                    (lamq_mlx_shape){dims, 2, LAMQ_F32}, &input) &&
             !lamq_mlx_array_matmul(input, router->gpu_weight, LAMQ_MLX_GPU,
                                    &output) &&
             !lamq_mlx_array_copy_to_host(output, logits, tokens * e * sizeof(float));
    lamq_mlx_array_destroy(output);
    lamq_mlx_array_destroy(input);
    for (size_t i = 0; ok && i < tokens * e; ++i)
        ok = isfinite(logits[i]);
    if (!ok) {
        free(logits);
        return NULL;
    }
    return logits;
}
#endif

typedef struct {
    float score, biased;
    uint32_t id;
} candidate;

static int compare_candidates(const void *a, const void *b) {
    const candidate *x = a, *y = b;
    if (x->biased > y->biased) return -1;
    if (x->biased < y->biased) return 1;
    return (x->id > y->id) - (x->id < y->id);
}

static float sigmoid(float logit) {
    if (logit >= 0.0f) return 1.0f / (1.0f + expf(-logit));
    float e = expf(logit);
    return e / (1.0f + e);
}

#if defined(__aarch64__) && defined(__clang__) && defined(__OPTIMIZE__)
static float ordered_scalar_dot(const float *x, const float *w, size_t width)
{
#pragma clang fp contract(off)
    float acc = 0.0f;
    for (size_t j = 0; j < width; ++j)
        acc += x[j] * w[j];
    return acc;
}
#endif

int moe_router_forward_trace(const moe_router_init *router, const float *hidden,
                       size_t tokens, uint32_t *ids, float *weights,
                             float *logits_trace, float *scores_trace, float *biased_trace) {
    if (!router || !hidden || !ids || !weights || !tokens) return 0;
    size_t h = router->hidden_size, e = router->experts, k = router->top_k;
    const initialized_tensor *w = &router->router_w, *bias = &router->router_bias;
    if (!h || !e || !k || k > e || e - 1 > UINT32_MAX ||
        h > SIZE_MAX / sizeof(float) / e ||
        h > SIZE_MAX / sizeof(float) / tokens ||
        k > SIZE_MAX / sizeof(float) / tokens ||
        k > SIZE_MAX / sizeof(uint32_t) / tokens ||
        e > SIZE_MAX / sizeof(candidate) ||
        ((logits_trace || scores_trace || biased_trace) && e > SIZE_MAX / sizeof(float) / tokens) ||
        !isfinite(router->route_scale) || fabs(router->route_scale) > FLT_MAX ||
        !w->data || w->rank != 2 || w->shape[0] != e || w->shape[1] != h ||
        w->count != e * h || !bias->data || bias->rank != 1 ||
        bias->shape[0] != e || bias->count != e) return 0;

    for (size_t i = 0; i < e * h; ++i)
        if (!isfinite(w->data[i])) return 0;
    for (size_t i = 0; i < e; ++i)
        if (!isfinite(bias->data[i])) return 0;
    for (size_t i = 0; i < tokens * h; ++i)
        if (!isfinite(hidden[i])) return 0;

    size_t count = tokens * k;
    candidate *scores = malloc(e * sizeof(*scores));
    uint32_t *out_ids = malloc(count * sizeof(*out_ids));
    float *out_weights = malloc(count * sizeof(*out_weights));
    int ok = 0;
#if defined(__aarch64__) && defined(__clang__) && defined(__OPTIMIZE__)
    const char *arm = getenv("NATIVE_ARM_CPU_OPT");
    /* The optimized Clang scalar loop uses separate multiply/add for
     * complete vector groups, but may contract its scalar remainder.
     * Keep the original loop for other widths and debug builds. */
    int ordered_width = h >= 16 && h % 16 == 0;
    int optimized = ordered_width && arm && !strcmp(arm, "1");
    float ordered_logits[4];
#endif
#ifdef NATIVE_MLX_ROUTER
    float *projected = gpu_logits(router, hidden, tokens);
#endif
    if (!scores || !out_ids || !out_weights) goto done;
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t i = 0; i < e; ++i) {
            float logit = 0.0f;
#ifdef NATIVE_MLX_ROUTER
            if (projected)
                logit = projected[t * e + i];
            else
#endif
            {
#if defined(__aarch64__) && defined(__clang__) && defined(__OPTIMIZE__)
                if (optimized && i < e - e % 4) {
                    if (i % 4 == 0)
                        vst1q_f32(ordered_logits, native_ordered_dot4(
                            hidden + t * h, w->data + i * h, h));
                    logit = ordered_logits[i % 4];
                } else if (ordered_width) {
                    logit = ordered_scalar_dot(hidden + t * h, w->data + i * h, h);
                } else
#endif
                for (size_t j = 0; j < h; ++j)
                    logit += hidden[t * h + j] * w->data[i * h + j];
            }
            if (!isfinite(logit)) goto done;
            float score = sigmoid(logit);
            scores[i] = (candidate){score, score + bias->data[i], (uint32_t)i};
            if (logits_trace) logits_trace[t * e + i] = logit;
            if (scores_trace) scores_trace[t * e + i] = score;
            if (biased_trace) biased_trace[t * e + i] = scores[i].biased;
        }
        qsort(scores, e, sizeof(*scores), compare_candidates);
        float total = 0.0f;
        for (size_t i = 0; i < k; ++i) total += scores[i].score;
        for (size_t i = 0; i < k; ++i) {
            out_ids[t * k + i] = scores[i].id;
            out_weights[t * k + i] = (scores[i].score / (total + 1e-20f)) *
                (float)router->route_scale;
        }
    }
    memcpy(ids, out_ids, count * sizeof(*ids));
    memcpy(weights, out_weights, count * sizeof(*weights));
    ok = 1;
done:
#ifdef NATIVE_MLX_ROUTER
    free(projected);
#endif
    free(scores);
    free(out_ids);
    free(out_weights);
    return ok;
}

int moe_router_forward(const moe_router_init *router, const float *hidden,
                       size_t tokens, uint32_t *ids, float *weights) {
    return moe_router_forward_trace(router, hidden, tokens, ids, weights, NULL, NULL, NULL);
}
