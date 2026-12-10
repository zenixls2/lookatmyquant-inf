#include "conv_forward.h"
#include "native_ordered_dot.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
static int arm_enabled(void)
{
    const char *value = getenv("NATIVE_ARM_CPU_OPT");
    return value && !strcmp(value, "1");
}
#endif

static int matrix_matches(const initialized_tensor *w, size_t rows, size_t cols)
{
    return w && w->data && rows && cols && rows <= SIZE_MAX / sizeof(float) / cols &&
           w->rank == 2 && w->shape[0] == rows && w->shape[1] == cols &&
           w->count == rows * cols;
}

static int valid_input(const conv_history *h, const initialized_tensor *w,
                       const float *x, size_t tokens, int commit, float *out)
{
    return h && h->batch == 1 && h->max_chunk && x && out && tokens &&
           (commit == 0 || commit == 1) &&
           matrix_matches(w, h->kernel, h->channels) &&
           tokens <= SIZE_MAX / sizeof(float) / h->channels;
}

kv_slab_status short_conv_forward_add(conv_history *history,
                                  const initialized_tensor *weights,
                                  const float *x, size_t tokens, int commit,
                                  const float *residual, float *out)
{
    if (!valid_input(history, weights, x, tokens, commit, out))
        return KV_SLAB_INVALID;
    size_t channels = history->channels, kernel = history->kernel;
    conv_history_view view;
    kv_slab_status status = conv_history_append(history, x,
        tokens * channels * sizeof(float), tokens, commit, &view);
    if (status != KV_SLAB_OK)
        return status;
    const float *ctx = (const float *)view.data;
    const float scale = (float)(1.0 / sqrt((double)kernel + 1.0));
    for (size_t t = 0; t < tokens; ++t) {
        size_t c = 0;
#if defined(__aarch64__)
        if (arm_enabled()) {
            for (; c+4 <= channels; c += 4) {
                float32x4_t acc = vdupq_n_f32(0);
                for (size_t k = 0; k < kernel; ++k)
                    acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(ctx+(t+k)*channels+c),
                                                  vld1q_f32(weights->data+k*channels+c)));
                float32x4_t value = vmulq_n_f32(
                    vaddq_f32(acc,vld1q_f32(x+t*channels+c)),scale);
                if (residual)
                    value = vaddq_f32(value, vld1q_f32(residual+t*channels+c));
                vst1q_f32(out+t*channels+c, value);
            }
        }
#endif
        for (; c < channels; ++c) {
            float acc = 0;
            for (size_t k = 0; k < kernel; ++k)
                acc += ctx[(t + k) * channels + c] * weights->data[k * channels + c];
            size_t index = t * channels + c;
            float value = (acc + x[index]) * scale;
            if (residual)
                value += residual[index];
            out[index] = value;
        }
    }
    return KV_SLAB_OK;
}

kv_slab_status short_conv_forward(conv_history *history,
                                  const initialized_tensor *weights,
                                  const float *x, size_t tokens, int commit,
                                  float *out)
{
    return short_conv_forward_add(history, weights, x, tokens, commit, NULL, out);
}

kv_slab_status dynamic_short_conv_forward(conv_history *history,
                                          const initialized_tensor *static_weights,
                                          const initialized_tensor *projection,
                                          size_t heads, const float *x,
                                          const float *dyn_in, size_t tokens,
                                          int commit, float *out)
{
    if (!valid_input(history, static_weights, x, tokens, commit, out) ||
        !heads || history->channels % heads || !dyn_in || !projection ||
        heads > SIZE_MAX / history->kernel)
        return KV_SLAB_INVALID;
    size_t channels = history->channels, kernel = history->kernel;
    size_t hidden = projection->shape[1], rows = heads * kernel;
    if (!matrix_matches(projection, rows, hidden) ||
        tokens > SIZE_MAX / sizeof(float) / hidden)
        return KV_SLAB_INVALID;
    if (tokens > history->max_chunk)
        return KV_SLAB_LIMIT;
    float local[256];
    float *dyn = rows <= 256 ? local : malloc(rows * sizeof(float));
    if (!dyn)
        return KV_SLAB_NO_MEMORY;
    conv_history_view view;
    kv_slab_status status = conv_history_append(history, x,
        tokens * channels * sizeof(float), tokens, commit, &view);
    if (status != KV_SLAB_OK) {
        if (dyn != local) free(dyn);
        return status;
    }
    const float *ctx = (const float *)view.data;
    const float scale = (float)(1.0 / sqrt(2.0 * (double)kernel + 1.0));
    size_t head_dim = channels / heads;
#if defined(__aarch64__)
    int optimized = arm_enabled();
#endif
    for (size_t t = 0; t < tokens; ++t) {
        size_t r = 0;
#if defined(__aarch64__)
        if (optimized && hidden % 16 == 0)
            for (; rows - r >= 4; r += 4)
                vst1q_f32(dyn + r, native_ordered_dot4(dyn_in + t * hidden,
                    projection->data + r * hidden, hidden));
#endif
        for (; r < rows; ++r) {
            float acc = 0;
            for (size_t i = 0; i < hidden; ++i)
                acc += dyn_in[t * hidden + i] * projection->data[r * hidden + i];
            dyn[r] = acc;
        }
        size_t c = 0;
#if defined(__aarch64__)
        if (optimized && head_dim % 4 == 0) {
            for (; c+4 <= channels; c += 4) {
                float32x4_t acc = vdupq_n_f32(0);
                const float *head = dyn+(c/head_dim)*kernel;
                for (size_t k = 0; k < kernel; ++k) {
                    float32x4_t w = vaddq_f32(vld1q_f32(static_weights->data+k*channels+c),
                                             vdupq_n_f32(head[k]));
                    acc = vaddq_f32(acc,vmulq_f32(vld1q_f32(ctx+(t+kernel-1-k)*channels+c),w));
                }
                vst1q_f32(out+t*channels+c,vmulq_n_f32(
                    vaddq_f32(acc,vld1q_f32(x+t*channels+c)),scale));
            }
        }
#endif
        for (; c < channels; ++c) {
            float acc = 0;
            for (size_t k = 0; k < kernel; ++k) {
                float w = static_weights->data[k * channels + c] +
                          dyn[(c / head_dim) * kernel + k];
                acc += ctx[(t + kernel - 1 - k) * channels + c] * w;
            }
            out[t * channels + c] = (acc + x[t * channels + c]) * scale;
        }
    }
    if (dyn != local) free(dyn);
    return KV_SLAB_OK;
}
