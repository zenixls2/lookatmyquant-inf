#include "message_gate_forward.h"
#include "native_norm_reference.h"
#include "tensor_numeric.h"
#include "native_gpu_lane.h"
#ifdef NATIVE_GATE_METAL
#include "message_gate_metal.h"
#endif
#ifdef NATIVE_MLX_GATE
#include "runtime_mlx/native_metal_bridge/bridge.h"
#include <limits.h>
#ifdef NATIVE_GATE_FP32
#include "runtime_mlx/native_fallback_gate_binding/binding.h"
#endif
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(NATIVE_GATE_FP32) && defined(NATIVE_GATE_DOUBLE_ACCUM)
#error "NATIVE_GATE_FP32 is incompatible with NATIVE_GATE_DOUBLE_ACCUM"
#endif

#ifndef NATIVE_GATE_FP32
/* MLX CPU BF16 cast: round to nearest, ties to even. */
static float bf16_round(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    if (isnan(x)) bits = UINT32_C(0x7fc00000);
    else bits = (bits + UINT32_C(0x7fff) + ((bits >> 16) & 1u)) &
                UINT32_C(0xffff0000);
    memcpy(&x, &bits, sizeof(x));
    return x;
}
#endif

static int valid_tensor(const message_gate_tensor *w, size_t rows, size_t cols) {
    return w->data && rows && cols && rows <= SIZE_MAX / sizeof(float) / cols &&
           w->shape[0] == rows && w->shape[1] == cols && w->count == rows * cols;
}

static const message_gate_weights *select_gate(const message_gate_state *state,
                                                message_gate_kind kind) {
    if (!state || state->is_loop != 1) return NULL;
    switch (kind) {
        case MESSAGE_GATE_Q: return &state->q;
        case MESSAGE_GATE_K: return &state->k;
        case MESSAGE_GATE_V: return &state->v;
        case MESSAGE_GATE_MLP: return &state->mlp;
        default: return NULL;
    }
}

static float project(const float *x, const float *w, size_t cols, size_t tokens) {
#ifdef NATIVE_GATE_DOUBLE_ACCUM
    /* BF16 operands are represented exactly as floats. Accumulate their
     * products in double, then retain the existing FP32/BF16 cast rules. */
    double accumulator = 0.0;
    for (size_t j = 0; j < cols; ++j)
        accumulator += (double)x[j] * (double)w[j];
    float sum = (float)accumulator;
#else
    float sum = 0.0f;
    for (size_t j = 0; j < cols; ++j) sum += x[j] * w[j];
#endif
#ifdef NATIVE_GATE_FP32
    (void)tokens;
    return sum;
#else
    /* MLX's CPU matrix-vector path uses the explicit BF16 cast rule;
     * its matrix-matrix path rounds exact midpoints away from zero. */
    if (tokens == 1) return bf16_round(sum);
    uint32_t bits;
    memcpy(&bits, &sum, sizeof(bits));
    if (isnan(sum)) bits = UINT32_C(0x7fc00000);
    else bits = (bits + UINT32_C(0x8000)) & UINT32_C(0xffff0000);
    memcpy(&sum, &bits, sizeof(sum));
    return sum;
#endif
}

int message_gate_forward_trace(const message_gate_state *state, message_gate_kind kind,
                         const float *hidden, const float *message,
                         size_t tokens, float *output, float *cat_trace, float *down_trace,
                               float *forget_trace, float *message_trace) {
    const message_gate_weights *w = select_gate(state, kind);
    if (!w) return 0;
    size_t h = w->forget_proj.shape[0], r = w->down_proj.shape[0];
    if (!h || h > SIZE_MAX / 2 ||
        !valid_tensor(&w->down_proj, r, 2 * h) ||
        !valid_tensor(&w->forget_proj, h, r) ||
        !valid_tensor(&w->message_proj, h, r) ||
        tokens > SIZE_MAX / sizeof(float) / h ||
        (cat_trace && tokens > SIZE_MAX / sizeof(float) / (2 * h)) ||
        (down_trace && tokens > SIZE_MAX / sizeof(float) / r)) return 0;
    if (!tokens) return 1;
    if (!hidden || !message || !output) return 0;

    float *cat = malloc(2 * h * sizeof(float));
    float *g = malloc(r * sizeof(float));
    float *down = malloc(w->down_proj.count * sizeof(float));
    float *forget = malloc(w->forget_proj.count * sizeof(float));
    float *msg = malloc(w->message_proj.count * sizeof(float));
    int ok = 0;
    if (!cat || !g || !down || !forget || !msg) goto done;
    tensor_bf16_to_f32(w->down_proj.data, down, w->down_proj.count);
    tensor_bf16_to_f32(w->forget_proj.data, forget, w->forget_proj.count);
    tensor_bf16_to_f32(w->message_proj.data, msg, w->message_proj.count);

    for (size_t t = 0; t < tokens; ++t) {
        const float *x = hidden + t * h;
        const float *m = message + t * h;
        native_rms_norm(x, 1, h, NULL, 1e-6f, cat);
        native_rms_norm(m, 1, h, NULL, 1e-6f, cat + h);
#ifndef NATIVE_GATE_FP32
        for (size_t j = 0; j < 2 * h; ++j) cat[j] = bf16_round(cat[j]);
#endif
        for (size_t j = 0; j < r; ++j)
            g[j] = project(cat, down + j * 2 * h, 2 * h, tokens);
        if (cat_trace) memcpy(cat_trace + t * 2 * h, cat, 2 * h * sizeof(float));
        if (down_trace) memcpy(down_trace + t * r, g, r * sizeof(float));
        for (size_t j = 0; j < h; ++j) {
            float forget_raw = project(g, forget + j * r, r, tokens);
            float message_raw = project(g, msg + j * r, r, tokens);
            if (forget_trace) forget_trace[t * h + j] = forget_raw;
            if (message_trace) message_trace[t * h + j] = message_raw;
            float fg = tanhf(forget_raw);
            float mg = tanhf(message_raw);
            output[t * h + j] = (1.0f - fg) * x[j] + mg * m[j];
        }
    }
    ok = 1;
done:
    free(cat);
    free(g);
    free(down);
    free(forget);
    free(msg);
    return ok;
}

#if defined(NATIVE_MLX_GATE) && defined(NATIVE_GATE_FP32)
int message_gate_forward_bound(const message_gate_state *state, message_gate_kind kind,
                         const float *hidden, const float *message,
                         size_t tokens, float *output,
                         const lamq_mlx_fallback_gate_binding *binding) {
#else
int message_gate_forward(const message_gate_state *state, message_gate_kind kind,
                         const float *hidden, const float *message,
                         size_t tokens, float *output) {
#endif
#ifdef NATIVE_MLX_GATE
    const message_gate_weights *w = select_gate(state, kind);
    if (!w) return 0;
    size_t h = w->forget_proj.shape[0], r = w->down_proj.shape[0];
    if (!h || h > INT32_MAX / 2 || r > INT32_MAX || tokens > INT32_MAX ||
        !valid_tensor(&w->down_proj, r, 2 * h) ||
        !valid_tensor(&w->forget_proj, h, r) ||
        !valid_tensor(&w->message_proj, h, r) ||
        tokens > SIZE_MAX / sizeof(float) / h) return 0;
    if (!tokens) return 1;
    if (!hidden || !message || !output) return 0;

    int32_t input_dims[] = {(int32_t)tokens, (int32_t)h};
    int32_t down_dims[] = {(int32_t)r, (int32_t)(2 * h)};
    int32_t up_dims[] = {(int32_t)h, (int32_t)r};
    lamq_mlx_shape input_shape = {input_dims, 2, LAMQ_F32};
    lamq_mlx_shape down_shape = {down_dims, 2, LAMQ_BF16};
    lamq_mlx_shape up_shape = {up_dims, 2, LAMQ_BF16};
    size_t bytes = tokens * h * sizeof(float);
    lamq_mlx_array *x = NULL, *m = NULL, *down = NULL, *forget = NULL;
    lamq_mlx_array *msg = NULL, *result = NULL, *contiguous = NULL;
    int ok = 0;
#ifdef NATIVE_GATE_FP32
    if (binding) {
        lamq_fallback_gate_metadata metadata;
        if (!lamq_mlx_fallback_gate_binding_metadata(binding, &metadata) ||
            metadata.layer_idx != state->layer_idx || metadata.is_loop != 1) return 0;
        down = lamq_mlx_fallback_gate_binding_array(binding, (lamq_fallback_gate_id)kind, LAMQ_FALLBACK_DOWN);
        forget = lamq_mlx_fallback_gate_binding_array(binding, (lamq_fallback_gate_id)kind, LAMQ_FALLBACK_FORGET);
        msg = lamq_mlx_fallback_gate_binding_array(binding, (lamq_fallback_gate_id)kind, LAMQ_FALLBACK_MESSAGE);
        if (!down || !forget || !msg) return 0;
    }
#ifdef NATIVE_GATE_METAL
    if (message_gate_metal_enabled())
        return message_gate_metal_forward(w, hidden, message, tokens, output);
#endif
#endif
    if (lamq_mlx_array_from_host(hidden, bytes, input_shape, &x) ||
        lamq_mlx_array_from_host(message, bytes, input_shape, &m)) goto done;
#ifdef NATIVE_GATE_FP32
    if (!binding)
#endif
    {
        if (lamq_mlx_array_from_host(w->down_proj.data,
            w->down_proj.count * sizeof(uint16_t), down_shape, &down) ||
        lamq_mlx_array_from_host(w->forget_proj.data,
            w->forget_proj.count * sizeof(uint16_t), up_shape, &forget) ||
        lamq_mlx_array_from_host(w->message_proj.data,
            w->message_proj.count * sizeof(uint16_t), up_shape, &msg)) goto done;
    }
    ok =
#ifdef NATIVE_GATE_FP32
         !lamq_mlx_array_message_gate_fp32(x, m, down, forget, msg, LAMQ_MLX_GPU, &result) &&
#else
         !lamq_mlx_array_message_gate(x, m, down, forget, msg, LAMQ_MLX_GPU, &result) &&
#endif
        !lamq_mlx_array_contiguous(result, LAMQ_MLX_GPU, &contiguous);
    if (!ok) goto done;
#ifdef NATIVE_GPU_PIPELINE
    const lamq_mlx_array *results[] = {contiguous};
    GPU_TIMER(sync);
    ok = !lamq_mlx_array_eval(results, 1);
    GPU_RECORD(GPU_GATE, GPU_SYNC, sync);
    if (!ok) goto done;
#endif
    GPU_TIMER(readback);
    ok = !lamq_mlx_array_copy_to_host(contiguous, output, bytes);
    GPU_RECORD(GPU_GATE, GPU_READBACK, readback);
done:
    lamq_mlx_array_destroy(contiguous);
    lamq_mlx_array_destroy(result);
#ifdef NATIVE_GATE_FP32
    if (!binding)
#endif
    {
        lamq_mlx_array_destroy(msg);
        lamq_mlx_array_destroy(forget);
        lamq_mlx_array_destroy(down);
    }
    lamq_mlx_array_destroy(m);
    lamq_mlx_array_destroy(x);
    return ok;
#else
    return message_gate_forward_trace(state, kind, hidden, message, tokens, output,
                                      NULL, NULL, NULL, NULL);
#endif
}

#if defined(NATIVE_MLX_GATE) && defined(NATIVE_GATE_FP32)
int message_gate_forward(const message_gate_state *state, message_gate_kind kind,
                         const float *hidden, const float *message,
                         size_t tokens, float *output) {
    return message_gate_forward_bound(state, kind, hidden, message, tokens, output, NULL);
}
#endif
