#include "native_norm_reference.h"

#include <math.h>
#ifdef NATIVE_SMALL_ROW_REDUCTIONS
#include "native_small_row_reduction.h"
#endif

static int valid_rows(const float *input, size_t rows, size_t width,
    const float *output) {
    return input && output && rows && width &&
        rows <= (SIZE_MAX / sizeof(float)) / width;
}

static float sum_squares(const float *row, size_t width) {
    float sum = 0.0f;
    for (size_t i = 0; i < width; ++i)
        sum += row[i] * row[i];
    return sum;
}

#ifdef NATIVE_RMS_PAIRWISE
/* Match the contiguous float32 NumPy reduction order, with each square
 * rounded before summation. Keep L2 clipping on the existing scalar path. */
static float rounded_square(float x) {
    volatile float square = x * x;
    return square;
}

static float rms_sum_squares(const float *row, size_t width) {
    if (width < 8) {
        float sum = -0.0f;
        for (size_t i = 0; i < width; ++i)
            sum += rounded_square(row[i]);
        return sum;
    }
    if (width <= 128) {
        float lane[8];
        for (size_t i = 0; i < 8; ++i)
            lane[i] = rounded_square(row[i]);
        size_t i = 8;
        for (; i + 7 < width; i += 8)
            for (size_t j = 0; j < 8; ++j)
                lane[j] += rounded_square(row[i + j]);
        float sum = ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
                    ((lane[4] + lane[5]) + (lane[6] + lane[7]));
        for (; i < width; ++i)
            sum += rounded_square(row[i]);
        return sum;
    }
    size_t split = width / 2;
    split -= split % 8;
    return rms_sum_squares(row, split) +
           rms_sum_squares(row + split, width - split);
}
#elif defined(NATIVE_SMALL_ROW_REDUCTIONS)
#define rms_sum_squares native_small_sum_squares
#else
#define rms_sum_squares sum_squares
#endif

int native_rms_norm(const float *input, size_t rows, size_t width,
    const float *weight, float eps, float *output) {
    if (!valid_rows(input, rows, width, output) ||
        !isfinite(eps) || eps <= 0.0f)
        return 0;
    for (size_t r = 0; r < rows; ++r) {
        const float *row = input + r * width;
        float inverse = 1.0f / sqrtf(rms_sum_squares(row, width) / (float)width + eps);
#ifdef NATIVE_SMALL_ROW_REDUCTIONS
        if (weight) {
            for (size_t i = 0; i < width; ++i)
                output[r * width + i] = row[i] * inverse * weight[i];
        } else {
            for (size_t i = 0; i < width; ++i)
                output[r * width + i] = row[i] * inverse;
        }
#else
        for (size_t i = 0; i < width; ++i)
            output[r * width + i] = row[i] * inverse *
                (weight ? weight[i] : 1.0f);
#endif
    }
    return 1;
}

int native_l2_clip(const float *input, size_t rows, size_t width,
    float threshold, float *output) {
    if (!valid_rows(input, rows, width, output) || !isfinite(threshold))
        return 0;
    for (size_t r = 0; r < rows; ++r) {
        const float *row = input + r * width;
        float norm = sqrtf(sum_squares(row, width));
        float scale = fminf(threshold / (norm + 1e-6f), 1.0f);
        for (size_t i = 0; i < width; ++i)
            output[r * width + i] = row[i] * scale;
    }
    return 1;
}

int native_log_scale(const float *input, const int32_t *position_ids,
    size_t positions, size_t heads, size_t width, float alpha,
    int32_t n_floor, float *output) {
    if (!position_ids || !heads || width > SIZE_MAX / heads ||
        !valid_rows(input, positions, heads * width, output) ||
        !isfinite(alpha) || n_floor <= 0)
        return 0;
    size_t stride = heads * width;
    for (size_t p = 0; p < positions; ++p) {
        float ratio = ((float)position_ids[p] + 1.0f) / (float)n_floor;
        float tau = 1.0f + alpha * logf(fmaxf(ratio, 1.0f));
        for (size_t i = 0; i < stride; ++i)
            output[p * stride + i] = input[p * stride + i] * tau;
    }
    return 1;
}

int native_softcap(const float *input, size_t count, float cap, float *output) {
    if (!valid_rows(input, 1, count, output) || !isfinite(cap))
        return 0;
    for (size_t i = 0; i < count; ++i)
        output[i] = cap <= 0.0f ? input[i] : tanhf(input[i] / cap) * cap;
    return 1;
}
