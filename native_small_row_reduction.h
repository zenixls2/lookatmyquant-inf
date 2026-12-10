#ifndef NATIVE_SMALL_ROW_REDUCTION_H
#define NATIVE_SMALL_ROW_REDUCTION_H

#include <stddef.h>

/* Independent accumulators permit SIMD without global fast-math. The
 * reduction order changes, but the square and accumulation stay in FP32. */
static inline float native_small_sum_squares(const float *row, size_t width) {
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
    size_t i = 0;
    for (; width - i >= 4; i += 4) {
        a += row[i] * row[i];
        b += row[i + 1] * row[i + 1];
        c += row[i + 2] * row[i + 2];
        d += row[i + 3] * row[i + 3];
    }
    float sum = (a + b) + (c + d);
    for (; i < width; ++i)
        sum += row[i] * row[i];
    return sum;
}

#endif
