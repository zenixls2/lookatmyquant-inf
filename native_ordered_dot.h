#ifndef NATIVE_ORDERED_DOT_H
#define NATIVE_ORDERED_DOT_H

#if defined(__aarch64__)
#include <arm_neon.h>
#include <stddef.h>

/* Four row dot products (width must be a multiple of four), retaining each
 * row's scalar FP32 accumulation order.
 * Vectorize across rows rather than reducing across the hidden dimension:
 * even near-tied router logits must select the same experts. */
static inline float32x4_t native_ordered_dot4(const float *x, const float *w,
                                              size_t width)
{
    float32x4_t acc = vdupq_n_f32(0);
    for (size_t i = 0; i < width; i += 4) {
        float32x4_t input = vld1q_f32(x + i);
        float32x4_t a = vmulq_f32(input, vld1q_f32(w + i));
        float32x4_t b = vmulq_f32(input, vld1q_f32(w + width + i));
        float32x4_t c = vmulq_f32(input, vld1q_f32(w + 2 * width + i));
        float32x4_t d = vmulq_f32(input, vld1q_f32(w + 3 * width + i));
        float32x4_t ab0 = vzip1q_f32(a, b), ab1 = vzip2q_f32(a, b);
        float32x4_t cd0 = vzip1q_f32(c, d), cd1 = vzip2q_f32(c, d);
        acc = vaddq_f32(acc, vcombine_f32(vget_low_f32(ab0), vget_low_f32(cd0)));
        acc = vaddq_f32(acc, vcombine_f32(vget_high_f32(ab0), vget_high_f32(cd0)));
        acc = vaddq_f32(acc, vcombine_f32(vget_low_f32(ab1), vget_low_f32(cd1)));
        acc = vaddq_f32(acc, vcombine_f32(vget_high_f32(ab1), vget_high_f32(cd1)));
    }
    return acc;
}
#endif
#endif
