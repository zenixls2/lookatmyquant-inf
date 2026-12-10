#include "tensor_numeric.h"
#include <float.h>
#include <string.h>

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "IEEE binary32 float required");

int tensor_f16_to_f32(const uint16_t *src, float *dst, size_t count) {
    if (count && (!src || !dst)) return -1;
    for (size_t i = 0; i < count; ++i) {
        uint32_t h = src[i];
        uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 31u;
        uint32_t frac = h & 1023u;
        uint32_t bits = sign;
        if (exp == 31) {
            bits |= 0x7f800000u | (frac << 13);
        } else if (exp) {
            bits |= ((exp + 112u) << 23) | (frac << 13);
        } else if (frac) {
            uint32_t e = 113;
            while (!(frac & 1024u)) {
                frac <<= 1;
                --e;
            }
            bits |= (e << 23) | ((frac & 1023u) << 13);
        }
        memcpy(&dst[i], &bits, sizeof(bits));
    }
    return 0;
}

int tensor_bf16_to_f32(const uint16_t *src, float *dst, size_t count) {
    if (count && (!src || !dst)) return -1;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits = (uint32_t)src[i] << 16;
        memcpy(&dst[i], &bits, sizeof(bits));
    }
    return 0;
}

int tensor_i8_to_f32(const int8_t *src, float *dst, size_t count) {
    if (count && (!src || !dst)) return -1;
    for (size_t i = 0; i < count; ++i) dst[i] = (float)src[i];
    return 0;
}

int tensor_u8_to_f32(const uint8_t *src, float *dst, size_t count) {
    if (count && (!src || !dst)) return -1;
    for (size_t i = 0; i < count; ++i) dst[i] = (float)src[i];
    return 0;
}
