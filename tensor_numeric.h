#ifndef TENSOR_NUMERIC_H
#define TENSOR_NUMERIC_H
#include <stddef.h>
#include <stdint.h>

/* Decode host-order IEEE binary16 words into caller-owned float storage.
 * Buffers must not overlap. Returns zero on success, -1 for null buffers
 * when count is nonzero. No allocation or model-specific interpretation. */
int tensor_f16_to_f32(const uint16_t *src, float *dst, size_t count);
/* BF16 payload bits are preserved, including NaN payload and sign. */
int tensor_bf16_to_f32(const uint16_t *src, float *dst, size_t count);
/* Same buffer contract for signed and unsigned 8-bit integers. */
int tensor_i8_to_f32(const int8_t *src, float *dst, size_t count);
int tensor_u8_to_f32(const uint8_t *src, float *dst, size_t count);
#endif
