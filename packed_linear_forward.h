#ifndef PACKED_LINEAR_FORWARD_H
#define PACKED_LINEAR_FORWARD_H

#include "linear_init.h"
#include <stdint.h>

/* Decode one scaled row in rotated coordinates. LM uses g=0, K=2^k;
 * trellis uses g>0, K entries of g floats each. Codes contain n*k bits
 * (LM bytes or trellis uint32 words, serialized with the specified endian).
 * Caller supplies n floats in dst. No allocation; returns 1 on success. */
int packed_row_decode(const void *codes, size_t n, size_t k, size_t g,
                      size_t K, uint32_t hash_mult, int little_endian,
                      const float *table, float scale, float *dst);

/* Normalized Sylvester/Paley transform matching upstream RHT. Forward
 * applies signs before H; inverse applies signs after H^T. Exact aliasing
 * src==dst is supported. Other overlaps are not supported. */
int packed_rotation(float *dst, const float *src, const float *signs,
                    size_t n, int inverse);

/* Contiguous FP32 [tokens,n] -> [tokens,m], non-overlapping buffers.
 * Borrows initialized host state; allocates only row/vector/LUT scratch.
 * Returns 1 on success, 0 for invalid layout or allocation failure. */
int packed_linear_forward(const initialized_linear *linear, const float *x,
                          size_t tokens, float *y);
#endif
