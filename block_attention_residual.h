#ifndef BLOCK_ATTENTION_RESIDUAL_H
#define BLOCK_ATTENTION_RESIDUAL_H

#include <stddef.h>

/* CPU FP32 BlockAttnRes for a single request, following the mathematical
 * operation shared by upstream fallback and fused fast paths.
 *
 * Contiguous row-major inputs: query [queries, hidden], blocks
 * [block_count, tokens, hidden], partial [tokens, hidden].
 * Output is [queries, tokens, hidden]. blocks may be NULL only when
 * block_count is zero. If norm_weight is non-NULL ([hidden]), apply a
 * weighted RMSNorm to each output row with norm_eps. State normalization
 * always uses 1e-6 independently of norm_eps.
 *
 * All input values must be finite, and buffers must not overlap output.
 * Returns 1 on success; 0 for invalid dimensions/pointers/epsilon or
 * allocation failure, without modifying output. No checkpoint, cache or
 * MLX handles are needed. Floating-point reduction order differs from MLX.
 */
int block_attention_residual(const float *query, const float *blocks,
    const float *partial, size_t queries, size_t block_count, size_t tokens,
    size_t hidden, const float *norm_weight, float norm_eps, float *output);

/* Precompute the exact FP32 state normalization used by BlockAttnRes.
 * Dimensions and buffers must already be validated by the caller. */
void block_attention_normalize(const float *state, size_t tokens, size_t hidden,
    float *output);
/* As above, but blocks have already been normalized; partial may also be
 * normalized when normalized_partial is nonzero. */
int block_attention_residual_normalized(const float *query, const float *blocks,
    const float *partial, size_t queries, size_t block_count, size_t tokens,
    size_t hidden, int normalized_partial, const float *norm_weight,
    float norm_eps, float *output);

#endif
