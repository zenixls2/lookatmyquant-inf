#ifndef SAMPLING_H
#define SAMPLING_H

#include <stddef.h>
#include <stdint.h>

/* Caller-owned SplitMix64 state; initialize state to any seed (including zero).
 * Separate states allow independently reproducible request streams. */
typedef struct {
    uint64_t state;
} sampling_rng;

/* Mathematical reference: lookatmyquant revision
 * 6170110d7f564f2abc825034d6dbb41894206e17,
 * runtime_mlx/inkling/model.py:logits_to_probs and
 * runtime_mlx/inkling/generate.py:_sample_next.
 *
 * Input is one vocabulary row in token-ID order (already softcapped, if
 * applicable). Finite logits and -INFINITY masks are accepted; at least one
 * finite value is required. Temperature must be finite and nonnegative; zero
 * is greedy. Top-p must be in [0,1]; endpoints disable nucleus filtering.
 * Top-k 0 or >= count disables top-k. Ties favor the lower token index.
 * Apply temperature, top-k, then nucleus filtering and renormalization.
 * Return 1 on success, 0 on invalid input or allocation failure; outputs
 * and RNG state are unchanged on failure. Input/output buffers must not
 * overlap. Probabilities are double precision, with greedy one-hot output.
 * Stochastic sampling consumes one RNG draw even for singleton support;
 * greedy sampling requires no RNG and does not advance it. The RNG and
 * reduction order are independent of upstream MLX. */
int sampling_probabilities(const float *logits, size_t count, double temperature,
    double top_p, size_t top_k, double *probabilities);
int sampling_next(const float *logits, size_t count, double temperature,
    double top_p, size_t top_k, sampling_rng *rng, size_t *token);

#endif
