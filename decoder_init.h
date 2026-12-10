#ifndef DECODER_INIT_H
#define DECODER_INIT_H

#include "checkpoint_store.h"
#include "tensor_init.h"

/* Owned FP32 subset of PackedDecoderLayer steering state, not a decoder.
 * Absent branch-specific members have data == NULL and count == 0. */
typedef struct {
    initialized_tensor in_ln;
    initialized_tensor q_in_ln, k_in_ln, v_in_ln, qkv_in_ln;
    initialized_tensor post_attn_ln;
    size_t layer_idx;
    int is_sliding, fast;
} decoder_norms;

/* steering must be a checkpoint_part loaded from a SafeTensors file (whose
 * payload is little endian). hidden_size must be positive; each required
 * tensor must be rank one of that length and BF16, F16, F32, I8, or U8.
 * fast and is_sliding must be 0 or 1. Mirrors the constructor's float32
 * casts and, for a fast non-sliding layer, stack([q,k,v], axis=0).
 * Zero-initialize dst before first use. Returns 1 on success, 0 on failure;
 * failure preserves dst. The result owns its storage independently of part. */
int decoder_norms_init(decoder_norms *dst, const checkpoint_part *steering,
                       size_t layer_idx, size_t hidden_size,
                       int is_sliding, int fast);
void decoder_norms_free(decoder_norms *dst);

#endif
