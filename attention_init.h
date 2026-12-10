#ifndef ATTENTION_INIT_H
#define ATTENTION_INIT_H

#include "checkpoint_store.h"
#include "tensor_init.h"

/* Owned FP32 steering subset of PackedDecoderLayer, not a decoder. */
typedef struct {
    initialized_tensor attn_in_q; /* optional: [hidden] or [3, hidden] */
    initialized_tensor mlp_in_q;  /* [hidden] */
    initialized_tensor q_scale;   /* [heads, head_dim] */
    initialized_tensor rel_scale; /* [heads, d_rel] */
    initialized_tensor rel_proj;  /* [d_rel, rel_extent] */
    initialized_tensor sink_w;    /* [heads, hidden] */
    int has_attn_in_q;
    size_t layer_idx;
} attention_steering;

/* Read little-endian SafeTensors steering; sizes must be positive. Accepted
 * source dtypes are BF16, F16, F32, I8 and U8. Shape checks deliberately
 * restrict the more permissive Python constructor. Both observed optional
 * query shapes are accepted independently of local/global classification.
 * Zero-initialize dst; success returns 1 and replaces it, failure returns 0
 * and preserves it. Output owns its buffers, independent of steering. */
int attention_steering_init(attention_steering *dst, const checkpoint_part *steering,
                            size_t layer_idx, size_t hidden, size_t heads,
                            size_t head_dim, size_t d_rel, size_t rel_extent);
void attention_steering_free(attention_steering *dst);

#endif
