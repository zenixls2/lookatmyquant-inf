#ifndef FAST_ATTENTION_INIT_H
#define FAST_ATTENTION_INIT_H

#include "attention_init.h"
#include "conv_init.h"
#include <stdint.h>

/* Owned C-contiguous binary16 bit patterns in host byte order. */
typedef struct {
    uint16_t *data;
    size_t shape[2], count;
} fast_attention_tensor;

typedef struct {
    fast_attention_tensor rel_proj_t_f16; /* [rel_extent, d_rel] */
    fast_attention_tensor sink_w_f16;     /* [heads, hidden] */
    fast_attention_tensor k_dyn_pr_f16;   /* [kv_heads * kernel, hidden] */
    fast_attention_tensor v_dyn_pr_f16;   /* same; absent for sliding layers */
    size_t layer_idx;
    int is_sliding;
} fast_attention_state;

/* Derive fast constructor members from the matching already-initialized FP32
 * attention and convolution slices. Requires positive rank-two dimensions,
 * valid counts/buffers and matching layer indices; K/V dimensions must agree
 * and their width must equal sink_w's hidden dimension. For sliding layers,
 * dynamic projections are absent. Zero-initialize dst; failure preserves it,
 * success replaces it. Outputs are independent of inputs. Uses IEEE FP32 to
 * FP16 round-to-nearest-even with NaNs quieted, matching MLX CPU casting.
 * This builds host buffers only, not GPU or inference behavior. */
int fast_attention_init(fast_attention_state *dst, const attention_steering *attention,
                        const initialized_conv_layer *conv);
void fast_attention_free(fast_attention_state *dst);

#endif
