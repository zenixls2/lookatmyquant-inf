#ifndef CONV_INIT_H
#define CONV_INIT_H
#include "checkpoint_store.h"
#include "tensor_init.h"

typedef struct {
    size_t layer_index;
    int is_sliding;
    /* Only the corresponding input norm branch and K/V branch are populated. */
    initialized_tensor in_ln, q_in_ln, k_in_ln, v_in_ln, post_attn_ln;
    initialized_tensor post_attn_conv, post_mlp_conv;
    initialized_tensor k_conv, v_conv;
    initialized_tensor k_dyn_static, k_dyn_proj, v_dyn_static, v_dyn_proj;
} initialized_conv_layer;

/* Construct the specified steering slice as owned contiguous FP32 arrays.
 * The caller supplies the model's actual layer classification and dimensions:
 * hidden, KV channels, KV heads, KV convolution kernel and post-conv kernel.
 * A zero-initialized destination is required; failure preserves it, success
 * replaces it. Does not implement steering overrides or inference. */
int conv_layer_init(initialized_conv_layer *dst, const checkpoint_part *steering,
                    size_t layer, int is_sliding, size_t hidden,
                    size_t kv_channels, size_t kv_heads, size_t kv_kernel,
                    size_t post_kernel);
void conv_layer_free(initialized_conv_layer *layer);
#endif
