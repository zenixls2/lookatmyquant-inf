#ifndef CONV_FORWARD_H
#define CONV_FORWARD_H

#include "tensor_init.h"
#include "native_inference_cache.h"

/* Batch-one CPU FP32 reference. x and out are [tokens, channels].
 * Pass an initialized_conv_layer's k_conv, v_conv, post_attn_conv or
 * post_mlp_conv as weights [kernel, channels] (oldest tap first).
 * history must be configured for batch=1, matching channels and kernel.
 * commit=0 evaluates without advancing the persistent history.
 * Buffers must not overlap each other, weights or history storage.
 * Failure preserves output and history. Nonfinite values propagate as
 * in upstream arithmetic. No checkpoint or MLX access. */
kv_slab_status short_conv_forward(conv_history *history,
                                  const initialized_tensor *weights,
                                  const float *x, size_t tokens, int commit,
                                  float *out);

/* As above, optionally add a separate [tokens, channels] residual after
 * the convolution and its scaling, without materializing a second output. */
kv_slab_status short_conv_forward_add(conv_history *history,
                                      const initialized_tensor *weights,
                                      const float *x, size_t tokens, int commit,
                                      const float *residual, float *out);

/* Dynamic K/V: static_weights [kernel, channels] (newest tap first),
 * projection [heads * kernel, hidden], dyn_in [tokens, hidden].
 * Each head shares its projected tap coefficients across its channels.
 * Use k_dyn_static/k_dyn_proj or v_dyn_static/v_dyn_proj from the layer.
 * Otherwise the same ownership, shape and failure contract as above. */
kv_slab_status dynamic_short_conv_forward(conv_history *history,
                                          const initialized_tensor *static_weights,
                                          const initialized_tensor *projection,
                                          size_t heads, const float *x,
                                          const float *dyn_in, size_t tokens,
                                          int commit, float *out);

#endif
