#ifndef MOE_ROUTER_INIT_H
#define MOE_ROUTER_INIT_H
#include "checkpoint_store.h"
#include "tensor_init.h"

/* CPU float32 copies corresponding to a subset of PackedDecoderLayer and
 * PackedMoE; matrix is row-major [experts, hidden], not transposed. */
typedef struct {
    size_t layer, hidden_size, intermediate_size, experts, top_k;
    double route_scale;
    initialized_tensor router_w, router_bias;
    initialized_tensor mlp_in_q, post_attn_ln;
    initialized_tensor gu_signs_in, dn_signs_in;
#ifdef NATIVE_MLX_ROUTER
    struct lamq_mlx_array *gpu_weight;
#endif
} moe_router_init;

/* Zero-initialize dst before first use. A failed call leaves dst unchanged;
 * successful replacement releases the old contents. The returned arrays are
 * owned and remain valid after both input parts are freed or replaced.
 * Dimensions and routing parameters are supplied from the model config. */
int moe_router_init_load(moe_router_init *dst, const checkpoint_part *steering,
                         const checkpoint_part *layer_packed, size_t layer,
                         size_t hidden_size, size_t intermediate_size,
                         size_t experts, size_t top_k, double route_scale);
void moe_router_init_free(moe_router_init *dst);

/* Fast PackedMoE router_w_f16, row-major [experts, hidden], not transposed.
 * Owned host-order binary16 bits, not a GPU array. Zero initialize; failed
 * replacement preserves dst. Input is borrowed only during the call. */
typedef struct {
    size_t layer, experts, hidden_size;
    uint16_t *data;
} fast_router_init;
int fast_router_init_load(fast_router_init *dst, const moe_router_init *src);
void fast_router_init_free(fast_router_init *dst);
#endif
