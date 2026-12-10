#ifndef INITIALIZED_MODEL_H
#define INITIALIZED_MODEL_H
#include "model_weights.h"
#include "steering_overlay_view.h"
#include "decoder_init.h"
#include "embed_init.h"
#include "head_init.h"
#include "global_init.h"
#include "moe_router_init.h"
#include "conv_init.h"
#include "attention_init.h"
#include "expert_init.h"
#include "linear_init.h"
#include "lut_init.h"
#include "message_gate_init.h"
#include "fast_gate_init.h"
#include "dense_stage_init.h"
#include "unified_moe_init.h"
#include "fast_head_init.h"
#include "fast_attention_init.h"
#include "nvfp_init.h"

/* Partial CPU model initialization, not an inference engine. The checkpoint
 * owns the packed embedding codes borrowed by embedding; free this object only
 * with initialized_model_free. Select fast_norms according to the intended
 * upstream decoder path; it also enables fast host stages and gate derivatives.
 * Pass INITIALIZED_MODEL_AUTO to use Python's config-based fast predicate.
 * effective_steering.items is the complete read-only merged dictionary. Its
 * unchanged tensor names/data borrow from weights, while overrides are owned by
 * effective_steering. Do not free or modify it separately, or free weights early. */
#define INITIALIZED_MODEL_AUTO (-1)
typedef struct {
    model_weights weights;
    steering_overlay_view effective_steering;
    embed_init embedding;
    initialized_head head;
    initialized_fast_head fast_head;
    global_steering global;
    lut_init fast_luts;
    decoder_norms *norms;
    moe_router_init *routers;
    fast_router_init *fast_routers;
    initialized_conv_layer *convolutions;
    attention_steering *attention;
    fast_attention_state *fast_attention;
    expert_init *experts;
    /* Views borrow experts and original weights.luts; valid until model free
     * or successful replacement. Present in both fast and fallback modes. */
    expert_fallback_view *expert_fallbacks;
    decoder_linears *linears;
    message_gate_state *message_gates;
    fast_gate_state *fast_gates;
    dense_stage *qkv_stages, *output_stages;
    decoder_rotation_view *decoder_rotations; /* borrows the two stage arrays */
    unified_moe_layout *gu_layouts, *dn_layouts;
    nvfp_slabs *nvfp;
    size_t count;
#ifdef NATIVE_MLX_EMBED
    struct lamq_packed_embed_gpu *gpu_embed;
#endif
#ifdef NATIVE_MLX_HEAD
    struct lamq_packed_head_gpu *gpu_head;
#endif
#ifdef NATIVE_MLX_LINEAR
    struct lamq_packed_linear_gpu **gpu_linears;
#endif
#ifdef NATIVE_PACKED_EXPERT_METAL
    struct packed_expert_metal **metal_experts;
#endif
#if defined(NATIVE_MLX_GATE) && defined(NATIVE_GATE_FP32)
    /* Owns expanded MLX arrays; loop layers only, fallback models only. */
    struct lamq_mlx_fallback_gate_binding **fp32_gate_bindings;
#endif
} initialized_model;

#ifdef __cplusplus
extern "C" {
#endif

/* Zero-initialize dst. fast_norms is 0, 1, or INITIALIZED_MODEL_AUTO.
 * Successful replacement invalidates borrowed pointers; failure preserves dst.
 * Auto selects host representations only; the optional MLX FP32 build also
 * creates owned gate arrays for fallback models. */
int initialized_model_load(initialized_model *dst, const char *directory,
                           int fast_norms);
/* Optional override overlays the steering dictionary before initialization.
 * The merged dictionary remains available through effective_steering.items
 * until successful replacement or free. Failure preserves the destination.
 * A uniquely identified in-directory override colliding with an upstream
 * required filename is excluded from discovery, not from the overlay. An
 * override aliasing a required checkpoint part is never excluded. Ambiguous
 * file identities retain ordinary duplicate-stem rejection. The caller must
 * not mutate the directory or its files concurrently with loading. */
int initialized_model_load_with_override(initialized_model *dst, const char *directory,
                                         int fast_norms, const char *override_path);
void initialized_model_free(initialized_model *model);

#ifdef __cplusplus
}
#endif
#endif
