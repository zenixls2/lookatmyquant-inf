#ifndef LAMQ_MLX_FALLBACK_GATE_BINDING_H
#define LAMQ_MLX_FALLBACK_GATE_BINDING_H

#include "message_gate_init.h"
#include "runtime_mlx/native_metal_bridge/bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lamq_mlx_fallback_gate_binding lamq_mlx_fallback_gate_binding;
typedef enum {
    LAMQ_FALLBACK_GATE_Q, LAMQ_FALLBACK_GATE_K, LAMQ_FALLBACK_GATE_V,
    LAMQ_FALLBACK_GATE_MLP, LAMQ_FALLBACK_GATE_COUNT
} lamq_fallback_gate_id;
typedef enum {
    LAMQ_FALLBACK_DOWN, LAMQ_FALLBACK_FORGET, LAMQ_FALLBACK_MESSAGE,
    LAMQ_FALLBACK_PROJECTION_COUNT
} lamq_fallback_projection_id;
typedef struct { size_t layer_idx; int is_loop; } lamq_fallback_gate_metadata;

/* This is the Python fallback representation regardless of which host model
 * produced src. Integrated fast hosts also retain message_gate_state as a
 * derivation source, but Python fast msg_gates is empty: the caller must
 * select this binding only when implementing Python fallback behavior.
 * Python non-loop layers lack a msg_gates attribute, rather than having an
 * empty dictionary; their metadata-only binding exposes no array.
 *
 * *dst must initially be NULL or a live binding from this API. src must be a
 * readable, stable message_gate_state for the duration of this call. Loop
 * tensor data must point to at least count readable host-order BF16 elements;
 * descriptor validation cannot establish allocation size or pointer validity.
 * All gates must use positive, consistent rank R and hidden size H: down is
 * [R, 2H], forget and message are [H, R]. Each dimension must fit signed
 * int32 and each array is limited to 16 GiB, inclusive, without byte overflow.
 * Non-loop tensor fields are ignored. On success replaces and frees *dst;
 * on failure *dst is unchanged. Synchronize all shared objects externally.
 * Error text is thread-local and valid until the next create on this thread. */
int lamq_mlx_fallback_gate_binding_create(lamq_mlx_fallback_gate_binding **dst,
                                          const message_gate_state *src);
#if defined(NATIVE_MLX_GATE) && defined(NATIVE_GATE_FP32)
/* Same ownership contract, with exact BF16-to-FP32 expansion before upload
 * by default. NATIVE_GATE_FP16=1 at creation selects FP16 weights. */
int lamq_mlx_fallback_gate_binding_create_fp32(lamq_mlx_fallback_gate_binding **dst,
                                               const message_gate_state *src);
#endif
void lamq_mlx_fallback_gate_binding_free(lamq_mlx_fallback_gate_binding *binding);
const char *lamq_mlx_fallback_gate_binding_error(void);
/* Borrowed handle, NULL on invalid ID or absent array. Do not mutate/destroy;
 * clone through the bridge to retain an independently owned handle. */
lamq_mlx_array *lamq_mlx_fallback_gate_binding_array(
    const lamq_mlx_fallback_gate_binding *binding, lamq_fallback_gate_id gate,
    lamq_fallback_projection_id projection);
/* Optional FP32 or FP16 Q/K/V batched down (up=0) or forget/message (up=1)
 * matrices, retained by the binding. NULL when not configured at load. */
const lamq_mlx_array *lamq_mlx_fallback_gate_binding_grouped(
    const lamq_mlx_fallback_gate_binding *binding, int up);
/* Optional persistent [2H,R] forget/message matrix for individual gates. */
const lamq_mlx_array *lamq_mlx_fallback_gate_binding_packed_up(
    const lamq_mlx_fallback_gate_binding *binding, lamq_fallback_gate_id gate);
/* Failure leaves *out unchanged. */
int lamq_mlx_fallback_gate_binding_metadata(
    const lamq_mlx_fallback_gate_binding *binding, lamq_fallback_gate_metadata *out);

#ifdef __cplusplus
}
#endif
#endif
