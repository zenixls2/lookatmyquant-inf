#ifndef MESSAGE_GATE_FORWARD_H
#define MESSAGE_GATE_FORWARD_H

#include "message_gate_init.h"

typedef enum {
    MESSAGE_GATE_Q,
    MESSAGE_GATE_K,
    MESSAGE_GATE_V,
    MESSAGE_GATE_MLP
} message_gate_kind;

/* CPU reference by default; builds defining NATIVE_MLX_GATE use the optional
 * MLX GPU bridge for this entry point. Inputs and output are
 * contiguous token-major FP32 [tokens, hidden], with hidden inferred from
 * the selected gate. The state must be a live initialized loop layer.
 * Inputs and weights must be finite. Output may exactly alias either input;
 * other overlap is unsupported. A zero-token call is a no-op.
 * Returns 1 on success, 0 on invalid shape/state or allocation failure.
 * Normalization uses the upstream fixed epsilon 1e-6 (not config epsilon).
 * BF16 matmul results follow MLX CPU rounding for one-token vs multi-token
 * calls; FP32 reductions can differ slightly from optimized MLX kernels.
 */
int message_gate_forward(const message_gate_state *state, message_gate_kind kind,
                         const float *hidden, const float *message,
                         size_t tokens, float *output);

#if defined(NATIVE_MLX_GATE) && defined(NATIVE_GATE_FP32)
struct lamq_mlx_fallback_gate_binding;
/* Binding is borrowed from the same live model as state. NULL uses the legacy upload path. */
int message_gate_forward_bound(const message_gate_state *state, message_gate_kind kind,
                         const float *hidden, const float *message,
                         size_t tokens, float *output,
                         const struct lamq_mlx_fallback_gate_binding *binding);
#endif

/* Scalar CPU reference, regardless of build backend. Optional diagnostic
 * buffers, token-major: [T,2H], [T,R], [T,H], [T,H].
 * These observe the actual BF16-rounded intermediates before tanh. */
int message_gate_forward_trace(const message_gate_state *state, message_gate_kind kind,
                               const float *hidden, const float *message,
                               size_t tokens, float *output, float *cat_trace,
                               float *down_trace, float *forget_trace, float *message_trace);

#endif
