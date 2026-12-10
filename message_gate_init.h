#ifndef MESSAGE_GATE_INIT_H
#define MESSAGE_GATE_INIT_H

#include "checkpoint_store.h"
#include <stdint.h>

/* Host-order BF16 bit patterns, C-contiguous rank-two array. */
typedef struct {
    uint16_t *data;
    size_t shape[2];
    size_t count;
} message_gate_tensor;

typedef struct {
    message_gate_tensor down_proj;    /* [rank, 2*hidden] */
    message_gate_tensor forget_proj;  /* [hidden, rank] */
    message_gate_tensor message_proj; /* [hidden, rank] */
} message_gate_weights;

/* Python non-fast msg_gates dictionary, represented as four named tuples. */
typedef struct {
    message_gate_weights q, k, v, mlp;
    size_t layer_idx;
    int is_loop;
} message_gate_state;

/* Input is the SafeTensors steering part with little-endian payload.
 * Loop layers require BF16, F16, F32, I8 or U8 arrays in the documented
 * shapes. Non-BF16 inputs are rounded to BF16, nearest-even, with NaNs
 * canonicalized to 0x7fc0.
 * This matches MLX's CPU cast; GPU may flush F32 subnormals to zero.
 * A non-loop layer constructs empty state without reading steering arrays.
 * hidden and rank must be positive; is_loop must be 0 or 1.
 * Zero-initialize dst. Returns 1 on success and 0 on failure, leaving the
 * old dst unchanged. Buffers are independently owned. */
int message_gate_init(message_gate_state *dst, const checkpoint_part *steering,
                      size_t layer_idx, int is_loop, size_t hidden, size_t rank);
void message_gate_free(message_gate_state *dst);

#endif
