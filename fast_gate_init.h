#ifndef FAST_GATE_INIT_H
#define FAST_GATE_INIT_H

#include "message_gate_init.h"

/* Owned, host-order BF16 bit patterns in C-contiguous order. */
typedef struct {
    uint16_t *data;
    size_t rank, shape[3], count;
} fast_gate_tensor;

typedef struct {
    fast_gate_tensor qkv_dh3; /* [3, rank, hidden] */
    fast_gate_tensor qkv_dm3; /* [3, rank, hidden] */
    fast_gate_tensor qkv_fm3; /* [3, 2*hidden, rank] */
    fast_gate_tensor mlp_dh;  /* [rank, hidden] */
    fast_gate_tensor mlp_dm;  /* [rank, hidden] */
    fast_gate_tensor mlp_fm;  /* [2*hidden, rank] */
    size_t layer_idx;
    int is_loop;
} fast_gate_state;

/* Derive Python fast-path slices/stacks from initialized non-fast weights.
 * hidden and rank are positive and must match every loop gate's dimensions
 * and counts. Non-loop input produces empty output. Zero-initialize dst;
 * success returns 1 and replaces it, failure returns 0 and preserves it.
 * Every output owns its memory independently of src. No FP32/BF16 conversion
 * occurs; the source's BF16 casting semantics and limitations are inherited. */
int fast_gate_init(fast_gate_state *dst, const message_gate_state *src,
                   size_t hidden, size_t rank);
void fast_gate_free(fast_gate_state *dst);

#endif
