#ifndef GLOBAL_INIT_H
#define GLOBAL_INIT_H

#include "checkpoint_store.h"
#include "tensor_init.h"

/* Owned FP32 global steering arrays, not a complete model. */
typedef struct {
    initialized_tensor final_in_q;    /* [hidden_size] */
    initialized_tensor final_norm_w;  /* [hidden_size] */
    initialized_tensor message_in_q;  /* [loop_layers, 4, hidden_size] */
} global_steering;

/* Read the steering SafeTensors checkpoint_part (little-endian payload).
 * hidden_size must be positive; loop_layers may be zero. Supported source
 * dtypes: BF16, F16, F32, I8 and U8. Shapes are checked against the caller's
 * model configuration. The Python constructor itself only casts, whereas this
 * interface additionally checks these shapes.
 *
 * Zero-initialize dst before first use. Returns 1 on success, 0 on failure.
 * Failure preserves dst, success replaces it. Arrays own their storage and
 * remain valid after the checkpoint is destroyed. No steering override merge.
 */
int global_steering_init(global_steering *dst, const checkpoint_part *steering,
                         size_t hidden_size, size_t loop_layers);
void global_steering_free(global_steering *dst);

#endif
