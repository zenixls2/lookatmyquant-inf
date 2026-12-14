#ifndef NATIVE_QWEN4_SHARED_GATE_H
#define NATIVE_QWEN4_SHARED_GATE_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_gate native_qwen4_shared_gate;
native_qwen4_shared_gate *native_qwen4_shared_gate_create(void *device,
    const char *source, char *error, size_t error_bytes);
void native_qwen4_shared_gate_destroy(native_qwen4_shared_gate *state);

/* T=1: out = sigmoid(x @ shared_gate_w.T) * shared_down.
 * Four disjoint tracked shared/private MTLBuffers, each contiguous BF16[2048]
 * at offset zero. Caller retains resources through command completion.
 * Returns 1 if encoded, 0 on failure. Does not submit or wait. */
int native_qwen4_shared_gate_encode(native_qwen4_shared_gate *state, void *command,
    void *x, void *shared_gate_w, void *shared_down, void *out);
#ifdef __cplusplus
}
#endif
#endif
