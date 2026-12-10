#ifndef MESSAGE_GATE_METAL_H
#define MESSAGE_GATE_METAL_H

#include "message_gate_init.h"

/* Opt-in native FP32 gate; configuration is read once per process. */
int message_gate_metal_enabled(void);
int message_gate_metal_forward(const message_gate_weights *weights,
    const float *hidden, const float *message, size_t tokens, float *output);

/* Cumulative successful native calls, failed native calls, completed commands. */
void native_api_gate_path_stats(uint64_t *out);

#endif
