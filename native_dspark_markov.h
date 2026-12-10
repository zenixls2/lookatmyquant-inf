#ifndef NATIVE_DSPARK_MARKOV_H
#define NATIVE_DSPARK_MARKOV_H

#include <stddef.h>
#include <stdint.h>

typedef struct native_dspark_markov native_dspark_markov;

// Load a compiled public Core ML model. A handle is used serially.
native_dspark_markov *native_dspark_markov_open(
    const char *compiled_model, size_t block, size_t hidden, size_t vocab,
    int cpu_only, char *error, size_t error_size);

// Hidden is row-major [block, hidden], including the unused anchor row.
// Context is [hidden]. Output is [block], including the anchor at index zero.
// On failure the output is untouched. All inputs/outputs are host pointers.
int native_dspark_markov_propose(native_dspark_markov *handle, int32_t anchor,
    const float *hidden, const float *context, int32_t *ids,
    char *error, size_t error_size);

void native_dspark_markov_close(native_dspark_markov *handle);

#endif
