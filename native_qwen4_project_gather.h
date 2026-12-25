#ifndef NATIVE_QWEN4_PROJECT_GATHER_H
#define NATIVE_QWEN4_PROJECT_GATHER_H
#include "native_qwen4_project.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Internal ABI. Append two 256-entry maps to the immutable GU sign buffer.
typedef struct { uint32_t format, word, scale; } q4_gather_binding;
enum { Q4_SIGN_BYTES=2048, Q4_MAP_BYTES=256*sizeof(q4_gather_binding) };

static inline int q4_gather_enabled(int grouped) {
    const char *flag=getenv(grouped?"NATIVE_QWEN4_GATHER_QMM":"NATIVE_QWEN4_GATHER_QMV");
    return flag && !strcmp(flag,"1");
}

static inline int q4_device_mv_enabled(void) {
    const char *flag=getenv("NATIVE_QWEN4_DEVICE_MV");
    return flag && !strcmp(flag,"1");
}

// T1: eight device uint IDs, with one input and output row per router slot.
// Caller verifies aliases and the resident slab/map pairing. Misses leave output untouched.
int q4_project_device(native_qwen4_project *p,void *command,int dn,void *ids,
    void *x,void *slab,void *signs,void *const luts[7],void *output);

// Called only by hot_encode after buffer/alias checks and hot-plan lookup.
int q4_project_gather(native_qwen4_project *p,void *command,int dn,int grouped,
    const uint32_t *ids,size_t count,void *x,void *slab,void *signs,
    void *const luts[7],void *output);
#endif
