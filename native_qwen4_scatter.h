#ifndef NATIVE_QWEN4_SCATTER_H
#define NATIVE_QWEN4_SCATTER_H
#include "native_qwen4_route_layout.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_scatter native_qwen4_scatter;

/* Compile qwen4_scatter.metal once. All Metal arguments are borrowed. */
native_qwen4_scatter *native_qwen4_scatter_create(void *device,
    const char *source, char *error, size_t error_bytes);
void native_qwen4_scatter_destroy(native_qwen4_scatter *scatter);

/* Encode only: packed[count][2048] -> routes[rows*8][2048], both FP32.
 * Supply 1..8 cold jobs in DN post-rotation order, 1..4 rows. Indices
 * are copied immediately. Unlisted slots (including hot) are untouched.
 * Caller ensures distinct destinations across chunks and no hidden backing
 * aliases; retain buffers through completion. Returns 1 on success, else 0. */
int native_qwen4_scatter_encode(native_qwen4_scatter *scatter, void *command,
    void *packed, void *routes, const native_qwen4_route_job *jobs,
    size_t count, size_t rows);
#ifdef __cplusplus
}
#endif
#endif
