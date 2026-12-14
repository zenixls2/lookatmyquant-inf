#ifndef NATIVE_QWEN4_REDUCE_H
#define NATIVE_QWEN4_REDUCE_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_reduce native_qwen4_reduce;

/* Opt-in, Metal 3.1. Compile qwen4_reduce.metal once. */
native_qwen4_reduce *native_qwen4_reduce_create(void *device, const char *source,
    char *error, size_t error_bytes);
void native_qwen4_reduce_destroy(native_qwen4_reduce *reduce);

/* Record only, returning 1 on success or 0 on failure. Borrowed contiguous
 * buffers, 1..4 rows: FP32 routes[rows][8][2048] in original router order
 * (all hot and cold slots ready), FP32 top_w[rows][8] as supplied by router,
 * BF16 gated shared and BF16 output [rows][2048]. Keep resources alive
 * through completion. Output must not alias inputs, including heap aliases.
 * Source-derived order; bit parity with the deployed GPU is unverified. */
int native_qwen4_reduce_encode(native_qwen4_reduce *reduce, void *command,
    void *routes, void *top_w, void *shared, void *output, size_t rows);

#ifdef __cplusplus
}
#endif
#endif
