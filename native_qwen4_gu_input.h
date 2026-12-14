#ifndef NATIVE_QWEN4_GU_INPUT_H
#define NATIVE_QWEN4_GU_INPUT_H
#include "native_qwen4_route_layout.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_gu_input native_qwen4_gu_input;
native_qwen4_gu_input *native_qwen4_gu_input_create(void *device, const char *source,
    char *error, size_t error_bytes);
void native_qwen4_gu_input_destroy(native_qwen4_gu_input *s);
/* Compile qwen4_gu_input.metal for the shared-down width (512). Only
 * shared_input_encode accepts this pipeline. GU uses the original pipeline. */
native_qwen4_gu_input *native_qwen4_shared_down_input_create(void *device,
    const char *source,char *error,size_t error_bytes);
/* BF16 x[width], I8 signs[width], FP16 output[matrices,width]. Select
 * matrix 0 or 1 for GU (2048); only matrix 0 for down (512). Tracked,
 * disjoint buffers, no submission. Not for NVFP4R block rotations. */
int native_qwen4_shared_input_encode(native_qwen4_gu_input *s,void *command,
    unsigned width,unsigned matrix,void *input,void *signs,void *output);
/* 4096-wide attention output projection. Use shared_input_encode with matrix 0. */
native_qwen4_gu_input *native_qwen4_attn_out_input_create(void *device,const char *source,
    char *error,size_t bytes);

/* Borrowed Metal buffers at offset zero: BF16 [rows,2048] (1..4 rows),
 * layer exp.gu.s_in I8 [2048], FP16 [count,2048] (1..8 jobs in bind order).
 * Keep buffers alive through completion and output disjoint from both inputs
 * including heap aliases. Jobs are copied. Record only; caller submits/fences.
 * Returns 1 on success, 0 on failure. */
int native_qwen4_gu_input_encode(native_qwen4_gu_input *s, void *command,
    const native_qwen4_route_job *jobs, size_t count, size_t rows,
    void *input, void *signs, void *output);
#ifdef __cplusplus
}
#endif
#endif
