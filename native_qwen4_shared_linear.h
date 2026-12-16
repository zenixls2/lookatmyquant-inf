#ifndef NATIVE_QWEN4_SHARED_LINEAR_H
#define NATIVE_QWEN4_SHARED_LINEAR_H
#include "native_qwen4_gu_input.h"
#include "native_qwen4_shared_dense.h"
#include "native_qwen4_shared_store.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed immutable stage resources plus dedicated scratch. packed[0..11]
 * are shader arguments 1..12; rotated and raw are FP16 and FP32. Caller
 * excludes hidden aliases and retains all resources through completion.
 * Applies input rotations and the packed projection only, before LoRA. */
typedef struct {
    native_qwen4_gu_input *rotation;
    native_qwen4_shared_dense *pipeline;
    void *packed[12];
    void *rotated,*raw;
} native_qwen4_shared_linear;
int native_qwen4_shared_linear_encode(const native_qwen4_shared_linear *stage,
    void *command,const native_qwen4_shared_view *view,int down,void *x);
/* One ordinary partner of an unfused gate/up pair; always rotation slot 0. */
int native_qwen4_shared_single_encode(const native_qwen4_shared_linear *stage,
    void *command,const native_qwen4_shared_projection_view *projection,void *x);
#ifdef __cplusplus
}
#endif
#endif
