#ifndef NATIVE_QWEN4_HEAD_H
#define NATIVE_QWEN4_HEAD_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_head native_qwen4_head;
/* Pinned Qwen4-35B-A3B LookAtMyQuant 3.5-10.6GB. Requested buffer
 * lengths including rotation scratch; excludes driver and caller buffers. */
enum { NATIVE_QWEN4_HEAD_BYTES = 190833318 + 67528 + 11*2048*2 };
native_qwen4_head *native_qwen4_head_create(void *device,const char *root,
    size_t budget,const char *source,char *error,size_t error_bytes);
void native_qwen4_head_destroy(native_qwen4_head *state);
/* tail.head = native_qwen4_head_encode; tail.context = state.
 * BF16[2048] -> FP32[248320] in bucket order. Tracked, disjoint buffers
 * at offset zero. Serialize scratch reuse on one queue, retain through
 * completion. Returns 1 on encode; discard command on 0. */
int native_qwen4_head_encode(void *context,void *command,void *mixed,void *packed);
#ifdef __cplusplus
}
#endif
#endif
