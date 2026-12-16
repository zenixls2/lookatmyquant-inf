#ifndef NATIVE_QWEN4_PLE_PROJECT_H
#define NATIVE_QWEN4_PLE_PROJECT_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_ple_project native_qwen4_ple_project;
/* Layer 01, Qwen4-35B-A3B LookAtMyQuant 3.5-10.6GB. Requested buffer
 * lengths: packed weights, LUTs, two FP16 rotations. */
enum { NATIVE_QWEN4_PLE_PROJECT_BYTES = 8413184 + 17408 + 8192 };
native_qwen4_ple_project *native_qwen4_ple_project_create(void *device,const char *root,
    size_t budget,const char *source,char *error,size_t error_bytes);
void native_qwen4_ple_project_destroy(native_qwen4_ple_project *state);
/* BF16[2048] -> raw BF16 key[8192], value[2048]. Disjoint tracked
 * MTLBuffers at offset zero. Serialize scratch reuse on one queue and
 * retain through completion. Returns 1 on encode; discard command on 0. */
int native_qwen4_ple_project_encode(void *context,void *command,void *emb,void *key,void *value);
#ifdef __cplusplus
}
#endif
#endif
