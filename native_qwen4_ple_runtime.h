#ifndef NATIVE_QWEN4_PLE_RUNTIME_H
#define NATIVE_QWEN4_PLE_RUNTIME_H
#include "native_qwen4_workspace.h"
#include "native_qwen4_aux.h"
#include "native_qwen4_ple_project.h"
#include "native_qwen4_ple_lookup.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_ple_runtime native_qwen4_ple_runtime;
enum { NATIVE_QWEN4_PLE_RUNTIME_BYTES=NATIVE_QWEN4_AUX_BYTES+
    NATIVE_QWEN4_PLE_CONV_BYTES+NATIVE_QWEN4_PLE_LOOKUP_BYTES+
    NATIVE_QWEN4_PLE_PROJECT_BYTES+4096+16384+4096 };
/* Includes final mixer weights. Bind once before workspace_bind; keep
 * workspace and runtime alive until successful decode_destroy. */
native_qwen4_ple_runtime *native_qwen4_ple_runtime_create(void *device,const char *root,
    size_t budget,const char *lookup,const char *project,const char *conv,
    char *error,size_t error_bytes);
int native_qwen4_ple_runtime_bind(native_qwen4_ple_runtime *s,native_qwen4_workspace *w);
void native_qwen4_ple_runtime_destroy(native_qwen4_ple_runtime *s);
#ifdef __cplusplus
}
#endif
#endif
