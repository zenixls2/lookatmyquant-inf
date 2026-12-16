#ifndef NATIVE_QWEN4_MOE_INIT_H
#define NATIVE_QWEN4_MOE_INIT_H
#include "native_qwen4_workspace.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_moe_init native_qwen4_moe_init;
native_qwen4_moe_init *native_qwen4_moe_init_create_mode(void *device,void *queue,
    const char *root,const char *shaders,const char *mode,native_qwen4_workspace *w,char *err,size_t n);
/* Stock 40-layer split checkpoint. Keep root immutable and workspace alive
 * through destroy. Publishes bindings only on success. No commands submitted. */
native_qwen4_moe_init *native_qwen4_moe_init_create(void *device,void *queue,
    const char *root,const char *shaders,native_qwen4_workspace *w,char *err,size_t n);
/* After decoder destruction. On failure all bindings remain live; retry. */
int native_qwen4_moe_init_destroy(native_qwen4_moe_init *s);
#ifdef __cplusplus
}
#endif
#endif
