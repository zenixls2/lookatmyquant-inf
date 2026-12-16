#ifndef NATIVE_QWEN4_LAYERS_INIT_H
#define NATIVE_QWEN4_LAYERS_INIT_H
#include "native_qwen4_workspace.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_layers_init native_qwen4_layers_init;
/* Synchronous setup on the supplied queue. Use a fresh workspace; discard
 * it on failure. The workspace borrows the result through decoder drain. */
native_qwen4_layers_init *native_qwen4_layers_init_create(void *device,void *queue,
    const char *root,const char *shaders,native_qwen4_workspace *w,char *err,size_t n);
void native_qwen4_layers_init_destroy(native_qwen4_layers_init *s);
#ifdef __cplusplus
}
#endif
#endif
