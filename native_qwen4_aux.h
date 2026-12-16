#ifndef NATIVE_QWEN4_AUX_H
#define NATIVE_QWEN4_AUX_H
#include "native_qwen4_ple_conv.h"
#include "native_qwen4_tail.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Pinned BF16 final mixer + PLE steering. Retain through drain. */
typedef struct native_qwen4_aux native_qwen4_aux;
enum { NATIVE_QWEN4_AUX_BYTES=2*4194304+4*16384+65536 };
native_qwen4_aux *native_qwen4_aux_create(void *device,const char *root,size_t budget);
int native_qwen4_aux_bind(const native_qwen4_aux *s,native_qwen4_tail *tail,
                          native_qwen4_ple_conv_weights *ple);
void native_qwen4_aux_destroy(native_qwen4_aux *s);
#ifdef __cplusplus
}
#endif
#endif
