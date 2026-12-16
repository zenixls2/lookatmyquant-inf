#ifndef NATIVE_QWEN4_ATTN_BRIDGE_H
#define NATIVE_QWEN4_ATTN_BRIDGE_H
#include "native_qwen4_gdn_chain.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_attn_bridge native_qwen4_attn_bridge;
native_qwen4_attn_bridge *native_qwen4_attn_bridge_create(void *device,const char *source);
void native_qwen4_attn_bridge_destroy(native_qwen4_attn_bridge *s);
/* BF16 x[2048], wa/wb[32,2048], FP32 raw[8192], BF16 z[4096].
 * Writes inputs->{a,b,qkv,z} only. No waits or buffer allocation. */
int native_qwen4_attn_bridge_encode(native_qwen4_attn_bridge *s,void *cmd,void *x,
    void *wa,void *wb,void *raw,void *z,const native_qwen4_gdn_inputs *inputs);
#ifdef __cplusplus
}
#endif
#endif
