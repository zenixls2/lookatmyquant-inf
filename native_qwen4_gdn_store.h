#ifndef NATIVE_QWEN4_GDN_STORE_H
#define NATIVE_QWEN4_GDN_STORE_H
#include "native_qwen4_gdn_index.h"
#include "native_qwen4_attn_block.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_gdn_store native_qwen4_gdn_store;
typedef struct {
    void *wa,*wb; /* BF16 [32,2048] */
    void *conv,*a_exp_neg,*dt_bias,*norm; /* FP32 [4,8192],32,32,128 */
} native_qwen4_gdn_view;

enum {
    NATIVE_QWEN4_GDN_RESIDENT_BYTES=30*(2*2*32*2048+4*(4*8192+32+32+128)),
    NATIVE_QWEN4_GDN_SETUP_BYTES=NATIVE_QWEN4_GDN_RESIDENT_BYTES+30*2*(4*8192+32+32+128)
};

/* Load all 30 layers. Budget covers peak tracked buffer lengths, excluding
 * driver overhead. Index and Metal source borrowed only during create. */
native_qwen4_gdn_store *native_qwen4_gdn_store_create(void *device,
    const native_qwen4_gdn_index *index,size_t budget,const char *source,
    char *error,size_t error_bytes);
/* Serialize setup. Encode once into a caller-owned command, then call finish
 * after completion. Only successful completion publishes immutable views and
 * releases staging. Discard a failed store after draining the command. */
int native_qwen4_gdn_store_encode(native_qwen4_gdn_store *store,void *command);
int native_qwen4_gdn_store_finish(native_qwen4_gdn_store *store);
const native_qwen4_gdn_view *native_qwen4_gdn_store_layer(
    const native_qwen4_gdn_store *store,uint32_t layer);
/* Uses block->layer. Preserve caller-owned qkv,z,a,b scratch; inputs must
 * outlive the bound block. Neither argument is modified on failure. */
int native_qwen4_gdn_store_bind(const native_qwen4_gdn_store *store,
    native_qwen4_attn_block *block,native_qwen4_gdn_inputs *inputs);
/* Drain setup and all borrowed buffer users before destroy. Never waits. */
void native_qwen4_gdn_store_destroy(native_qwen4_gdn_store *store);
#ifdef __cplusplus
}
#endif
#endif
