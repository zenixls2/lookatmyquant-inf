#ifndef NATIVE_QWEN4_WORKSPACE_H
#define NATIVE_QWEN4_WORKSPACE_H
#include "native_qwen4_decode.h"
#include "native_qwen4_attn_block.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Single sequence, single serial queue. Fill pipeline, weight, cache and
 * PLE fields after create; never replace the scratch pointers or copy this
 * aggregate. Consecutive layers share temporaries but not their weights. */
typedef struct {
    native_qwen4_decode_bindings decode;
    native_qwen4_prefix prefix;
    native_qwen4_tail tail;
    native_qwen4_moe_batch batch;
    native_qwen4_gdn_chain chain;
    native_qwen4_attn_block blocks[40];
    native_qwen4_full_io full[10];
    native_qwen4_gdn_inputs linear[30];
    void *inject_raw; /* bind to hc_block.raw only for separate injection */
} native_qwen4_workspace;
/* Requested buffer lengths only. Excludes cache, weights, PLE, driver overhead. */
size_t native_qwen4_workspace_bytes(void);
native_qwen4_workspace *native_qwen4_workspace_create(void *device,size_t budget);
/* After populating bindings. Only publishes callbacks if all 40 bind. */
int native_qwen4_workspace_bind(native_qwen4_workspace *w);
/* Only after all users drained and decoder destroyed. */
void native_qwen4_workspace_destroy(native_qwen4_workspace *w);
#ifdef __cplusplus
}
#endif
#endif
