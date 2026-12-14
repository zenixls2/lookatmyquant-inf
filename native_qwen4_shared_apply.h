#ifndef NATIVE_QWEN4_SHARED_APPLY_H
#define NATIVE_QWEN4_SHARED_APPLY_H
#include "native_qwen4_shared_chain.h"
#include "native_qwen4_shared_linear.h"
#include "native_qwen4_shared_post.h"
#include "native_qwen4_shared_pack.h"

#ifdef __cplusplus
extern "C" {
#endif
/* One pair per layer in shared store order. Borrow all resources through
 * drain. dx is dedicated tracked FP32[16], reused by serial encoders. */
typedef struct {
    native_qwen4_shared_linear gu,down;
    /* For NVFP4R gate or LM5 up only. gu holds the ordinary partner.
     * Encode BF16 x -> FP32 raw[512] before post, on this same command. */
    int (*special)(void *context,void *command,
        const native_qwen4_shared_projection_view *projection,void *x,void *raw);
    void *special_context;
} native_qwen4_shared_pair;
/* Bind two finished packs to preconfigured pipelines and scratch. Borrow
 * packs until drain. On failure neither stage's previous bindings change. */
int native_qwen4_shared_pair_bind(native_qwen4_shared_pair *pair,
    const native_qwen4_shared_pack *gu,const native_qwen4_shared_pack *down);
typedef struct {
    const native_qwen4_shared_store *store;
    const native_qwen4_shared_pair *pairs;
    size_t count;
    native_qwen4_shared_post *post;
    void *dx;
} native_qwen4_shared_apply;

/* Pass as the shared encoder to native_qwen4_routed_moe_run_with_shared.
 * The chain provides scratch, SwiGLU and gate. Weight and projection
 * callbacks are derived from apply, never from independently supplied IDs. */
typedef struct {
    native_qwen4_shared_apply apply;
    native_qwen4_shared_chain chain;
} native_qwen4_shared_block;
int native_qwen4_shared_block_encode(void *context,void *command,uint32_t layer,
    void *x,void *shared);
#ifdef __cplusplus
}
#endif
#endif
