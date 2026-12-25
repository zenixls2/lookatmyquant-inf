#ifndef NATIVE_QWEN4_DECODE_H
#define NATIVE_QWEN4_DECODE_H
#include "native_qwen4_tail.h"
#include "native_qwen4_router_store.h"
#include "native_qwen4_shared_runtime.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Single owner, fresh empty prefix, no concurrent access. Borrow all resources
 * through drain. PLE begin prepares the layer-1 callback's pending state;
 * failure leaves it clean. Finish is an infallible bank selection after drain. */
typedef struct {
    native_qwen4_prefix *prefix;
    native_qwen4_tail *tail;
    native_qwen4_routed_moe *moe;
    native_qwen4_shared_runtime *shared;
    const native_qwen4_router_store *router;
    const native_qwen4_moe_batch *batch;
    void *queue,*logits,*probs,*ids;
    void *ple;
    int (*begin)(void *ple,unsigned position,unsigned token);
    int (*finish)(void *ple,int accept); /* 0: broken invariant, retire session */
    unsigned capacity; /* match token cache; 1..2048 */
} native_qwen4_decode_bindings;
typedef struct native_qwen4_decode native_qwen4_decode;
native_qwen4_decode *native_qwen4_decode_create(const native_qwen4_decode_bindings *b);
/* On success the input token is committed, next is the greedy prediction.
 * A NULL next requests cache-only ingestion of a known token (no logits).
 * On failure *next is unchanged; drain before retry or releasing buffers. */
int native_qwen4_decode_step(native_qwen4_decode *s,unsigned position,unsigned token,
                            uint32_t *next);
int native_qwen4_decode_drain(native_qwen4_decode *s);
int native_qwen4_decode_destroy(native_qwen4_decode *s);
#ifdef __cplusplus
}
#endif
#endif
