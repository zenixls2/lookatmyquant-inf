#ifndef NATIVE_QWEN4_ROUTED_MOE_H
#define NATIVE_QWEN4_ROUTED_MOE_H
#include "native_qwen4_router.h"
#include "native_qwen4_moe_submit.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_routed_moe native_qwen4_routed_moe;

/* Single owner. Retains the caller's serial queue, owns a MoE submitter.
 * Borrow router and matching immutable index/store until successful destroy.
 * NULL/0 with errno on failure; integer success is 1. */
native_qwen4_routed_moe *native_qwen4_routed_moe_create(void *queue,
    native_qwen4_router *router,const native_qwen4_index *index,
    const native_qwen4_hot_store *store,size_t cold_budget,unsigned workers);

/* Stock T=1, normalized. Caller supplies persistent BF16 gate[256,2048],
 * FP32 logits/probs[256] and shared uint32 ids[8]. Dedicated, tracked,
 * offset zero; exclude hidden aliases. batch as in moe_submit_run, with
 * writable top_w and already gated shared input. Success fences output.
 * On failure discard results and drain before changing/freeing any borrowed
 * resource. Failed drain/destroy retains ownership; retry. */
int native_qwen4_routed_moe_run(native_qwen4_routed_moe *s,uint32_t layer,
    const native_qwen4_moe_batch *batch,void *gate,void *logits,void *probs,void *ids);

/* Instead of supplying gated shared input, provide a dedicated writable
 * batch->shared and encode its gated BF16[2048] value from batch->x.
 * Called synchronously after router encoding on the same borrowed command.
 * End all encoders; never enqueue, commit, wait or reenter. Return 1 on
 * success, 0 to discard the command (EIO). Context is borrowed for the call;
 * keep additional resources disjoint and subject to the same drain rules. */
typedef int (*native_qwen4_shared_encode_fn)(void *context,void *command,
    uint32_t layer,void *x,void *shared);
int native_qwen4_routed_moe_run_with_shared(native_qwen4_routed_moe *s,uint32_t layer,
    const native_qwen4_moe_batch *batch,void *gate,void *logits,void *probs,void *ids,
    native_qwen4_shared_encode_fn encode,void *context);
/* T1 decoder path. Prefix writes dedicated BF16 batch->x[2048] (attention
 * and MLP input mixer) before router and shared on the SAME command. Same
 * callback ownership/drain rules as above. Never publish pending KV or
 * recurrent state here; accept only after the whole token succeeds. */
typedef int (*native_qwen4_prefix_fn)(void *context,void *command,uint32_t layer,void *x);
int native_qwen4_routed_moe_layer(native_qwen4_routed_moe *s,uint32_t layer,
    const native_qwen4_moe_batch *batch,void *gate,void *logits,void *probs,void *ids,
    native_qwen4_prefix_fn prefix,void *prefix_context,
    native_qwen4_shared_encode_fn shared,void *shared_context);
int native_qwen4_routed_moe_drain(native_qwen4_routed_moe *s);
int native_qwen4_routed_moe_stats(const native_qwen4_routed_moe *s,
    native_qwen4_cold_stats *stats);
int native_qwen4_routed_moe_destroy(native_qwen4_routed_moe *s);
#ifdef __cplusplus
}
#endif
#endif
