#ifndef NATIVE_QWEN4_ROUTER_H
#define NATIVE_QWEN4_ROUTER_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_router native_qwen4_router;

/* Experimental, opt-in only. Pass the source of qwen4_router.metal (Metal 3.1).
 * Source-derived MLX 0.32.5 decode arithmetic; GPU parity unverified. */
native_qwen4_router *native_qwen4_router_create(void *device, const char *source,
    char *error, size_t error_bytes);
void native_qwen4_router_destroy(native_qwen4_router *router);

/* Encode one token, no submission. All buffers tracked, contiguous, disjoint,
 * offset zero, borrowed through completion. BF16 x[2048], BF16 stock gate
 * [256][2048] in expert-major order. Outputs FP32 logits[256], probs[256],
 * uint32 ids[8] and FP32 top_w[8] in router order. norm_topk_prob: 0 or 1.
 * Returns 1 if recorded, 0 on failure. */
int native_qwen4_router_encode(native_qwen4_router *router, void *command,
    void *x, void *gate, void *logits, void *probs, void *ids, void *top_w,
    int norm_topk_prob);

#ifdef __cplusplus
}
#endif
#endif
