#ifndef NATIVE_QWEN4_SHARED_CHAIN_H
#define NATIVE_QWEN4_SHARED_CHAIN_H
#include "native_qwen4_routed_moe.h"
#include "native_qwen4_shared_gate.h"
#include "native_qwen4_swiglu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Packed T=1 projections. GU writes gate[512] then up[512] from x[2048];
 * DN writes down[2048] from mid[512]. All activations BF16, offset zero.
 * Select matching packed weights by layer. End all encoders and return
 * 1 on success, 0 on failure; never submit, wait or reenter. */
typedef int (*native_qwen4_shared_project_fn)(void *context,void *command,
    uint32_t layer,void *input,void *output);

typedef struct {
    size_t layers;                  /* 1..40 */
    void *const *shared_gate_w;     /* layers entries, each BF16[2048] */
    native_qwen4_shared_project_fn encode_gu,encode_dn;
    void *project_context;
    native_qwen4_swiglu *swiglu;
    native_qwen4_shared_gate *gate;
    void *gu,*mid,*down;            /* persistent BF16[1024], [512], [2048] */
} native_qwen4_shared_chain;

/* native_qwen4_shared_encode_fn for routed_moe_run_with_shared. Context
 * points to a single-owner chain. Caller owns all states and buffers;
 * use dedicated, tracked shared/private buffers, disjoint also from other
 * batch and projection resources (including hidden aliases). Retain and
 * don't reuse until completion or successful routed_moe_drain on failure.
 * Returns 0 on invalid bindings or encode failure; discard that command. */
int native_qwen4_shared_chain_encode(void *context,void *command,
    uint32_t layer,void *x,void *shared);

#ifdef __cplusplus
}
#endif
#endif
