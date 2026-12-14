#ifndef NATIVE_QWEN4_TAIL_H
#define NATIVE_QWEN4_TAIL_H
#include "native_qwen4_prefix.h"
#include "native_qwen4_hc_mix.h"
#include "native_qwen4_vocab.h"
#include "native_qwen4_head.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    native_qwen4_hc_mix *mix;
    native_qwen4_vocab *vocab;
    void *norm_weight,*down_weight,*up_weight;
    void *norm,*down,*activation,*up,*mixed; /* BF16: 8192,256,256,8192,2048 */
    void *packed,*logits,*token; /* FP32[V], FP32[V], int32[1] */
    /* Encode all 12 bucket projections, including special rows, in pack order. */
    int (*head)(void *context,void *command,void *mixed,void *packed);
    void *context;
} native_qwen4_tail;
/* Borrow the persistent packed head until all tail commands drain. */
static inline void native_qwen4_tail_bind_head(native_qwen4_tail *t,native_qwen4_head *head) {
    t->head=head?native_qwen4_head_encode:NULL;
    t->context=head;
}
/* One command after routed layer 39. No waits or cache publication. Discard
 * command on error. Dedicated disjoint buffers retained through completion. */
int native_qwen4_tail_encode(const native_qwen4_tail *t,native_qwen4_prefix *p,void *command);
#ifdef __cplusplus
}
#endif
#endif
