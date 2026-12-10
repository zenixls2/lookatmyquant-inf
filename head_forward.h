#ifndef HEAD_FORWARD_H
#define HEAD_FORWARD_H
#include "head_init.h"

/* CPU fallback PackedLMHead reference. Input [T,H], outputs [T,V] float32,
 * with caller-owned nonoverlapping buffers. head_forward returns vocabulary
 * order after softcap; head_ordered_logits returns raw bucket-order scores.
 * head_argmax returns token IDs, breaking ties by first bucket-order index
 * (as upstream does), without allocating logits. Returns 1 on success, 0 on
 * invalid input/layout/allocation failure; output may be partially written.
 * Zero tokens is a no-op. The head must remain alive throughout the call. */
int head_forward(const initialized_head *head, const float *input, size_t tokens, float *output);
int head_ordered_logits(const initialized_head *head, const float *input, size_t tokens, float *output);
int head_argmax(const initialized_head *head, const float *input, size_t tokens, int32_t *ids);
#endif
