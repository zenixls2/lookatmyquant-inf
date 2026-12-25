#ifndef FAST_HEAD_INIT_H
#define FAST_HEAD_INIT_H
#include "dense_stage_init.h"

typedef struct {
    size_t hidden_size, vocabulary, bucket_count;
    double cap;
    size_t *bucket_ids;  /* metadata order, same order as stage slices */
    int32_t *order, *inverse;
    dense_stage stage;
} initialized_fast_head;

/* PackedLMHead fast host representation. The Python fast path selects hidden
 * size 2304 only when fast LUTs are present; this function does not create or
 * bind LUTs. Input checkpoint tensors/metadata are borrowed during this call
 * only; the result owns all arrays. Zero initialize dst; failure preserves it.
 * Strictly accepts C-order i32 permutation and lm6/lm8/rtr1..4 (including half-bit) bucket
 * layouts matching the model's 2304-wide packed representation. */
int fast_head_init(initialized_fast_head *dst, const checkpoint_part *part,
                   double cap, size_t hidden_size);
void fast_head_free(initialized_fast_head *head);
#endif
