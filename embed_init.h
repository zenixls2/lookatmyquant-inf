#ifndef EMBED_INIT_H
#define EMBED_INIT_H
#include "checkpoint_store.h"
#include "tensor_init.h"
#include <stdint.h>

typedef struct {
    size_t kb, lo, hi, k;
    char format[16];
    int fid;                         /* FMT_ID; -1 for unknown slow format */
    size_t words_per_row, code_offset, scale_offset, level_offset;
    const tensor *codes;              /* borrowed, original serialized representation */
    initialized_tensor scales, signs, levels, lut; /* float32 copies */
} embed_bucket;

typedef struct {
    size_t hidden_size, vocab_size, bucket_count;
    int fast;                         /* Python's hidden_size == 2304 selection */
    double eps;
    uint32_t *inv_order;              /* owned; inv[order[i]] = i */
    initialized_tensor norm;
    embed_bucket *buckets;
    /* Fast constructor's concatenated float16 payloads, as host-order IEEE
     * binary16 bits. Levels contains four zero entries if no LM levels exist.
     * RTR tables are stacked in rtr1..rtr4 order, missing tables zero-filled. */
    uint32_t *fast_codes, *fast_b_hi, *fast_b_dims;
    uint16_t *fast_scales, *fast_levels, *fast_rtr_luts;
    float *fast_signs_all;
    size_t fast_codes_count, fast_scales_count, fast_levels_count;
} embed_init;

/* Only little-endian hosts are supported; other hosts fail before allocation.
 * dst must initially be zeroed. Returns 1 on success, 0 on failure; failure
 * leaves dst unchanged. norm is the original embedding norm tensor. The codes
 * pointers borrow from part and become invalid when its tensor store is freed or
 * replaced. Other fields, including fast arrays, are owned copies and survive
 * source destruction. Fast arrays are host buffers, not GPU buffers or inference. */
int embed_init_load(embed_init *dst, const checkpoint_part *part,
                    const checkpoint_part *luts, const tensor *norm, double eps);
void embed_init_free(embed_init *dst);
#endif
