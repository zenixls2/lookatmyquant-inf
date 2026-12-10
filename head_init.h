#ifndef HEAD_INIT_H
#define HEAD_INIT_H
#include "checkpoint_store.h"
#include "tensor_init.h"
#include <stdint.h>

/* A separately owned contiguous serialized tensor, with its NPZ descriptor. */
typedef struct {
    char dtype[24];
    size_t rank, shape[TENSOR_MAX_RANK], bytes;
    unsigned char *data;
} head_raw_tensor;

typedef struct {
    size_t id, rows, offset, k, g, K, hash_mult;
    char format[8];
    head_raw_tensor codes, scales, lut;
    initialized_tensor signs, levels;
} head_bucket;

typedef struct {
    size_t hidden_size, vocabulary, count;
    double cap;
    int32_t *order, *inverse;
    head_bucket *buckets;
} initialized_head;

/* Zero initialize dst. Returns 1 on success, 0 on failure; failure preserves
 * dst. All resulting arrays are independent of both input checkpoint parts.
 * Supported: C-order NPZ little/big-endian int32 order, lm6/lm8, rtr1..4
 * with g=1, K=4096, hash_mult=0, and the checkpoint's scalar dtypes/layouts.
 * Scales are preserved as FP16 or FP32, not converted. This is data
 * initialization, not an executable projection: the upstream single-token
 * RTR Metal kernel cannot consume FP32 scales as written. */
int head_init(initialized_head *dst, const checkpoint_part *head,
              const checkpoint_part *luts, double cap, size_t hidden_size);
void head_free(initialized_head *head);
#endif
