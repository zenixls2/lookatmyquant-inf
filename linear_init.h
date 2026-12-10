#ifndef LINEAR_INIT_H
#define LINEAR_INIT_H

#include "checkpoint_store.h"
#include "tensor_init.h"

/* Serialized C-order payload, preserving NPZ dtype and byte order. */
typedef struct {
    char dtype[24];
    size_t rank, shape[TENSOR_MAX_RANK], bytes;
    unsigned char *data;
} linear_raw_tensor;

typedef struct {
    size_t m, n, k, g, K, hash_mult;
    char format[8];
    int out_rot;
    linear_raw_tensor codes, scales, lut;
    initialized_tensor signs_in, signs_out;
    initialized_tensor levels;
} initialized_linear;

/* Order follows the fallback decoder constructor: q, k, v, o, gate, relative. */
#define DECODER_LINEAR_COUNT 6
typedef struct {
    initialized_linear items[DECODER_LINEAR_COUNT];
} decoder_linears;

/* layer metadata must contain "linears" with the six decoder keys; luts is
 * the loaded luts.npz part. Supports bounded ht2, ht3, rtr4, lm6 and lm8 layouts.
 * LM levels are owned FP32; their unused g, K, hash_mult and LUT are zero.
 * Shapes, dtype, parameters and C order are checked; this does not validate
 * model-wide architectural dimensions or implement DenseStage/inference.
 * out_rot may be absent or a JSON boolean. Zero-initialize dst before first
 * use. All arrays are independently owned. Success replaces dst; failure
 * leaves it unchanged. Returns 1 on success, 0 on failure. */
int decoder_linears_init(decoder_linears *dst, const checkpoint_part *layer,
                         const checkpoint_part *luts);
void decoder_linears_free(decoder_linears *dst);

#endif
