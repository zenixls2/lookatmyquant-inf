#ifndef DENSE_STAGE_INIT_H
#define DENSE_STAGE_INIT_H
#include "checkpoint_store.h"
#include <stdint.h>

/* Input tensors are borrowed only during the call. Numeric arrays must be
 * C-order f16/f32/i8/u8; codes are u32, or u8 for lm6/lm8. */
typedef struct {
    const char *fmt;
    size_t m;
    const tensor *codes, *scales, *levels, *signs_in, *signs_out;
    int out_rot;
} dense_stage_item;

typedef struct {
    uint32_t lo, hi;
    float *signs; /* owned, m elements */
    size_t rank, shape[TENSOR_MAX_RANK]; /* original signs_out shape */
} dense_stage_rotation;

typedef struct {
    size_t n, n_mats, total_out, code_count, scale_count, level_count;
    size_t signs_count, rotation_count, fid_count;
    uint32_t *codes, *dims, *slices, *fids;
    uint16_t *scales, *levels; /* host-order IEEE binary16 bits */
    float *signs_in;
    dense_stage_rotation *rotations;
} dense_stage;

/* Decoder-specific selection derived from the two initialized stages.
 * The sign pointers borrow stage-owned arrays and expire when either stage is
 * replaced or freed; this structure owns nothing. */
typedef struct {
    const float *qkv_out_rots[5];
    const float *o_out_rot;
    int has_qkv_out_rot; /* only q, k, v and relative; excludes gate */
    /* Borrowed stage-owned descriptors, NULL for absent rotations. Their
     * signs agree with the pointers above and preserve Python's array shape. */
    const dense_stage_rotation *qkv_out_rot_descriptors[5];
    const dense_stage_rotation *o_out_rot_descriptor;
} decoder_rotation_view;

/* Failure preserves dst. Stages must be the five-projection and one-projection
 * decoder stages, with each rotation covering exactly one projection and
 * having a bounded shape whose element count matches that projection. */
int decoder_rotation_view_init(decoder_rotation_view *dst,
                               const dense_stage *qkv, const dense_stage *output);

/* Zero-initialize dst. On success replaces it; failure preserves it. The
 * resulting arrays own their data and survive destruction of input parts.
 * Nonempty items and exact per-row scales are required. Not a GPU stage. */
int dense_stage_init(dense_stage *dst, const dense_stage_item *items,
                     size_t count, size_t n);
/* Construct the model's qkv+relative+gate stage (output=0), or output
 * projection stage (output=1), from layer metadata and weights. */
int dense_stage_layer_init(dense_stage *dst, const checkpoint_part *layer,
                           int output, size_t n);
void dense_stage_free(dense_stage *dst);
#endif
