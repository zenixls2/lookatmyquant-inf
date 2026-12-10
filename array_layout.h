#ifndef ARRAY_LAYOUT_H
#define ARRAY_LAYOUT_H

#include <stddef.h>

typedef enum {
    ARRAY_LAYOUT_C,
    ARRAY_LAYOUT_FORTRAN
} array_layout_order;

typedef enum {
    ARRAY_LAYOUT_OK,
    ARRAY_LAYOUT_INVALID,
    ARRAY_LAYOUT_OVERFLOW
} array_layout_status;

/*
 * Compute contiguous byte strides and total bytes for an ordinary array.
 *
 * Dimensions and strides are in logical axis order. C order makes the
 * last axis fastest; Fortran order makes the first axis fastest.
 * A rank-zero array is a scalar of item_size bytes; shape and strides
 * may be NULL in that case. Otherwise they must reference rank entries
 * and must not overlap. total_bytes must reference a separate size_t.
 * item_size must be positive.
 *
 * Any zero dimension makes the array empty: all strides and total_bytes
 * are zero, regardless of other dimensions. For nonempty arrays, singleton
 * axes retain their usual contiguous strides.
 *
 * Return ARRAY_LAYOUT_OVERFLOW if any required byte stride or total size
 * would exceed SIZE_MAX. On either failure, outputs are unchanged.
 */
array_layout_status array_layout_contiguous(
    size_t rank, const size_t *shape, size_t item_size,
    array_layout_order order, size_t *strides, size_t *total_bytes);

#endif
