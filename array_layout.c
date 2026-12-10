#include "array_layout.h"

#include <stdint.h>

array_layout_status array_layout_contiguous(
    size_t rank, const size_t *shape, size_t item_size,
    array_layout_order order, size_t *strides, size_t *total_bytes)
{
    size_t i;
    size_t bytes = item_size;

    if (!total_bytes || !item_size || (rank && (!shape || !strides)) ||
        (order != ARRAY_LAYOUT_C && order != ARRAY_LAYOUT_FORTRAN))
        return ARRAY_LAYOUT_INVALID;

    for (i = 0; i < rank; ++i) {
        if (!shape[i]) {
            for (i = 0; i < rank; ++i)
                strides[i] = 0;
            *total_bytes = 0;
            return ARRAY_LAYOUT_OK;
        }
    }

    /* Check the complete size before modifying either output. Since all
       dimensions are positive, each intermediate stride is no larger. */
    for (i = 0; i < rank; ++i) {
        if (bytes > SIZE_MAX / shape[i])
            return ARRAY_LAYOUT_OVERFLOW;
        bytes *= shape[i];
    }

    bytes = item_size;
    for (i = 0; i < rank; ++i) {
        size_t axis = order == ARRAY_LAYOUT_C ? rank - 1 - i : i;
        strides[axis] = bytes;
        bytes *= shape[axis];
    }
    *total_bytes = bytes;
    return ARRAY_LAYOUT_OK;
}
