#ifndef NVFP_INIT_H
#define NVFP_INIT_H

#include "checkpoint_store.h"
#include "tensor_init.h"
#include <stdint.h>

typedef struct {
    int present;
    size_t experts, rows, columns;
    /* Native-endian uint32 view of the converted contiguous code bytes;
     * shape is (experts, rows, columns/8), not a bitwise numeric cast. */
    uint32_t *codes;
    size_t code_shape[3], code_count;
    uint8_t *scales;
    size_t scale_shape[3], scale_count;
    initialized_tensor outer;
} nvfp_slab;

typedef struct { nvfp_slab gu, dn; } nvfp_slabs;

/* Host-side PackedMoE slab conversion only. hidden and intermediate must be
 * positive and multiples of 16; max_experts bounds each present slab. Accepts
 * uint8/int8 codes and scales, FP16/FP32 outer, C or Fortran order. Shapes:
 * gu=(E,2*intermediate,hidden/2), dn=(E,hidden,intermediate/2),
 * corresponding scales use columns/16 and outer=(E,).
 * Missing codes means absent, as in Python (orphan scales/outer ignored).
 * Zero-initialize dst. Failure preserves dst; success replaces it with owned
 * host storage. Not UnifiedMoESide packing, map handling, or inference. */
int nvfp_slabs_init(nvfp_slabs *dst, const checkpoint_part *layer,
                    size_t hidden, size_t intermediate, size_t max_experts);
void nvfp_slabs_free(nvfp_slabs *dst);

#endif
