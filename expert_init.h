#ifndef EXPERT_INIT_H
#define EXPERT_INIT_H

#include "checkpoint_store.h"
#include "inkling_format.h"
#include <stdint.h>

/* Descriptors borrow tensors from the checkpoint part; the part must remain
 * alive and unchanged until this object is destroyed or replaced. They are
 * source arrays, not converted MLX/GPU execution buffers. */
typedef struct {
    const tensor *codes, *scales, *outer;
    size_t locations;
} expert_slab;

typedef struct {
    size_t experts, groups;
    int has_row_groups;
    int32_t *fid;
    uint32_t *loc;
    /* Row-group array [experts, groups, 2], as converted int32, or NULL. */
    int32_t *row_groups;
    expert_slab slabs[INKLING_EXPERT_COUNT];
    const tensor *signs_out;
} expert_side;

typedef struct {
    expert_side gu, dn;
} expert_init;

/* Zero-initialize dst. On failure, dst and borrowed checkpoint are unchanged.
 * expert_count is the model's number of experts; successful replacement
 * invalidates all pointers into the previous dst. */
int expert_init_load(expert_init *dst, const checkpoint_part *part,
                     size_t expert_count);
void expert_init_free(expert_init *dst);

/* PackedMoE fallback tuples in ascending format-ID order. Slabs borrow from
 * expert_init; LUTs borrow original checkpoint tensors (not fast LUT copies).
 * Both source objects and their checkpoint parts must remain alive and
 * unchanged and at stable addresses for the lifetime of this view. Moving or
 * replacing expert_init invalidates it. Parameters are immutable
 * process-lifetime data. No buffers are copied.
 * NVFP4 is separate in PackedMoE and is not included in these tuples. */
typedef struct {
    unsigned k, g, K; /* k=0 for periodic widths; use inkling_format_get(fid). */
    uint32_t hash_mult;
} expert_format_params;

typedef struct {
    unsigned fid;
    const expert_slab *slab;
    const tensor *lut;
    const expert_format_params *params;
} expert_fallback_slab;

typedef struct {
    size_t count;
    expert_fallback_slab slabs[INKLING_EXPERT_COUNT-1];
    const tensor *e2m1, *e4m3; /* Optional checkpoint tables for native NVFP4. */
} expert_fallback_side;

typedef struct {
    expert_fallback_side gu, dn;
} expert_fallback_view;

/* Bind every present non-NV slab, even when no expert maps to it. Fails if
 * its original LUT is absent. No tensor conversions or validation of LUT
 * contents are performed. On failure dst is unchanged; success replaces it.
 * No free is needed. */
int expert_fallback_bind(expert_fallback_view *dst, const expert_init *experts,
                         const checkpoint_part *luts);

#endif
