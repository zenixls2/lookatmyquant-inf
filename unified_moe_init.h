#ifndef UNIFIED_MOE_INIT_H
#define UNIFIED_MOE_INIT_H

#include "expert_init.h"
#include <stdint.h>

/* Host-only, owned result. FP16 scales are native-endian IEEE half bit patterns.
 * NVFP4 FP16 outer values are widened exactly except NaNs, whose sign and
 * shifted payload are retained and whose binary32 quiet bit is set. FP32
 * outer values are copied bit-for-bit. Python/MLX NaN payloads may differ.
 * Offsets are element indices into codes and scales, not byte offsets. */
typedef struct {
    size_t m_rows, n_cols, groups, code_count, scale_count;
    uint32_t format_mask;
    uint32_t *codes, *expert_fid, *kernel_fid, *code_offset, *scale_offset;
    uint16_t *scales;
    int has_nvfp4;
    size_t nv_scale_count;
    uint8_t *nv_scales;
    uint32_t *nv_scale_offset;
    float *nv_outer;
} unified_moe_layout;

/* Slice of UnifiedMoESide: 128 experts, formats 0..13. Takes validated mappings
 * and borrowed tensors from expert_init_load. m_rows is the full row count.
 * See UNIFIED_MOE_INIT.md for the bounded NVFP4 and other input formats.
 * Zero-initialize dst; failure preserves it. Success owns all result buffers. */
int unified_moe_init(unified_moe_layout *dst, const expert_side *side,
                     size_t m_rows, size_t n_cols);
void unified_moe_free(unified_moe_layout *dst);
#endif
