#ifndef NATIVE_QWEN4_ROUTE_LAYOUT_H
#define NATIVE_QWEN4_ROUTE_LAYOUT_H
#include "native_qwen4_index.h"
#include "native_qwen4_route_stage.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t keys[NATIVE_QWEN4_ROUTES];
    native_qwen4_expert entries[NATIVE_QWEN4_ROUTES];
    native_qwen4_route_plan plan;
    size_t slab_bytes, slot_bytes;
} native_qwen4_route_layout;

typedef struct {
    uint32_t format_id, code_word, scale_half;
    native_qwen4_part s_in_bits, s_out_bits; /* absolute slab byte spans */
} native_qwen4_binding;

typedef struct {
    uint32_t token, scatter;
    native_qwen4_binding gu, dn;
} native_qwen4_route_job;

/* Return 0 on success, positive errno on error (emit convention); outputs
 * unchanged on failure. Use stats from the stage built from this index.
 * hot[i] is explicitly 0 or 1 per route. Pass layout.keys to stage_run
 * with the same count and rows. Keep layout immutable through that call. */
int native_qwen4_route_keys(const native_qwen4_index *index, uint32_t layer,
    const uint32_t *experts, const uint8_t *hot, size_t count, size_t rows,
    const native_qwen4_cold_stats *stats, native_qwen4_route_layout *out);
/* Inside emit, pass its unmodified ranges and jobs. out holds count entries.
 * Each job needs its own activation/output; offsets expire at the stage fence. */
int native_qwen4_route_bind(const native_qwen4_route_layout *layout,
    const native_qwen4_stage_range *ranges, size_t views,
    const native_qwen4_projection *jobs, size_t count, native_qwen4_route_job *out);

#ifdef __cplusplus
}
#endif
#endif
