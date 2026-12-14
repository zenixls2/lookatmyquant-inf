#ifndef NATIVE_QWEN4_HOT_PLAN_H
#define NATIVE_QWEN4_HOT_PLAN_H
#include "native_qwen4_hot_index.h"
#include "native_qwen4_route_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NATIVE_QWEN4_HOT_ALIGNMENT=64,
    NATIVE_QWEN4_HOT_MAX_COPIES=256*7,
    NATIVE_QWEN4_HOT_MAX_BYTES=256*(786432+2048+128+524288+4096+64+256)
};

typedef struct {
    size_t file_offset, slab_offset, bytes;
} native_qwen4_hot_copy;

typedef struct {
    native_qwen4_binding gu, dn; /* zero format_id for cold experts */
} native_qwen4_hot_binding;

typedef struct {
    int fd; /* borrowed from index; keep index and archive alive and immutable */
    uint32_t layer, count, gu_disabled, dn_disabled;
    native_qwen4_part gu_s_in; /* separate I8 input file span, not in slab */
    size_t slab_bytes, copy_count;
    native_qwen4_hot_copy copies[NATIVE_QWEN4_HOT_MAX_COPIES];
    native_qwen4_hot_binding experts[256];
} native_qwen4_hot_plan;

/* Reads only fmt, hot_slot and eids (<=4608 bytes/layer). No slab allocation.
 * Copies are in ascending expert order, GU then DN: codes, scales, DN-only
 * input signs, output signs. Load verbatim into a dedicated slab at offset
 * zero. Each destination is 64-byte aligned with no gaps. Returns NULL
 * with errno on invalid metadata or I/O failure. Treat result as immutable. */
native_qwen4_hot_plan *native_qwen4_hot_plan_create(
    const native_qwen4_hot_index *index,uint32_t layer);
void native_qwen4_hot_plan_destroy(native_qwen4_hot_plan *plan);

/* scatter is the original token*8 + top-k slot, rows=1..4. Returns 0,
 * ENOENT for a cold expert, or EINVAL; out is unchanged on failure. */
int native_qwen4_hot_plan_job(const native_qwen4_hot_plan *plan,uint32_t expert,
    uint32_t scatter,size_t rows,native_qwen4_route_job *out);

#ifdef __cplusplus
}
#endif
#endif
