#ifndef NATIVE_SSD_SLOT_H
#define NATIVE_SSD_SLOT_H
#include "native_ssd_attention_metal.h"

#define NATIVE_SSD_HEADS 8u
#define NATIVE_SSD_DIM 128u
#define NATIVE_SSD_PAGE_BYTES 4096u
#define NATIVE_SSD_ALL_PAGES UINT32_MAX
#define NATIVE_SSD_MAX_READ_WORKERS 32u

typedef struct native_ssd_slot native_ssd_slot;
typedef struct native_ssd_stage native_ssd_stage;
typedef struct {
    uint64_t read_bytes, write_bytes, page_hits;
    uint32_t length, index_bytes, hot_bytes;
    uint64_t file_bytes;
    int nocache;
} native_ssd_stats;

typedef struct {
    uint32_t historical_end, local_start, visible_end;
} native_ssd_visibility;

typedef struct {
    uint32_t page_count, selection_width;
    const uint16_t *pages;
    const native_ssd_page *descriptors;
    const uint32_t *selection;
} native_ssd_staged;

/* Single owner; anonymous scratch file. Returns NULL on failure (errno).
 * FP16 input is contiguous [2,8,count,128] in native little-endian order.
 * Capacities are explicit, no allocations after creation. */
native_ssd_slot *native_ssd_slot_create(const char *directory, uint32_t max_positions,
                                       uint32_t hot_pages, int nocache);
void native_ssd_slot_destroy(native_ssd_slot *slot);
int native_ssd_slot_append(native_ssd_slot *slot, uint32_t start, uint32_t count,
                           const uint16_t *kv);
int native_ssd_slot_truncate(native_ssd_slot *slot, uint32_t length);
/* Non-prefix paths require caller-owned scratch of at least
 * 2*8*path_count*128 FP16 elements. Prefix acceptance needs no scratch. */
int native_ssd_slot_commit_path(native_ssd_slot *slot, uint32_t base,
                                uint32_t block_len, const uint32_t *path,
                                uint32_t path_count, uint16_t *scratch,
                                size_t scratch_elements);
int native_ssd_slot_stats(native_ssd_slot *slot, native_ssd_stats *stats);

/* Publish accepted GPU rows at a completed command/window boundary.
 * Each pair uses separate K/V planes. If ring_capacity is zero, planes
 * are token-major [accepted,8,dim]. Otherwise they are head-major
 * [8,ring_capacity,dim], starting at physical ring_start and wrapping.
 * All slots must have length base. On failure all logical lengths remain
 * base, even if rejected physical bytes were written. No GPU access here. */
typedef struct {
    native_ssd_slot *slot;
    const uint16_t *keys, *values;
    uint32_t dim;
    uint32_t ring_capacity, ring_start;
} native_ssd_append_source;
int native_ssd_slot_group_append(const native_ssd_append_source *sources,
    size_t count, uint32_t base, uint32_t accepted);

/* Capacity bounds apply to actual selections and their deduplicated union.
 * Result pointers are owned by stage and valid until next run/destroy.
 * Queries [tokens,heads,dim], dim=64 or 128, heads divisible by 8.
 * Per-token visibility matches SSDSlot.select; visible_end=slot length for
 * full tail selection. top_pages=ALL_PAGES disables ranking.
 * Return 1 on success, 0 with errno on failure (including ENOSPC). */
native_ssd_stage *native_ssd_stage_create(uint32_t max_rows, uint32_t max_width,
                                         uint32_t max_pages);
/* Default one; bounded parallel pread for slots with no application hot cache.
 * Runs synchronously, with all workers joined before returning. */
int native_ssd_stage_set_read_workers(native_ssd_stage *stage, uint32_t workers);
void native_ssd_stage_destroy(native_ssd_stage *stage);
uint64_t native_ssd_stage_allocated_bytes(const native_ssd_stage *stage);
int native_ssd_stage_run(native_ssd_stage *stage, native_ssd_slot *slot,
                         const float *queries, uint32_t tokens, uint32_t heads,
                         uint32_t dim, const native_ssd_visibility *visibility,
                         uint32_t sink_tokens, uint32_t top_pages,
                         native_ssd_staged *result);
/* Query-independent policy for a decoder boundary. Select sink, mandatory
 * local historical pages, and up to recent_pages additional older pages
 * (newest first, emitted chronologically). Only committed SSD rows enter
 * the snapshot; the GPU must handle current tail separately. */
int native_ssd_stage_prefetch(native_ssd_stage *stage, native_ssd_slot *slot,
    uint32_t tokens, uint32_t heads, uint32_t dim,
    const native_ssd_visibility *visibility, uint32_t sink_tokens,
    uint32_t recent_pages, native_ssd_staged *result);

/* Exact partition of the boundary prefetch (local_start == base).
 * Sink pages precede the resident recent suffix, including partial pages.
 * The caller must reserve recent_pages*8+7+command_rows physical ring rows. */
static inline uint32_t native_ssd_recent_start(uint32_t base, uint32_t sink_tokens,
    uint32_t recent_pages) {
    uint32_t sink_blocks=sink_tokens/8+!!(sink_tokens%8);
    uint32_t full_blocks=base/8;
    uint32_t recent_begin=full_blocks>recent_pages?full_blocks-recent_pages:0;
    uint32_t begin=sink_blocks>recent_begin?sink_blocks:recent_begin;
    return begin>full_blocks?base:begin*8;
}
/* Stage only the sink portion of that partition, never recent archive pages.
 * Supports decoder command widths 1..8. */
int native_ssd_stage_sink(native_ssd_stage *stage, native_ssd_slot *slot,
    uint32_t tokens, uint32_t heads, uint32_t dim, uint32_t sink_tokens,
    native_ssd_staged *result);

/* Per-slot snapshot in caller-owned GPU-visible buffers. Zero initialize and
 * clear on reset/truncation of committed history. Heads, dim and sink policy
 * must remain fixed for the lifetime of a snapshot. The caller supplies slabs
 * sized for ceil(sink_tokens/8)*8 pages and tokens*heads selections of width
 * max(1,ceil(sink_tokens/8)). No buffers are allocated here. */
typedef struct {
    uint32_t length, page_count, selection_width;
} native_ssd_sink_retention;
int native_ssd_stage_sink_retained(native_ssd_stage *stage, native_ssd_slot *slot,
    uint32_t tokens, uint32_t heads, uint32_t dim, uint32_t sink_tokens,
    native_ssd_sink_retention *retention, uint16_t *pages,
    native_ssd_page *descriptors, uint32_t *selection, native_ssd_staged *result);
#endif
