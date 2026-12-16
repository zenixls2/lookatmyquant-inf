#include "native_qwen4_route_layout.h"
#include <errno.h>
#include <string.h>

int native_qwen4_route_keys(const native_qwen4_index *index, uint32_t layer,
    const uint32_t *experts, const uint8_t *hot, size_t count, size_t rows,
    const native_qwen4_cold_stats *stats, native_qwen4_route_layout *out) {
    const native_qwen4_archive *a = native_qwen4_index_archive(index);
    if (!a || layer >= a->files || !experts || !hot || !out || !stats ||
        !stats->slots || !stats->slot_bytes || stats->slot_bytes % 4096 ||
        stats->slots > SIZE_MAX / stats->slot_bytes ||
        stats->slab_bytes != stats->slots * stats->slot_bytes ||
        !rows || rows > NATIVE_QWEN4_ROWS ||
        count != rows * NATIVE_QWEN4_TOPK) return EINVAL;
    native_qwen4_route_layout l = {.slab_bytes=stats->slab_bytes, .slot_bytes=stats->slot_bytes};
    for (size_t i = 0; i < count; ++i) {
        if (experts[i] >= 256 || hot[i] > 1) return EINVAL;
        if (hot[i]) {
            l.keys[i] = UINT32_MAX;
            continue;
        }
        if (!native_qwen4_index_lookup(index, layer, experts[i], &l.entries[i]))
            return ENOENT;
        l.keys[i] = l.entries[i].key;
    }
    if (!native_qwen4_plan_routes(l.keys, count, rows, a->count, stats->slots, &l.plan))
        return errno;
    *out = l;
    return 0;
}

static int bind_side(const native_qwen4_packed_projection *p, int dn,
                     native_qwen4_stage_range range, native_qwen4_binding *out) {
    /* 0abf32d8cfdf runtime_mlx/inkling/fast_kernels.py FMT_ID, imported
     * as FK_FMT_ID by qwen4/model.py; not the archive codec's IDs. */
    static const uint32_t fid[] = {0, 0, 4, 5, 6};
    if (p->rtr_bits < 2 || p->rtr_bits > (dn ? 4u : 3u)) return EINVAL;
    native_qwen4_part parts[] = {p->codes, p->scales, p->s_in_bits, p->s_out_bits};
    for (unsigned i = 0; i < 4; ++i)
        if (parts[i].offset > range.bytes || parts[i].bytes > range.bytes - parts[i].offset)
            return EINVAL;
    uint64_t base = range.offset;
    uint64_t code = base + p->codes.offset, scale = base + p->scales.offset;
    if (code % 4 || scale % 2) return EINVAL;
    if (code/4 > UINT32_MAX || scale/2 > UINT32_MAX ||
        p->codes.bytes/4 - 1 > UINT32_MAX - code/4 ||
        p->scales.bytes/2 - 1 > UINT32_MAX - scale/2) return EOVERFLOW;
    *out = (native_qwen4_binding){fid[p->rtr_bits], code/4, scale/2,
                                  p->s_in_bits, p->s_out_bits};
    if (dn) out->s_in_bits.offset += base;
    out->s_out_bits.offset += base;
    return 0;
}

int native_qwen4_route_bind(const native_qwen4_route_layout *l,
    const native_qwen4_stage_range *ranges, size_t views,
    const native_qwen4_projection *jobs, size_t count, native_qwen4_route_job *out) {
    if (!l || !ranges || !jobs || !out || !views || views > NATIVE_QWEN4_TOPK ||
        !count || count > NATIVE_QWEN4_TOPK) return EINVAL;
    /* Find this chunk by its unique first scatter. Verify the complete
     * batch's view order and sizes, including views used in other chunks. */
    const native_qwen4_route_plan *p = &l->plan;
    size_t first = 0, total = p->job_offset[p->batches];
    while (first < total && p->jobs[first].scatter != jobs[0].scatter) ++first;
    if (first == total) return EINVAL;
    size_t b = 0;
    while (p->job_offset[b+1] <= first) ++b;
    size_t expected = p->unique - b*p->width;
    if (views != (expected < p->width ? expected : p->width) ||
        first + count > p->job_offset[b+1]) return EINVAL;
    for (size_t i = 0; i < views; ++i) {
        native_qwen4_stage_range r = ranges[i];
        if (r.offset > l->slab_bytes || r.bytes > l->slab_bytes - r.offset)
            return EOVERFLOW;
        if (!r.bytes || r.bytes > l->slot_bytes || r.offset % l->slot_bytes) return EINVAL;
        for (size_t j = 0; j < i; ++j)
            if (r.offset == ranges[j].offset) return EINVAL;
    }
    for (size_t i = p->job_offset[b]; i < p->job_offset[b+1]; ++i) {
        const native_qwen4_expert *e = &l->entries[p->jobs[i].scatter];
        /* index_lookup certifies contiguous parts ending at DN output signs. */
        native_qwen4_part end = e->dn.s_out_bits;
        uint64_t bytes = ranges[p->jobs[i].view].bytes;
        if (end.offset > bytes || bytes - end.offset != end.bytes) return EINVAL;
    }
    native_qwen4_route_job result[NATIVE_QWEN4_TOPK];
    for (size_t i = 0; i < count; ++i) {
        unsigned j = jobs[i].scatter, v = jobs[i].view;
        if (j != p->jobs[first+i].scatter || v != p->jobs[first+i].view) return EINVAL;
        const native_qwen4_expert *e = &l->entries[j];
        result[i].token = j / NATIVE_QWEN4_TOPK;
        result[i].scatter = j;
        int error = bind_side(&e->gu, 0, ranges[v], &result[i].gu);
        if (!error) error = bind_side(&e->dn, 1, ranges[v], &result[i].dn);
        if (error) return error;
    }
    memcpy(out, result, count * sizeof(*out));
    return 0;
}
