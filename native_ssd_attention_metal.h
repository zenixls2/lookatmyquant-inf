#ifndef NATIVE_SSD_ATTENTION_METAL_H
#define NATIVE_SSD_ATTENTION_METAL_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#define NATIVE_SSD_PAGE_TOKENS 8u
#define NATIVE_SSD_PAGE_END UINT32_MAX

typedef struct {
    uint32_t tokens, heads, kv_heads, dim;
    uint32_t pages, selection_width, position0, window;
    uint32_t rel_extent, rel_dim;
    float scale;
} native_ssd_attention_config;

typedef struct {
    uint32_t position, count, kv_head;
} native_ssd_page;

/* Buffer indices: query, staged pages, descriptors, selections, sinks,
 * relative query, relative weights, output. All offsets zero. A dummy
 * element is required for an empty page slab or disabled relative bias. */
static inline int native_ssd_attention_sizes(native_ssd_attention_config *c,
    size_t bytes[8]) {
    if (!c || !bytes || !c->tokens || !c->heads || !c->kv_heads ||
        c->heads % c->kv_heads || (c->dim != 64 && c->dim != 128) ||
        !c->selection_width || c->position0 > INT32_MAX ||
        c->tokens-1 > INT32_MAX-c->position0 || c->window > INT32_MAX ||
        (!!c->rel_extent != !!c->rel_dim)) return 0;
    uint64_t rows = (uint64_t)c->tokens*c->heads;
    uint64_t page_elements = 2*NATIVE_SSD_PAGE_TOKENS*c->dim;
    if (rows > UINT32_MAX/c->dim || rows > UINT32_MAX/c->selection_width ||
        c->pages > UINT32_MAX/page_elements ||
        (c->rel_dim && (rows > UINT32_MAX/c->rel_dim ||
        c->rel_extent > UINT32_MAX/c->rel_dim || c->rel_dim > UINT32_MAX-31))) return 0;
    bytes[0] = bytes[7] = rows*c->dim*sizeof(float);
    bytes[1] = c->pages ? c->pages*page_elements*2 : 2;
    bytes[2] = c->pages ? (size_t)c->pages*sizeof(native_ssd_page) : sizeof(native_ssd_page);
    bytes[3] = rows*c->selection_width*sizeof(uint32_t);
    bytes[4] = rows*sizeof(float);
    bytes[5] = c->rel_dim ? rows*c->rel_dim*sizeof(float) : sizeof(float);
    bytes[6] = c->rel_dim ? (uint64_t)c->rel_extent*c->rel_dim*sizeof(float) : sizeof(float);
    c->scale = (float)(1.0/sqrt((double)c->dim));
    return 1;
}

/* Optional host-side validation of staged metadata before upload. Each row
 * contains chronological, nonoverlapping pages for its GQA KV head,
 * terminated by PAGE_END (or full width). Descriptors may be shared across rows. */
static inline int native_ssd_attention_validate(native_ssd_attention_config c,
    const native_ssd_page *pages, const uint32_t *selection) {
    size_t bytes[8];
    if (!native_ssd_attention_sizes(&c,bytes) || !selection || (c.pages && !pages)) return 0;
    for (uint32_t i=0; i<c.pages; ++i) {
        native_ssd_page p=pages[i];
        if (!p.count || p.count>NATIVE_SSD_PAGE_TOKENS || p.kv_head>=c.kv_heads ||
            p.position>INT32_MAX || p.count-1>INT32_MAX-p.position) return 0;
    }
    uint32_t rows=c.tokens*c.heads;
    for (uint32_t row=0; row<rows; ++row) {
        uint32_t end=0, head=(row%c.heads)/(c.heads/c.kv_heads);
        for (uint32_t j=0; j<c.selection_width; ++j) {
            uint32_t index=selection[row*c.selection_width+j];
            if (index==NATIVE_SSD_PAGE_END) break;
            if (index>=c.pages) return 0;
            native_ssd_page p=pages[index];
            if (p.kv_head!=head || p.position<end) return 0;
            end=p.position+p.count;
        }
    }
    return 1;
}

/* Staged history strictly precedes position0. Current K/V are separate
 * token-major FP16 buffers [tokens, kv_heads, dim], produced on the GPU.
 * align_rows selects the native KV aligned causal/window stream; otherwise
 * retain the native finite-mask sentinel for selected history and full tail.
 * Array indices 0..7 are unchanged; 8 and 9 are current K and V. */
typedef struct {
    native_ssd_attention_config history;
    uint32_t align_rows;
} native_ssd_attention_tail_config;

typedef struct {
    native_ssd_attention_tail_config tail;
    uint32_t ring_capacity, ring_count, ring_start;
} native_ssd_attention_ring_config;

static inline int native_ssd_attention_tail_sizes(native_ssd_attention_tail_config *c,
    size_t bytes[10]);

static inline int native_ssd_attention_ring_sizes(native_ssd_attention_ring_config *c,
    size_t bytes[12]) {
    if (!c || !native_ssd_attention_tail_sizes(&c->tail,bytes) ||
        !c->ring_capacity || c->ring_start>=c->ring_capacity ||
        c->ring_count>c->tail.history.position0 ||
        c->ring_count>c->ring_capacity ||
        c->tail.history.tokens>c->ring_capacity-c->ring_count ||
        (uint64_t)c->ring_capacity*c->tail.history.kv_heads>UINT32_MAX/c->tail.history.dim)
        return 0;
    bytes[10]=bytes[11]=(size_t)c->ring_capacity*c->tail.history.kv_heads*c->tail.history.dim*2;
    return 1;
}

static inline int native_ssd_attention_tail_sizes(native_ssd_attention_tail_config *c,
    size_t bytes[10]) {
    if (!c || c->align_rows > 1 || !native_ssd_attention_sizes(&c->history,bytes))
        return 0;
    bytes[8] = bytes[9] = (size_t)c->history.tokens*c->history.kv_heads*c->history.dim*2;
    return 1;
}

static inline int native_ssd_attention_tail_validate(native_ssd_attention_tail_config c,
    const native_ssd_page *pages, const uint32_t *selection) {
    size_t bytes[10];
    if (!native_ssd_attention_tail_sizes(&c,bytes) ||
        !native_ssd_attention_validate(c.history,pages,selection)) return 0;
    for (uint32_t i=0; i<c.history.pages; ++i)
        if (pages[i].position+pages[i].count > c.history.position0) return 0;
    return 1;
}

#ifdef __OBJC__
#import <Metal/Metal.h>
/* Caller owns pipeline, serial encoder and command buffer. No allocation,
 * submission, wait, disk access, or readback. Keep resources alive until
 * completion; use tracked hazards or caller-provided synchronization. */
int native_ssd_attention_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_ssd_attention_config config,
    id<MTLBuffer> const buffers[8]);
/* Pipeline function: native_ssd_attention_tail. Same lifetime and encoder
 * responsibilities as native_ssd_attention_encode. No tail readback. */
int native_ssd_attention_tail_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_ssd_attention_tail_config config,
    id<MTLBuffer> const buffers[10]);
int native_ssd_attention_ring_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_ssd_attention_ring_config config,
    id<MTLBuffer> const buffers[12]);
int native_ssd_attention_ring_ordered_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> compact, id<MTLComputePipelineState> partial,
    id<MTLComputePipelineState> reduce, int grouped, native_ssd_attention_ring_config config,
    id<MTLBuffer> const buffers[12], id<MTLBuffer> scratch);
#endif
#endif
