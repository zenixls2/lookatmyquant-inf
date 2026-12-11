#ifndef NATIVE_SSD_STREAM_METAL_H
#define NATIVE_SSD_STREAM_METAL_H
#include "native_ssd_attention_metal.h"

/* Experimental online softmax over repeated bounded payload chunks.
 * Buffers 0..11 match ring_encode; 12 is weighted sum [rows,dim] float,
 * 13 is [rows,2] float (maximum, partition). These are persistent.
 * phase 0 resets; phase 1 accumulates this chunk; phase 2 adds ring/current
 * tail and sink exactly once and writes output. No allocations/submissions.
 * Caller owns chunk uniqueness/visibility and must drain GPU consumption
 * before overwriting its shared payload slab. Reordering changes rounding;
 * this is not the qualified ordered production attention path.
 * Partition readback is NOT a certified lower bound for adaptive stopping. */
enum {
    NATIVE_SSD_STREAM_RESET=0,
    NATIVE_SSD_STREAM_CHUNK=1,
    NATIVE_SSD_STREAM_FINISH=2
};
static inline int native_ssd_stream_sizes(native_ssd_attention_ring_config *c,
    size_t bytes[14]) {
    if (!bytes || !native_ssd_attention_ring_sizes(c,bytes)) return 0;
    bytes[12]=bytes[7];
    bytes[13]=(size_t)c->tail.history.tokens*c->tail.history.heads*2*sizeof(float);
    return 1;
}
#ifdef __OBJC__
int native_ssd_stream_encode(id<MTLComputeCommandEncoder>,
    id<MTLComputePipelineState>, native_ssd_attention_ring_config,
    uint32_t phase, id<MTLBuffer> const buffers[14]);
#endif
#endif
