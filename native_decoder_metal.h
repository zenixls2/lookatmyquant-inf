#ifndef NATIVE_DECODER_METAL_H
#define NATIVE_DECODER_METAL_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>

/* State-major block and query-major output storage, each with stride
 * span_rows*width. Pass a buffer view offset to the row span's first row.
 * Scratch is compact. Gates use FP32 activation arithmetic and original
 * host-order BF16 checkpoint matrices (NATIVE_GATE_FP32 reference).
 * Message kernels reduce in parallel, so FP32 summation order differs
 * from the serial reference. The opt-in weighted message operation instead
 * uses FP16 projection operands/results with FP32 accumulation and fused RMS. */
typedef struct {
    uint32_t rows, width, span_rows, blocks, queries, rank, weighted;
    float eps;
} native_decoder_config;

typedef enum {
    ND_COPY, ND_ADD, ND_RMS, ND_DEPTH, ND_MESSAGE
} native_decoder_op;

static inline int native_decoder_depth_fused_shape(native_decoder_config c) {
    return c.width==2304 && c.queries>=1 && c.queries<=4 && c.blocks<=7;
}

enum { ND_BUFFER_COUNT = 8 };
/* Slots:
 * COPY: input, output
 * ADD: left, right, output
 * RMS: input, optional weight (nil means unweighted), output
 * DEPTH: blocks (nil for zero blocks), partial, query, scores scratch,
 *        output. Apply weighted final RMS separately.
 * MESSAGE: hidden, message, down BF16, forget BF16, message BF16,
 *          cat scratch, down scratch, output.
 * MESSAGE with weighted=1: FP16 down, packed FP16 forget/message, FP32
 *          norm weight, half cat/up scratch, half down scratch, normalized output.
 * All byte counts cover the entire accessed interval, including stride gaps. */
static inline int native_decoder_sizes(native_decoder_op op, native_decoder_config c,
    size_t bytes[ND_BUFFER_COUNT]) {
    if (!bytes || !c.rows || !c.width || c.rows>UINT32_MAX/c.width) return 0;
    for (unsigned i=0;i<ND_BUFFER_COUNT;++i) bytes[i]=0;
    size_t row=(size_t)c.rows*c.width*4;
    switch (op) {
    case ND_COPY: bytes[0]=bytes[1]=row; return 1;
    case ND_ADD: bytes[0]=bytes[1]=bytes[2]=row; return 1;
    case ND_RMS:
        if (!isfinite(c.eps) || c.eps<=0 || c.weighted>1) return 0;
        bytes[0]=bytes[2]=row; bytes[1]=c.weighted?(size_t)c.width*4:0; return 1;
    case ND_DEPTH: {
        if (c.span_rows<c.rows || c.span_rows>UINT32_MAX/c.width ||
            !c.queries || c.blocks==UINT32_MAX) return 0;
        uint64_t stride=(uint64_t)c.span_rows*c.width;
        uint64_t states=(uint64_t)c.blocks+1;
        if (c.blocks>UINT32_MAX/stride || c.queries>UINT32_MAX/stride ||
            c.queries>UINT32_MAX/c.rows || states>UINT32_MAX/(c.queries*c.rows)) return 0;
        bytes[0]=c.blocks?((c.blocks-1)*stride*4+row):0;
        bytes[1]=row; bytes[2]=(size_t)c.queries*c.width*4;
        bytes[3]=(size_t)c.queries*c.rows*states*8;
        bytes[4]=(c.queries-1)*stride*4+row;
        return 1;
    }
    case ND_MESSAGE:
        if (!c.rank || c.width>UINT32_MAX/2 || c.rows>UINT32_MAX/(2*c.width) ||
            c.rank>UINT32_MAX/(2*c.width) || c.rows>UINT32_MAX/c.rank) return 0;
        bytes[0]=bytes[1]=bytes[7]=row;
        bytes[2]=(size_t)c.rank*c.width*4;
        if (c.weighted>1) return 0;
        if (c.weighted) {
            if (c.width!=2304 || c.rank!=64 || !isfinite(c.eps) || c.eps<=0) return 0;
            bytes[3]=(size_t)c.rank*c.width*4; bytes[4]=(size_t)c.width*4;
        } else bytes[3]=bytes[4]=(size_t)c.rank*c.width*2;
        bytes[5]=c.weighted?row:row*2;
        bytes[6]=(size_t)c.rows*c.rank*(c.weighted?2:4); return 1;
    default: return 0;
    }
}

#ifdef __OBJC__
#import <Metal/Metal.h>
typedef struct { id<MTLBuffer> __unsafe_unretained buffer; size_t offset; } native_decoder_view;
/* Pipeline order per operation: native_decoder_copy/add/rms;
 * native_decoder_depth_scores, native_decoder_depth_blend;
 * alternatively, both _simd variants with matching pipeline descriptor labels
 * (FP32 reductions reordered; checkpoint opt-in NATIVE_DECODER_DEPTH_SIMD=1);
 * NATIVE_DECODER_DEPTH_REUSE=1 uses the same score pipeline, followed by
 * native_decoder_depth_prepare (or _prepare_simd to match the score mode)
 * and native_decoder_depth_blend_prepared, all with matching descriptor labels.
 * This overwrites score slots in scratch with softmax weights.
 * Alternatively supply a single labeled native_decoder_depth_fused pipeline
 * for width 2304, up to four queries and seven blocks. It uses the bridge's
 * raw dot, inverse RMS and weighted-value arithmetic, without scratch.
 * native_decoder_message_cat, native_decoder_message_down,
 * native_decoder_message_blend (or _blend_rank64 with
 * NATIVE_DECODER_MESSAGE_RANK64=1). With weighted=1 supply four labeled
 * native_decoder_message_half_{cat,down,up,norm} pipelines in that order.
 * No allocation, submission or readback.
 * RMS may additionally supply native_decoder_rms_simd in slot 1, using
 * a parallel FP32 sum (different rounding order). Unsupported SIMD
 * execution widths/threadgroup sizes fall back to slot 0.
 * Slot 1 may instead contain a labeled native_decoder_rms_cached_2304 or
 * native_decoder_rms_cached_mlx_2304 pipeline (128 or 576 threads).
 * In that case supply slot 2 as nil or the ordinary SIMD fallback.
 * Other widths and unsupported cached dispatches use slot 2 or slot 0.
 * All active views must be disjoint; optional buffers use nil and offset 0.
 * Caller owns all resources until command completion. */
int native_decoder_encode(id<MTLComputeCommandEncoder> encoder,
    native_decoder_op op, native_decoder_config config,
    id<MTLComputePipelineState> const pipelines[],
    const native_decoder_view views[ND_BUFFER_COUNT]);
#endif
#endif
