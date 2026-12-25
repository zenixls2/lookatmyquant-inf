#ifndef NATIVE_DENSE_PROJECTION_METAL_H
#define NATIVE_DENSE_PROJECTION_METAL_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct {
    /* As in initialized_linear, g=1 k=5/7 denotes a two-column period. */
    uint32_t tokens, n, m, k, g, out_rot, word_interleaved;
} native_dense_projection_config;

/* Four rows share each aligned word vector. Leave unsupported shapes in
 * checkpoint order so partial row groups need no padding. */
static inline int native_dense_projection_interleave_supported(native_dense_projection_config c) {
    return c.n==2304 && c.m && c.m%4==0 &&
        ((c.k==3 && c.g==2) || (c.k==4 && c.g==1));
}

static inline void native_dense_projection_interleave_codes(void *dst, const void *src,
    native_dense_projection_config c) {
    size_t words=c.n*c.k/32;
    for (size_t row=0;row<c.m;row+=4)
        for (size_t word=0;word<words;++word)
            for (size_t r=0;r<4;++r)
                memcpy((char *)dst+4*(row*words+word*4+r),
                       (const char *)src+4*((row+r)*words+word),4);
}

/* Window kernel processes two token rows per packed-weight traversal. */
static inline int native_dense_projection_window_supported(native_dense_projection_config c) {
    return c.n >= 16 && c.n % 16 == 0;
}

static inline size_t native_dense_projection_tasks(native_dense_projection_config c, int window) {
    size_t tokens=c.tokens;
    if (window==3) tokens=(tokens+3)/4;
    else if (window) tokens=(tokens+1)/2;
    return tokens*((c.m+3u)/4u);
}

enum native_dense_projection_buffer {
    NDP_INPUT, NDP_CODES, NDP_SCALES, NDP_TABLE, NDP_SIGNS_IN,
    NDP_SIGNS_OUT, NDP_SCRATCH, NDP_OUTPUT, NDP_BUFFER_COUNT
};

enum { NDP_ATTENTION_COUNT = 5 };

static inline uint32_t native_dense_rotation_factor(uint32_t n) {
    if (n==2304 || n==1152) return 72;
    if (n==3072 || n==384) return 12;
    return n && !(n&(n-1)) && n<=3072 ? 1 : 0;
}

/* FP32 activations/signs/output, FP16 scales and trellis LUT, FP32 LM
 * levels; codes are native little-endian checkpoint bytes/words. */
static inline int native_dense_projection_sizes(native_dense_projection_config c,
    size_t bytes[NDP_BUFFER_COUNT]) {
    if (!bytes || !c.tokens || !c.m || c.m>16384 || !native_dense_rotation_factor(c.n) ||
        c.out_rot>1 || (c.out_rot && !native_dense_rotation_factor(c.m)) ||
        c.word_interleaved>1 || (c.word_interleaved && !native_dense_projection_interleave_supported(c)) ||
        c.tokens>UINT32_MAX/c.n || c.tokens>UINT32_MAX/c.m) return 0;
    uint32_t entries, period=1;
    if (!c.g && (c.k==5 || c.k==6 || c.k==8)) entries=1u<<c.k;
    else if ((c.g==4 && c.k==2) || (c.g==2 && c.k==3)) entries=2048;
    else if (c.g==1 && c.k>=2 && c.k<=4) entries=4096;
    else if (c.g==1 && (c.k==5 || c.k==7)) { entries=4096; period=2; }
    else return 0;
    uint32_t bits=c.n/period*c.k;
    if (c.n%period || bits%((c.g || c.k==5)?32:8) || (c.g && c.n%c.g)) return 0;
    bytes[NDP_INPUT]=bytes[NDP_SCRATCH]=(size_t)c.tokens*c.n*4;
    bytes[NDP_OUTPUT]=(size_t)c.tokens*c.m*4;
    bytes[NDP_CODES]=(size_t)c.m*bits/8;
    bytes[NDP_SCALES]=(size_t)c.m*2;
    bytes[NDP_TABLE]=(size_t)entries*(c.g?2:4);
    bytes[NDP_SIGNS_IN]=(size_t)c.n*4;
    bytes[NDP_SIGNS_OUT]=c.out_rot?(size_t)c.m*4:0;
    return 1;
}
#ifdef __OBJC__
#import <Metal/Metal.h>
/* Compile once per device; no MLX, command submission or readback. */
id<MTLLibrary> native_dense_projection_library(id<MTLDevice> device, NSError **error);
/* Internal reusable rotation dispatch; caller validates sizes and pipeline. */
void native_dense_rotation_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, uint32_t tokens, uint32_t n,
    uint32_t inverse, id<MTLBuffer> input, id<MTLBuffer> signs, id<MTLBuffer> output);
/* Caller provides offset-zero buffers, ordinary serial compute encoder,
 * pipelines named native_dense_rotate and native_dense_project. SIGNS_OUT
 * may be nil when out_rot is zero. Scratch and output must be distinct. */
int native_dense_projection_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    native_dense_projection_config config,
    id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]);
/* Opt-in; project must be the native_dense_project_window pipeline. */
int native_dense_projection_encode_window(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    native_dense_projection_config config,
    id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]);
/* Opt-in 2–8 tokens, four-token exact packed reuse. */
int native_dense_projection_encode_reuse4(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    native_dense_projection_config config,
    id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]);
/* Opt-in serial-order O projection (n=3072): native_dense_rotate3072 for input,
 * native_dense_project_o for full-SIMD packed windows, generic rotate
 * for optional inverse output rotation. */
int native_dense_projection_encode_o(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> rotate3072,
    id<MTLComputePipelineState> project, native_dense_projection_config config,
    id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]);
/* Same full-SIMD lane/reduction order, two rows per packed traversal. */
int native_dense_projection_encode_o_pair(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> rotate3072,
    id<MTLComputePipelineState> project, native_dense_projection_config config,
    id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]);
/* Serial-order grouped input rotations (independent signs) and QKV7 packed windows.
 * The Paley buffer contains native_rotation_paley72's FP32 matrix. */
int native_dense_attention_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> grouped_rotate,
    id<MTLComputePipelineState> grouped_project, id<MTLBuffer> paley,
    const native_dense_projection_config configs[NDP_ATTENTION_COUNT],
    id<MTLBuffer> const buffers[NDP_ATTENTION_COUNT][NDP_BUFFER_COUNT]);
#endif
#endif
