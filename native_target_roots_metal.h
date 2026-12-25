#ifndef NATIVE_TARGET_ROOTS_METAL_H
#define NATIVE_TARGET_ROOTS_METAL_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

typedef struct {
    uint32_t tokens, vocabulary, buckets;
    float eps;
} native_target_embedding_config;

enum native_target_embedding_buffer {
    NTE_IDS, NTE_INVERSE, NTE_HI, NTE_DIMS, NTE_CODES, NTE_SCALES,
    NTE_LEVELS, NTE_LUTS, NTE_SIGNS, NTE_NORM, NTE_OUTPUT, NTE_BUFFER_COUNT
};

typedef struct { uint32_t rows; double k; } native_target_head_bucket;
/* tiled: 0 = direct, 1 = persistent four-row, 2 = persistent eight-row register cache,
 * 3 = persistent four-row word-interleaved, 4 = persistent four-row paired tokens. */
typedef struct { uint32_t tokens, hidden, vocabulary, buckets; float cap; uint32_t tiled; } native_target_head_config;
enum native_target_head_buffer {
    NTH_CODES, NTH_SCALES, NTH_TABLE, NTH_SIGNS, NTH_BUCKET_BUFFER_COUNT
};

enum native_target_head_storage { NTH_SCALE_F16=1, NTH_TABLE_F16=2 };

/* Exact binary32 to binary16 conversion (including signed zero and infinity).
 * NaNs retain the original FP32 storage rather than risk changing payloads. */
static inline int native_target_head_exact_half(const float *src, uint16_t *dst, size_t count) {
    for (size_t i=0;i<count;++i) {
        uint32_t bits; memcpy(&bits,src+i,4);
        uint32_t sign=(bits>>16)&0x8000u, exp=(bits>>23)&255u, frac=bits&0x7fffffu;
        uint32_t half;
        if (exp==255u && !frac) half=0x7c00u;
        else if (!exp && !frac) half=0;
        else if (exp>=113u && exp<=142u && !(frac&8191u))
            half=((exp-112u)<<10)|(frac>>13);
        else if (exp>=103u && exp<113u) {
            uint32_t shift=126u-exp;
            uint32_t mantissa=frac|0x800000u;
            if (mantissa&((1u<<shift)-1u)) return 0;
            half=mantissa>>shift;
        } else return 0;
        dst[i]=(uint16_t)(sign|half);
    }
    return 1;
}

/* Embedding uses the host fast constructor's 2304-wide concatenated arrays.
 * Head uses serialized LM bytes/RTR little-endian words and FP32 scales,
 * levels/LUT and signs by default. Optional exact binary16 storage for each
 * scale or table array leaves all arithmetic FP32.
 * Head scratch is reusable across buckets; order maps bucket rows to IDs. */
static inline int native_target_head_sizes(native_target_head_config c,
    native_target_head_bucket b, size_t bytes[NTH_BUCKET_BUFFER_COUNT]) {
    if (!bytes || !c.tokens || !c.hidden || c.hidden>3072 ||
        !c.vocabulary || c.vocabulary>INT32_MAX || !c.buckets ||
        !isfinite(c.cap) || !b.rows || b.rows>c.vocabulary ||
        c.tokens>UINT32_MAX/c.hidden || c.tokens>UINT32_MAX/b.rows) return 0;
    int lm=b.k==6 || b.k==8;
    if (!lm && !(b.k>=1 && b.k<=4)) return 0;
    uint32_t rate2=(uint32_t)(2*b.k);
    if (rate2!=2*b.k || c.hidden*rate2%(lm?16:64)) return 0;
    bytes[NTH_CODES]=(size_t)b.rows*c.hidden*rate2/16;
    bytes[NTH_SCALES]=(size_t)b.rows*4;
    bytes[NTH_TABLE]=(lm?(1u<<(rate2/2)):4096u)*4;
    bytes[NTH_SIGNS]=(size_t)c.hidden*4;
    return 1;
}

/* Transpose complete four-row tiles into consecutive aligned uint4 words.
 * The final 1..3 rows retain row-major storage, so no padding is required.
 * Source and destination must be distinct; bytes are exactly rows*wpr*4. */
static inline void native_target_head_interleave_words(void *dst, const void *src,
    uint32_t rows, uint32_t wpr, int swap) {
    unsigned char *out=dst;
    const unsigned char *in=src;
    uint32_t full=rows/4*4;
    for (uint32_t row=0;row<rows;++row) {
        for (uint32_t w=0;w<wpr;++w) {
            size_t i=(size_t)row*wpr+w;
            size_t j=row<full?(size_t)(row/4)*4*wpr+4*w+row%4:i;
            uint32_t word;
            memcpy(&word,in+4*i,4);
            if (swap) word=__builtin_bswap32(word);
            memcpy(out+4*j,&word,4);
        }
    }
}

#ifdef __OBJC__
#import <Metal/Metal.h>
#include "head_init.h"
#include "embed_init.h"
typedef struct {
    native_target_head_bucket shape;
    id<MTLBuffer> buffers[NTH_BUCKET_BUFFER_COUNT];
    uint32_t word_interleaved, storage;
} native_target_head_binding;

id<MTLLibrary> native_target_roots_library(id<MTLDevice> device, NSError **error);
/* Upload immutable checkpoint arrays once. Caller supplies initialized
 * (nil) output slots; activation/output slots are supplied per invocation. */
int native_target_embedding_upload(id<MTLDevice> device, const embed_init *embedding,
    id<MTLBuffer> __strong buffers[NTE_BUFFER_COUNT]);
int native_target_head_upload_bucket(id<MTLDevice> device, uint32_t hidden,
    const head_bucket *bucket, native_target_head_binding *binding);
int native_target_head_upload_bucket_layout(id<MTLDevice> device, uint32_t hidden,
    const head_bucket *bucket, native_target_head_binding *binding, uint32_t word_interleaved);
int native_target_head_upload_bucket_storage(id<MTLDevice> device, uint32_t hidden,
    const head_bucket *bucket, native_target_head_binding *binding, uint32_t word_interleaved,
    uint32_t exact_f16);
/* All buffers are distinct and offset-zero. Packed embedding metadata must
 * come from a validated embed_init fast constructor; counts are payload sizes. */
int native_target_embedding_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_target_embedding_config config,
    size_t code_words, size_t scales, size_t levels,
    id<MTLBuffer> const buffers[NTE_BUFFER_COUNT]);
/* Pipelines: native_dense_rotate (dense library), native_target_head_project,
 * native_target_head_reduce. With config.tiled=1 use native_target_head_project_tiled
 * or config.tiled=4 with native_target_head_project_paired (two tokens per tile),
 * or config.tiled=3 with native_target_head_project_interleaved and buckets
 * uploaded using word_interleaved=1 (256 threads, hidden divisible by 16). Scratch: tokens*hidden floats, tokens*max_rows
 * floats, tokens floats. Output: tokens I32 IDs; -1 if any post-cap score is
 * nonfinite; ties choose smallest vocabulary ID. No command submission/readback.
 * Order is the validated checkpoint permutation, concatenated in bucket order. */
int native_target_head_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    id<MTLComputePipelineState> reduce, native_target_head_config config,
    const native_target_head_binding *buckets, id<MTLBuffer> order,
    id<MTLBuffer> input, id<MTLBuffer> rotated, id<MTLBuffer> logits,
    id<MTLBuffer> best, id<MTLBuffer> ids);
/* Optional caller-owned FP32 [tokens,vocabulary] output in vocabulary ID order.
 * Uses the same post-cap values as greedy reduction; nonfinite scores remain
 * nonfinite in the export. Order must be the validated immutable permutation.
 * A non-nil output requires native_target_head_scatter (256 threads). */
int native_target_head_encode_logits(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    id<MTLComputePipelineState> reduce, native_target_head_config config,
    const native_target_head_binding *buckets, id<MTLBuffer> order,
    id<MTLBuffer> input, id<MTLBuffer> rotated, id<MTLBuffer> logits,
    id<MTLBuffer> best, id<MTLBuffer> ids,
     id<MTLComputePipelineState> scatter, id<MTLBuffer> output);
#endif
#endif
