#ifndef NATIVE_QWEN4_SHARED_STORE_H
#define NATIVE_QWEN4_SHARED_STORE_H
#include "native_qwen4_shared_index.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_store native_qwen4_shared_store;

/* Each pointer is a borrowed id<MTLBuffer> with the exact on-disk bytes
 * at offset zero (no padding or read-ahead words). Absent fields are NULL.
 * See native_qwen4_shared_projection for shapes and storage types. */
typedef struct {
    native_qwen4_shared_format format;
    uint32_t m,n,lora_rank;
    void *codes,*scales,*s_in;
    void *block_scales,*outer,*s_blk;
    void *lut; /* one shared F32 table per non-NV format */
    void *row_scale,*lora_a,*lora_b;
} native_qwen4_shared_projection_view;

typedef struct {
    native_qwen4_shared_projection_view gate,up,down;
    void *shared_gate_w; /* dedicated BF16[1,2048] sigmoid gate */
} native_qwen4_shared_view;

typedef struct {
    size_t layers,projections,buffers,buffer_bytes;
    size_t packed_bytes,steering_bytes,lut_bytes; /* steering includes gate_bytes */
    size_t gate_bytes,payload_bytes,payload_preads;
} native_qwen4_shared_stats;

/* Synchronously copy layers [0,layers) from an immutable index. Borrow device
 * and index during create only. Budget counts unique requested buffer lengths,
 * excluding driver overhead. NULL with errno on failure; EFBIG before buffer
 * allocation or payload reads for budget or maxBufferLength violations.
 * Views, stats and tracked shared buffers are immutable until destroy. Fence
 * every user before destroying the store; destroy does not wait. */
native_qwen4_shared_store *native_qwen4_shared_store_create(void *device,
    const native_qwen4_shared_index *index,size_t layers,size_t budget);
const native_qwen4_shared_view *native_qwen4_shared_store_layer(
    const native_qwen4_shared_store *store,uint32_t layer);
const native_qwen4_shared_stats *native_qwen4_shared_store_stats(
    const native_qwen4_shared_store *store);
void native_qwen4_shared_store_destroy(native_qwen4_shared_store *store);
#ifdef __cplusplus
}
#endif
#endif
