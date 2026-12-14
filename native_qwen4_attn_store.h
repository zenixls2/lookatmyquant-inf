#ifndef NATIVE_QWEN4_ATTN_STORE_H
#define NATIVE_QWEN4_ATTN_STORE_H
#include "native_qwen4_attn_index.h"
#include "native_qwen4_shared_store.h"
#include "native_qwen4_full_attention.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_attn_store native_qwen4_attn_store;
typedef native_qwen4_shared_projection_view native_qwen4_attn_projection_view;

/* Only the active branch is populated. Exact checkpoint bytes, offset zero;
 * one F32 LUT per format. QKV has no LoRA. No indexer or GDN state. */
typedef struct {
    uint32_t full_attention;
    native_qwen4_attn_projection_view in_proj_qkv,in_proj_z,out_proj;
    native_qwen4_attn_projection_view q_proj,k_proj,v_proj,o_proj;
    void *q_norm,*k_norm; /* full only, BF16[256] */
} native_qwen4_attn_view;

typedef struct {
    size_t layers,projections,buffers,buffer_bytes;
    size_t packed_bytes,steering_bytes,lut_bytes; /* steering includes norm_bytes */
    size_t norm_bytes,payload_bytes,payload_preads;
} native_qwen4_attn_stats;

/* Synchronous setup for [0,layers), 1..40. Device and index borrowed only
 * during create. Budget counts unique buffer lengths excluding driver overhead.
 * NULL + errno on failure; EFBIG before allocation of buffers or payload I/O
 * if over budget or maxBufferLength. Views, stats and tracked shared buffers
 * are borrowed and immutable. Drain users before destroy; destroy never waits. */
native_qwen4_attn_store *native_qwen4_attn_store_create(void *device,
    const native_qwen4_attn_index *index,size_t layers,size_t budget);
const native_qwen4_attn_view *native_qwen4_attn_store_layer(
    const native_qwen4_attn_store *store,uint32_t layer);
const native_qwen4_attn_stats *native_qwen4_attn_store_stats(
    const native_qwen4_attn_store *store);
/* Bind just the two norm fields. Returns 0 without modifying io on failure. */
int native_qwen4_attn_store_bind_norms(const native_qwen4_attn_store *store,
    uint32_t layer,native_qwen4_full_io *io);
void native_qwen4_attn_store_destroy(native_qwen4_attn_store *store);
#ifdef __cplusplus
}
#endif
#endif
