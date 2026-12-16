#ifndef NATIVE_QWEN4_HOT_INDEX_H
#define NATIVE_QWEN4_HOT_INDEX_H
#include "native_qwen4_index.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_hot_index native_qwen4_hot_index;

/* All spans are absolute bytes in the layer's packed safetensors file.
 * weights describes whole tensors, slot() slices their leading dimension. */
typedef struct {
    uint32_t count, codec_id, kernel_id;
    native_qwen4_part eids; /* I32[count] */
    native_qwen4_packed_projection weights; /* I32 codes, F16 scales, U8 sign bits */
} native_qwen4_hot_format;

typedef struct {
    native_qwen4_part fmt, hot_slot; /* U8[256], I32[256] indexed by expert */
    native_qwen4_hot_format formats[3]; /* RTR bits - 2; count=0 if absent */
    uint32_t disabled; /* output rotation exclusions by kernel ID */
} native_qwen4_hot_side;

typedef struct {
    int fd; /* borrowed, read-only */
    size_t data_offset, file_bytes;
    uint32_t count;
    uint8_t hot[256]; /* complement of validated cold_index */
    native_qwen4_part gu_s_in; /* I8[2048], shared across experts */
    native_qwen4_hot_side gu, dn;
} native_qwen4_hot_layer;

/* Immutable split checkpoint, layers [0,layers), 1..40. No tensor reads.
 * Layer pointers and file descriptors expire at destroy. */
native_qwen4_hot_index *native_qwen4_hot_index_open(const char *root,size_t layers);
const native_qwen4_hot_layer *native_qwen4_hot_index_layer(
    const native_qwen4_hot_index *index,uint32_t layer);
void native_qwen4_hot_index_destroy(native_qwen4_hot_index *index);

/* Slot is format-local, NOT the rank of an expert in hot[]. Returns 1
 * on success, 0 with unchanged outputs on invalid layer/side/bits/slot.
 * GPU integration: independently validate GU/DN fmt, hot_slot and inverse
 * eids against hot[] on device. Translate codec IDs 1/2/3 to kernel 4/5/6.
 * Gather into aligned cold-style records (each slot's I32 code words
 * immediately followed by its F16 scales; retain packed sign bytes).
 * No dequantization. cold_encode takes host job bindings: a GPU-only map
 * needs deterministic destination offsets/known formats or an adapter
 * consuming device-generated bindings. Feed gu_s_in directly to gu_input. */
int native_qwen4_hot_index_slot(const native_qwen4_hot_index *index,uint32_t layer,
    unsigned dn,unsigned bits,uint32_t slot,native_qwen4_packed_projection *weights,
    native_qwen4_part *eid);
#ifdef __cplusplus
}
#endif
#endif
