#ifndef NATIVE_QWEN4_SHARED_INDEX_H
#define NATIVE_QWEN4_SHARED_INDEX_H
#include "native_qwen4_index.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_index native_qwen4_shared_index;
typedef enum {
    NATIVE_QWEN4_SHARED_LM5, NATIVE_QWEN4_SHARED_LM6, NATIVE_QWEN4_SHARED_LM8,
    NATIVE_QWEN4_SHARED_RTR3, NATIVE_QWEN4_SHARED_RTR4, NATIVE_QWEN4_SHARED_NVFP4R
} native_qwen4_shared_format; /* storage formats, not kernel IDs */

/* Absolute file spans; absent parts are {0,0}. No output rotation.
 * LM5/RTR codes are I32[m,n*bits/32]; others U8[m,n*bits/8]. */
typedef struct {
    native_qwen4_shared_format format;
    uint32_t m,n,lora_rank;
    native_qwen4_part codes,scales,s_in; /* packed file: F16[m], I8[n] except NV */
    native_qwen4_part block_scales,outer,s_blk; /* NV only: U8[m,n/16], F32[1], I8[16] */
    native_qwen4_part lut; /* luts file: F32[2^bits] or F32[4096] for RTR; absent for NV */
    native_qwen4_part row_scale,lora_a,lora_b; /* steering F16: [m] (NV only), [16,n], [m,16] */
} native_qwen4_shared_projection;

typedef struct {
    int fd,steering_fd,luts_fd; /* layer packed file, steering, global LUTs */
    native_qwen4_shared_projection gate,up,down;
    native_qwen4_part shared_gate_w; /* steering BF16[1,2048] for sigmoid(x @ W.T) */
} native_qwen4_shared_layer;

/* Header/JSON only. Exact split layout, layers [0,layers), 1..40.
 * Layer pointers and read-only descriptors borrowed until destroy. */
native_qwen4_shared_index *native_qwen4_shared_index_open(const char *root,size_t layers);
const native_qwen4_shared_layer *native_qwen4_shared_index_layer(
    const native_qwen4_shared_index *index,uint32_t layer);
void native_qwen4_shared_index_destroy(native_qwen4_shared_index *index);
#ifdef __cplusplus
}
#endif
#endif
