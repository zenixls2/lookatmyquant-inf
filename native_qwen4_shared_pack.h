#ifndef NATIVE_QWEN4_SHARED_PACK_H
#define NATIVE_QWEN4_SHARED_PACK_H
#include "native_qwen4_shared_store.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_pack native_qwen4_shared_pack;

/* Preconverted, CPU-ready tracked shared id<MTLBuffer> on the same device.
 * Supply the FP16 copy of each used store LUT (unused fields may be NULL). */
typedef struct {
    void *lm6; /* half[64] */
    void *lm8; /* half[256] */
    void *rtr3; /* raw half[4096], staged, not the g2 multitable */
    void *rtr4; /* raw half[4096], scalar */
} native_qwen4_shared_pack_luts;

typedef struct {
    uint32_t columns,fid_mask,n_mats,total_out;
    size_t buffer_bytes; /* unique requested lengths including padding */
    void *inputs[13]; /* native_qwen4_shared_dense_encode order; [0] is NULL */
} native_qwen4_shared_pack_view;

/* One gate/up/down or a gate then up, in matrix order. All sources borrowed
 * only during synchronous create. No rotations or LoRA applied here.
 * LM6/8 levels concatenate per matrix; RTR3/4 tables copied once per format
 * to slots 10/11. RTR-only stages have 512 zero halves in slot 3.
 * NULL + errno: ENOTSUP for other formats, EINVAL for invalid metadata/buffers,
 * EFBIG before allocation if over budget or device limit, ENOMEM on OOM.
 * Budget excludes input buffers, driver overhead and CPU metadata. */
native_qwen4_shared_pack *native_qwen4_shared_pack_create(void *device,
    const native_qwen4_shared_projection_view *const projections[],size_t count,
    const native_qwen4_shared_pack_luts *luts,size_t budget);
/* One attention matrix, same ownership, LUT, budget and error contracts.
 * (n,m): (2048,512/4096/8192) or (4096,2048). Rank 16 except linear
 * QKV (2048,8192), which has rank 0 and NULL LoRA buffers. */
native_qwen4_shared_pack *native_qwen4_attn_pack_create(void *device,
    const native_qwen4_shared_projection_view *projection,
    const native_qwen4_shared_pack_luts *luts,size_t budget);
/* Borrowed immutable tracked buffers. Copy inputs and set [0] to rotated half
 * x[n_mats,columns] before encoding. Fence all uses before destroy. */
const native_qwen4_shared_pack_view *native_qwen4_shared_pack_get(
    const native_qwen4_shared_pack *pack);
void native_qwen4_shared_pack_destroy(native_qwen4_shared_pack *pack);
#ifdef __cplusplus
}
#endif
#endif
