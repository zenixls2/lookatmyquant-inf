#ifndef NATIVE_QWEN4_SHARED_DENSE_H
#define NATIVE_QWEN4_SHARED_DENSE_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_shared_dense native_qwen4_shared_dense;
/* Compile trusted UTF-8 export_qwen4_shared.py shared_source or attn_source
 * once per specialization. Attention descriptors fix one matrix and its rows.
 * The returned object owns its pipeline. All bridged Metal handles are borrowed. */
native_qwen4_shared_dense *native_qwen4_shared_dense_create(void *device,
    const char *source, char *error, size_t error_bytes);
void native_qwen4_shared_dense_destroy(native_qwen4_shared_dense *stage);

/* inputs[0..12] in shader order, zero byte offsets:
 * 0 rotated half x[n_mats,columns], 1 uint codes (+4 zero words), 2 half
 * row scales, 3 half levels (LM6:64, LM8:256 per matrix; 512 dummy halves
 * if empty), 4 uint dims[n_mats,8] = {fid,rows,words_per_row,code_off,
 * scale_off,level_off,out_off,input_idx}. Concatenate in matrix order with
 * element offsets, no gaps. 5..10 half HT1..3/RTR1..3, 11 half RTR4.
 * RTR3/4 (IDs 5/6) use 4096 raw halves each. Unused LUT slots may repeat
 * a single half placeholder. LM6/8 IDs are 10/11. 12 uint meta[3] =
 * {total_rows,n_mats,160}. Output: separate float[total_rows].
 * All buffers tracked, shared or private; dims/meta CPU-ready shared.
 * Keep resources alive and metadata/weights immutable through completion.
 * Caller supplies correct LUTs and padding and excludes hidden heap aliases.
 * Returns 1 after encoding 160 groups of 128 threads (256 for 4096/8192
 * attention rows); 0 on failure. Never submits
 * or waits. The caller owns the command buffer and synchronization. */
int native_qwen4_shared_dense_encode(native_qwen4_shared_dense *stage,
    void *command, void *const inputs[13], void *output);
#ifdef __cplusplus
}
#endif
#endif
