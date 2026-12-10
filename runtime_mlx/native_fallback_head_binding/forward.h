#ifndef LAMQ_PACKED_HEAD_GPU_H
#define LAMQ_PACKED_HEAD_GPU_H
#include "binding.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct lamq_packed_head_gpu lamq_packed_head_gpu;
/* Model-owned immutable upload. Source must outlive the owner and calls.
 * Zero-initialize *dst; failure preserves it. Synchronize externally. */
int lamq_packed_head_gpu_create(lamq_packed_head_gpu **dst, const initialized_head *head);
void lamq_packed_head_gpu_free(lamq_packed_head_gpu *gpu);
/* CPU RHT, packed GPU projection, CPU vocabulary reorder and softcap.
 * Pipeline builds may opt into native Metal with NATIVE_HEAD_ASYNC_DEPTH=1..8.
 * Shared workspace limits: NATIVE_HEAD_TOKEN_CHUNK=1..128 (default 8),
 * NATIVE_HEAD_ROW_CHUNK=4..262144 (default 16384), and
 * NATIVE_HEAD_GROUPS=1..65536 (default 256). NATIVE_HEAD_TRACE reports
 * successful native command timestamps and the actual execution path.
 * NATIVE_HEAD_GPU_GREEDY=1 at model creation enables native Metal greedy
 * reduction for temperature-zero native API generation. It reads back
 * a small summary per row chunk and uses host softcap; ambiguous rounded
 * ties and device failures retry the ordinary full-logits path.
 * NULL or mismatched owner selects CPU; GPU execution failure retries CPU. */
int lamq_packed_head_gpu_forward(const lamq_packed_head_gpu *gpu,
    const initialized_head *head, const float *input, size_t tokens, float *output);
/* Return 1 with a vocabulary token (SIZE_MAX means invalid sampling logits).
 * Return 0 when the caller must use the full-logits path. */
int lamq_packed_head_gpu_greedy(const lamq_packed_head_gpu *gpu,
    const initialized_head *head, const float *input, size_t *selected);
#ifdef __cplusplus
}
#endif
#endif
