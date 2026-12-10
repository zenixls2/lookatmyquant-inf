#ifndef LAMQ_PACKED_EMBED_GPU_H
#define LAMQ_PACKED_EMBED_GPU_H
#include "binding.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lamq_packed_embed_gpu lamq_packed_embed_gpu;
/* Owns uploaded arrays and kernel. Source must remain unchanged and alive.
 * Zero-initialize dst; failed creation preserves its prior value. */
int lamq_packed_embed_gpu_create(lamq_packed_embed_gpu **dst, const embed_init *source);
void lamq_packed_embed_gpu_free(lamq_packed_embed_gpu *gpu);
/* Falls back to embed_forward for unsupported shapes or bridge failures. */
int lamq_packed_embed_gpu_forward(const lamq_packed_embed_gpu *gpu,
    const embed_init *source, const int32_t *ids, size_t tokens, float *output);

#ifdef __cplusplus
}
#endif
#endif
