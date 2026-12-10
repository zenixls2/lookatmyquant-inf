#ifndef LAMQ_PACKED_LINEAR_GPU_H
#define LAMQ_PACKED_LINEAR_GPU_H
#include "binding.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct lamq_packed_linear_gpu lamq_packed_linear_gpu;
/* Model-owned packed uploads and kernels, transactional replacement. The host
 * source must remain alive and unchanged for forward calls. NULL owner selects
 * the ordinary CPU implementation. Externally synchronize model access. */
int lamq_packed_linear_gpu_create(lamq_packed_linear_gpu **dst,
                                  const decoder_linears *src);
void lamq_packed_linear_gpu_free(lamq_packed_linear_gpu *gpu);
/* FP32 host input/output; CPU RHT or resident GPU input RHT, and GPU packed
 * dot products. Falls back to CPU if the owner is absent or execution fails. */
int lamq_packed_linear_gpu_forward(const lamq_packed_linear_gpu *gpu,
    const initialized_linear *linear, lamq_fallback_linear_id id,
    const float *x, size_t tokens, float *y);
/* A resident MLX input can bypass host upload when the owner has compatible
 * rotation and packed kernels. No CPU fallback occurs inside this call. */
int lamq_packed_linear_gpu_accepts_array(const lamq_packed_linear_gpu *gpu,
    const initialized_linear *linear, lamq_fallback_linear_id id);
int lamq_packed_linear_gpu_forward_array(const lamq_packed_linear_gpu *gpu,
    const initialized_linear *linear, lamq_fallback_linear_id id,
    const lamq_mlx_array *input, size_t tokens, float *y);
typedef struct {
    lamq_fallback_linear_id id;
    const float *x;
    float *y;
} lamq_packed_linear_request;
/* Independent projections: all output buffers must be disjoint from one another
 * and from every input. Identical inputs/signs share a rotation and upload.
 * Resident Metal batches lease reusable workspace; on failure recompute all
 * on the CPU. */
int lamq_packed_linear_gpu_forward_many(const lamq_packed_linear_gpu *gpu,
    const decoder_linears *source, const lamq_packed_linear_request *requests,
    size_t count, size_t tokens);
/* Like a projection batch, but selected outputs are returned as owned MLX
 * roots instead of read back. A NULL host destination selects a root.
 * No CPU fallback; on failure all root entries remain NULL. */
int lamq_packed_linear_gpu_forward_many_roots(const lamq_packed_linear_gpu *gpu,
    const decoder_linears *source, const lamq_packed_linear_request *requests,
    size_t count, size_t tokens, lamq_mlx_array **roots);
/* Same batch with borrowed FP32 MLX inputs replacing the host pointers. */
int lamq_packed_linear_gpu_forward_many_arrays(const lamq_packed_linear_gpu *gpu,
    const decoder_linears *source, const lamq_packed_linear_request *requests,
    size_t count, size_t tokens, const lamq_mlx_array *const *resident,
    lamq_mlx_array **roots);
/* Explicit lazy graph projection: ordinarily never submits, waits, or reads back.
 * NATIVE_GRAPH_METAL_VISIT_PLAN=1 at model creation opts single-token
 * QKV/REL/O_GATE and O batches into synchronous direct Metal execution.
 * All requests must select roots, and all output slots must be empty.
 * Supports output RHT when its width has a supported rotation factor.
 * NATIVE_LINEAR_LAZY_FP16=1 at creation narrows only private input RHT
 * outputs; borrowed inputs and returned roots remain FP32. */
int lamq_packed_linear_gpu_forward_lazy(const lamq_packed_linear_gpu *gpu,
    const decoder_linears *source, const lamq_packed_linear_request *requests,
    size_t count, size_t tokens, const lamq_mlx_array *const *resident,
    lamq_mlx_array **roots);
/* One shared projection over independent borrowed FP32 [tokens,n] roots.
 * Up to 32 total rows and 32 independent roots. Outputs are owned [tokens,m]
 * roots in input order. No host readback or CPU fallback; output rotation and
 * fused-only Metal owners are unsupported. Output slots must be empty and
 * distinct from input slots. Failure publishes no roots. */
#define LAMQ_PACKED_LINEAR_BATCH_MAX_ROWS 32
int lamq_packed_linear_gpu_forward_batched_arrays(const lamq_packed_linear_gpu *gpu,
    const initialized_linear *linear, lamq_fallback_linear_id id,
    const lamq_mlx_array *const *inputs, size_t count, lamq_mlx_array **roots);
#ifdef __cplusplus
}
#endif
#endif
