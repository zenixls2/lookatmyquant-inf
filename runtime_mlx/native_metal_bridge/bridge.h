#ifndef LAMQ_MLX_METAL_BRIDGE_H
#define LAMQ_MLX_METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lamq_mlx_kernel lamq_mlx_kernel;
typedef struct lamq_mlx_array lamq_mlx_array;
typedef struct lamq_mlx_graph_plan lamq_mlx_graph_plan;

/* Stable bridge-local values, not MLX's C++ enum. */
typedef enum {
  LAMQ_BOOL = 1, LAMQ_U8, LAMQ_U16, LAMQ_U32, LAMQ_U64,
  LAMQ_I8, LAMQ_I16, LAMQ_I32, LAMQ_I64,
  LAMQ_F16, LAMQ_F32, LAMQ_F64, LAMQ_BF16, LAMQ_C64
} lamq_mlx_dtype;

typedef struct {
  const int32_t *dims;
  size_t ndim;
  lamq_mlx_dtype dtype;
} lamq_mlx_shape;

/* Metadata read from the actual MLX array, not the original upload arguments. */
#define LAMQ_MLX_MAX_RANK 32
typedef struct {
  int32_t dims[LAMQ_MLX_MAX_RANK];
  size_t ndim, nbytes;
  lamq_mlx_dtype dtype;
} lamq_mlx_array_info;

typedef enum { LAMQ_TEMPLATE_INT = 1, LAMQ_TEMPLATE_BOOL, LAMQ_TEMPLATE_DTYPE } lamq_mlx_template_kind;
typedef struct {
  const char *name;
  lamq_mlx_template_kind kind;
  /* INT: signed 32-bit; BOOL: 0 or 1; DTYPE: lamq_mlx_dtype. */
  int32_t value;
} lamq_mlx_template;

/* A fixed lazy graph: each argument is either a retained constant or a
 * slot (external inputs first, then successive stage outputs). */
typedef struct {
  const lamq_mlx_array *constant;
  size_t slot;
} lamq_mlx_graph_arg;
typedef struct {
  const lamq_mlx_kernel *kernel;
  const lamq_mlx_graph_arg *args;
  size_t input_count;
  const lamq_mlx_shape *shapes;
  size_t output_count;
  int32_t grid[3], group[3];
  const lamq_mlx_template *templates;
  size_t template_count;
} lamq_mlx_graph_stage;
int lamq_mlx_graph_plan_create(size_t input_count,
    const lamq_mlx_graph_stage *stages, size_t stage_count,
    const size_t *roots, size_t root_count, lamq_mlx_graph_plan **out);
void lamq_mlx_graph_plan_destroy(lamq_mlx_graph_plan *plan);
/* Returns fresh lazy roots; the plan and input handles may be released
 * before the caller evaluates those roots. */
int lamq_mlx_graph_plan_call(const lamq_mlx_graph_plan *plan,
    const lamq_mlx_array *const *inputs, size_t input_count,
    lamq_mlx_array **roots, size_t root_count);

/* Every operation returns 0 on success, nonzero on error. last_error is
 * thread-local, borrowed, and overwritten by the next operation on the thread.
 * Invalid/dangling handles and unreadable caller pointers are undefined behavior. */
const char *lamq_mlx_last_error(void);
int lamq_mlx_kernel_create(const char *name, const char *const *input_names,
    size_t input_count, const char *const *output_names, size_t output_count,
    const char *header, const char *source, int ensure_row_contiguous,
    int atomic_outputs, lamq_mlx_kernel **out);
void lamq_mlx_kernel_destroy(lamq_mlx_kernel *kernel);

/* Copies exactly nbytes of native-endian, contiguous raw data. Scalars have
 * ndim=0 and one element. Empty shapes require nbytes=0 and may use NULL data. */
int lamq_mlx_array_from_host(const void *data, size_t nbytes,
    lamq_mlx_shape shape, lamq_mlx_array **out);
/* Dedicated mutable shared storage. The owner must serialize writes with all
 * consumers and finish their evaluation before writing or releasing storage. */
int lamq_mlx_array_allocate_shared_f32(int32_t count, lamq_mlx_array **out,
    float **mapped);
/* Creates an independently destroyable handle sharing the same MLX array
 * descriptor/graph and storage; this is not a data copy or synchronization.
 * source must remain alive during the call. out must be an unoccupied slot,
 * distinct from the source handle's owner slot; it is cleared on failure. */
int lamq_mlx_array_clone(const lamq_mlx_array *source, lamq_mlx_array **out);
void lamq_mlx_array_destroy(lamq_mlx_array *array);

/* Copies dtype, rank, dimensions and logical byte size without evaluation.
 * Failure leaves *out unchanged. Handle lifetime rules are the same as clone. */
int lamq_mlx_array_get_info(const lamq_mlx_array *array, lamq_mlx_array_info *out);

/* Tensor operations construct lazy graphs on the specified device. Each output
 * is independently owned; input handles may be destroyed after a successful
 * call. As with clone, out must be an unoccupied, distinct slot and is cleared
 * on failure. Shape/rank/axis arguments are copied during the call. */
typedef enum { LAMQ_MLX_CPU = 1, LAMQ_MLX_GPU = 2 } lamq_mlx_device;
typedef enum {
  LAMQ_MLX_SUM = 1, LAMQ_MLX_MEAN, LAMQ_MLX_MAX, LAMQ_MLX_MIN, LAMQ_MLX_PROD
} lamq_mlx_reduction;

/* Reshape accepts nonnegative dimensions and at most one inferred (-1) dim. */
int lamq_mlx_array_reshape(const lamq_mlx_array *a, const int32_t *dims,
    size_t ndim, lamq_mlx_device device, lamq_mlx_array **out);
/* Axes must be a complete permutation; negative axes are accepted. */
int lamq_mlx_array_transpose(const lamq_mlx_array *a, const int32_t *axes,
    size_t ndim, lamq_mlx_device device, lamq_mlx_array **out);
/* Full-rank start/stop/stride vectors, with MLX slice semantics. */
int lamq_mlx_array_slice(const lamq_mlx_array *a, const int32_t *start,
    const int32_t *stop, const int32_t *strides, size_t ndim,
    lamq_mlx_device device, lamq_mlx_array **out);
/* Take slices along axis; indices must be integer and in [-dim, dim).
 * Lazy index values are not inspected or evaluated by this call. */
int lamq_mlx_array_gather(const lamq_mlx_array *a, const lamq_mlx_array *indices,
    int32_t axis, lamq_mlx_device device, lamq_mlx_array **out);
/* Immutable FP32, FP16 or U8 head-major cache append. Prefix may be NULL only at old=0;
 * capacity is the output extent, at least old+tail tokens. */
int lamq_mlx_array_kv_append(const lamq_mlx_array *prefix, const lamq_mlx_array *tail,
    size_t old, size_t capacity, lamq_mlx_device device, lamq_mlx_array **out);
/* GPU-only append to a reserved head-major allocation. The returned root's
 * logical extent is old + tail tokens; consumers MUST NOT read spare capacity.
 * Clones retain the reservation. Forks, failed reservations and growth allocate
 * a fresh backing buffer instead of overwriting a sibling's data. */
int lamq_mlx_array_kv_append_persistent(const lamq_mlx_array *prefix,
    const lamq_mlx_array *tail, size_t old, size_t capacity, lamq_mlx_array **out);
/* FP16 unified [2,heads,capacity,dim] backing root. Tails are head-major
 * logical views; the producer's token-major layout is used directly. */
int lamq_mlx_array_kv_append_unified(const lamq_mlx_array *prefix,
    const lamq_mlx_array *k, const lamq_mlx_array *v, size_t old,
    size_t capacity, lamq_mlx_array **out);
/* Borrowed logical planes as independent lazy handles (no strided expansion). */
int lamq_mlx_array_kv_unified_planes(const lamq_mlx_array *root,
    lamq_mlx_array **k, lamq_mlx_array **v);
int lamq_mlx_array_concatenate(const lamq_mlx_array *const *arrays, size_t count,
    int32_t axis, lamq_mlx_device device, lamq_mlx_array **out);
int lamq_mlx_array_add(const lamq_mlx_array *a, const lamq_mlx_array *b,
    lamq_mlx_device device, lamq_mlx_array **out);
int lamq_mlx_array_subtract(const lamq_mlx_array *a, const lamq_mlx_array *b,
    lamq_mlx_device device, lamq_mlx_array **out);
int lamq_mlx_array_multiply(const lamq_mlx_array *a, const lamq_mlx_array *b,
    lamq_mlx_device device, lamq_mlx_array **out);
int lamq_mlx_array_divide(const lamq_mlx_array *a, const lamq_mlx_array *b,
    lamq_mlx_device device, lamq_mlx_array **out);
int lamq_mlx_array_cast(const lamq_mlx_array *a, lamq_mlx_dtype dtype,
    lamq_mlx_device device, lamq_mlx_array **out);
int lamq_mlx_array_matmul(const lamq_mlx_array *a, const lamq_mlx_array *b,
    lamq_mlx_device device, lamq_mlx_array **out);
/* Lazy a @ weight.T on a persistent secondary GPU stream for this thread.
 * Both inputs and the returned root participate in normal MLX cross-stream
 * dependency tracking. Does not change the default stream or evaluate. */
int lamq_mlx_array_matmul_transposed_secondary_gpu(const lamq_mlx_array *a,
    const lamq_mlx_array *weight, lamq_mlx_array **out);
/* Lazy routing for finite inputs: FP32 hidden [T,H], FP32 or FP16 weight
 * [E,H], FP32 bias. FP16 weights select FP16 matmul inputs and logits;
 * sigmoid, biased selection and normalization remain FP32.
 * Outputs are flat [T*K] U32 expert IDs and F32 routing weights.
 * Descending biased sigmoid score, ties by ascending expert ID; normalize
 * the unbiased selected scores. Both output slots must be distinct and empty.
 * No value validation or host synchronization is performed. */
/* First vocabulary-order maximum, or -1 if any score is nonfinite. */
int lamq_mlx_array_checked_argmax(const lamq_mlx_array *scores,
    lamq_mlx_device device, lamq_mlx_array **out);
int lamq_mlx_array_moe_route(const lamq_mlx_array *hidden,
    const lamq_mlx_array *weight, const lamq_mlx_array *bias,
    int32_t top_k, float route_scale, lamq_mlx_device device,
    lamq_mlx_array **ids, lamq_mlx_array **weights);
/* Lazy FP32 softcapped SwiGLU, input [slots,2*I], result [slots,I]. */
int lamq_mlx_array_moe_activate(const lamq_mlx_array *gate_up,
    float gate_cap, float up_cap, lamq_mlx_device device, lamq_mlx_array **out);
/* Lazy FP32 weighted expert sum: down [T*K,H], weights [T*K], output [T,H].
 * All slots must correspond to the same routing order. */
int lamq_mlx_array_moe_reduce(const lamq_mlx_array *down,
    const lamq_mlx_array *weights, int32_t top_k,
    lamq_mlx_device device, lamq_mlx_array **out);
/* Lazy FP32 weighted RMS normalization across the last axis. */
int lamq_mlx_array_rms_norm(const lamq_mlx_array *a, const lamq_mlx_array *weight,
    float eps, lamq_mlx_device device, lamq_mlx_array **out);
/* Lazy FP32 depth attention, also used for cross-pass message construction.
 * query: [H] or [Q,H]; blocks: block_count independent [T,H] roots in
 * chronological order; partial: [T,H]. NULL blocks is valid for count zero.
 * Output is [Q,T,H], including Q=1. Every state is RMS-normalized with
 * epsilon 1e-6 before scoring AND mixing. Optional [H] norm_weight applies
 * a second weighted RMS normalization with norm_eps. No input is evaluated.
 * A previous-pass block slice and partial can be passed directly with Q=4.
 * Output ownership follows the tensor operation contract above. */
int lamq_mlx_array_block_attention(const lamq_mlx_array *query,
    const lamq_mlx_array *const *blocks, size_t block_count,
    const lamq_mlx_array *partial, const lamq_mlx_array *norm_weight,
    float norm_eps, lamq_mlx_device device, lamq_mlx_array **out);
/* Explicit opt-in fused GPU variant. Same ownership and output layout.
 * Optional norm_weight can also have shape [Q,H] for query-specific weights.
 * Supports H=2304, Q=1..4 and at most seven completed blocks. Unsupported
 * shapes/devices are rejected; callers may choose the generic API instead. */
int lamq_mlx_array_block_attention_fused(const lamq_mlx_array *query,
    const lamq_mlx_array *const *blocks, size_t block_count,
    const lamq_mlx_array *partial, const lamq_mlx_array *norm_weight,
    float norm_eps, lamq_mlx_device device, lamq_mlx_array **out);
/* Prepare immutable previous-pass states once for all message queries.
 * Generic mode stores normalized rows; fused mode stores RMS inverses only.
 * Use matching mode, device, and unchanged states for prepared queries. */
int lamq_mlx_array_prepare_message_depth(const lamq_mlx_array *const *blocks,
    size_t count, const lamq_mlx_array *partial, lamq_mlx_device device,
    int fused, lamq_mlx_array **out);
int lamq_mlx_array_message_depth_prepared(const lamq_mlx_array *query,
    const lamq_mlx_array *const *blocks, size_t count, const lamq_mlx_array *partial,
    const lamq_mlx_array *prepared, lamq_mlx_device device, int fused,
    lamq_mlx_array **out);
/* Upstream fallback message gate: FP32 [T,H] inputs, BF16 weights
 * [R,2H], [H,R], [H,R]. Returns a lazy FP32 [T,H] result. */
int lamq_mlx_array_message_gate(const lamq_mlx_array *hidden,
    const lamq_mlx_array *message, const lamq_mlx_array *down,
    const lamq_mlx_array *forget, const lamq_mlx_array *message_weight,
    lamq_mlx_device device, lamq_mlx_array **out);
/* FP32 projections and activations with uniformly BF16 or FP32 weights.
 * Uniform FP16 weights select FP16 projection inputs and results (MLX
 * matmul accumulation), retaining FP32 RMS, tanh and blend. */
int lamq_mlx_array_message_gate_fp32(const lamq_mlx_array *hidden,
    const lamq_mlx_array *message, const lamq_mlx_array *down,
    const lamq_mlx_array *forget, const lamq_mlx_array *message_weight,
    lamq_mlx_device device, lamq_mlx_array **out);
/* Gate followed by weighted RMS normalization. NATIVE_GATE_FUSED=1 opts
 * into the combined projection graph and GPU blend/normalization kernel. */
int lamq_mlx_array_message_gate_norm_fp32(const lamq_mlx_array *hidden,
    const lamq_mlx_array *message, const lamq_mlx_array *down,
    const lamq_mlx_array *forget, const lamq_mlx_array *message_weight,
    const lamq_mlx_array *norm_weight, float eps,
    lamq_mlx_device device, lamq_mlx_array **out);
/* Same gate with persistent forget/message rows packed into [2H,R]. */
int lamq_mlx_array_packed_message_gate_norm_fp32(const lamq_mlx_array *hidden,
    const lamq_mlx_array *message, const lamq_mlx_array *down,
    const lamq_mlx_array *up, const lamq_mlx_array *norm_weight, float eps,
    lamq_mlx_device device, lamq_mlx_array **out);
/* Grouped Q/K/V gate root. Hidden [T,H], [1,T,H] or [3,T,H];
 * messages [4,T,H]; down [3,R,2H], up [3,2H,R] (both FP32 or FP16);
 * output [3,T,H] FP32. */
int lamq_mlx_array_grouped_message_gate_norm_fp32(const lamq_mlx_array *hidden,
    const lamq_mlx_array *messages, const lamq_mlx_array *down,
    const lamq_mlx_array *up, const lamq_mlx_array *const *norms,
    float eps, lamq_mlx_device device, lamq_mlx_array **out);
/* NULL axes and count=0 reduces all axes. Non-NULL axes with count=0
 * reduces no axes. keepdims is 0 or 1. */
int lamq_mlx_array_reduce(const lamq_mlx_array *a, lamq_mlx_reduction reduction,
    const int32_t *axes, size_t count, int keepdims,
    lamq_mlx_device device, lamq_mlx_array **out);
/* Makes a lazy row-contiguous result suitable for copy_to_host. */
int lamq_mlx_array_contiguous(const lamq_mlx_array *a, lamq_mlx_device device,
    lamq_mlx_array **out);
/* Evaluates one or more graphs together and waits for completion. The graph
 * determines the device; this call does not migrate arrays. */
int lamq_mlx_array_eval(const lamq_mlx_array *const *arrays, size_t count);
int lamq_mlx_array_async_eval(const lamq_mlx_array *const *arrays, size_t count);
int lamq_mlx_array_wait(lamq_mlx_array *array);

/* Creates lazy outputs on the GPU. All output slots must be available, and
 * on failure are set to NULL. Each successful output is independently owned; the graph retains input
 * array values so input handles may be destroyed after success.
 * grid and threadgroup are positive 3-vectors in MLX's thread units. Optional
 * init_value is NULL or points to a float. */
int lamq_mlx_kernel_call(const lamq_mlx_kernel *kernel,
    const lamq_mlx_array *const *inputs, size_t input_count,
    const lamq_mlx_shape *output_shapes, size_t output_count,
    const int32_t grid[3], const int32_t threadgroup[3],
    const lamq_mlx_template *templates, size_t template_count,
    const float *init_value, int verbose, lamq_mlx_array **outputs);

/* Evaluates/synchronizes before copying a row-contiguous array to the host.
 * nbytes must exactly match its size. May execute GPU work and raise errors. */
int lamq_mlx_array_copy_to_host(lamq_mlx_array *array, void *data, size_t nbytes);

#ifdef __cplusplus
}
#endif
#endif
