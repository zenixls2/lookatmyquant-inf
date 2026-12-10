#ifndef NATIVE_GPU_LANE_H
#define NATIVE_GPU_LANE_H

enum native_gpu_kind { GPU_GATE, GPU_LINEAR, GPU_GU, GPU_DN, GPU_HEAD, GPU_KIND_COUNT };
enum native_linear_path { LINEAR_FUSED_SYNC, LINEAR_FUSED_ASYNC, LINEAR_MLX, LINEAR_CPU,
    LINEAR_FUSED_FAILED, LINEAR_MLX_FAILED, LINEAR_PATH_COUNT };
enum native_gpu_phase { GPU_PREPARE, GPU_SYNC, GPU_READBACK, GPU_DEVICE, GPU_PHASE_COUNT };
enum native_mlx_operation { MLX_PROJECTION, MLX_RMS_ROOT, MLX_RMS_READBACK,
    MLX_CONVOLUTION, MLX_ATTENTION, MLX_ATTENTION_READBACK, MLX_OPERATION_COUNT };

/* A bounded shared device lane for synchronous GPU stages.
 * Optional asynchronous expert and dense submissions use separate workspaces and
 * report their stage counters independently of serial lane occupancy. */
#ifdef NATIVE_GPU_PIPELINE
#include <dispatch/dispatch.h>
#include <stdlib.h>
int native_gpu_stage_run(enum native_gpu_kind kind, int (^work)(void));
int native_mlx_stage_run(enum native_mlx_operation operation, int (^work)(void));
void native_gpu_linear_path_record(enum native_linear_path path);
#define LINEAR_PATH_RECORD(path) native_gpu_linear_path_record(path)
void native_gpu_async_record(enum native_gpu_kind kind, uint64_t service, uint64_t wait);
int native_gpu_workspace_arrive(enum native_gpu_kind kind);
void native_gpu_workspace_acquire(enum native_gpu_kind kind, int contended);
void native_gpu_workspace_release(enum native_gpu_kind kind);
void native_gpu_command_record(enum native_gpu_kind kind, uint64_t encoding_ns);
uint64_t native_gpu_now_ns(void);
void native_gpu_record(enum native_gpu_kind kind, enum native_gpu_phase phase, uint64_t ns);
void *native_profile_malloc(size_t bytes);
#define NATIVE_PROFILE_MALLOC(bytes) native_profile_malloc(bytes)
#define NATIVE_GPU_STAGE(kind, expression) \
    native_gpu_stage_run(kind, ^{ return (expression); })
#define NATIVE_MLX_STAGE(operation, expression) \
    native_mlx_stage_run(operation, ^{ return (expression); })
#define GPU_TIMER(name) uint64_t name = native_gpu_now_ns()
#define GPU_RECORD(kind, phase, name) native_gpu_record(kind, phase, native_gpu_now_ns() - name)
#define GPU_DEVICE_RECORD(kind, ns) native_gpu_record(kind, GPU_DEVICE, ns)
#define GPU_ENCODE_RECORD(kind, name) native_gpu_command_record(kind, native_gpu_now_ns() - name)
#else
#define LINEAR_PATH_RECORD(path) ((void)0)
#define NATIVE_PROFILE_MALLOC(bytes) malloc(bytes)
#define NATIVE_GPU_STAGE(kind, expression) (expression)
#define NATIVE_MLX_STAGE(operation, expression) (expression)
#define GPU_TIMER(name) ((void)0)
#define GPU_RECORD(kind, phase, name) ((void)0)
#define GPU_DEVICE_RECORD(kind, ns) ((void)0)
#define GPU_ENCODE_RECORD(kind, name) ((void)0)
#endif
#endif
