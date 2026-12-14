#ifndef NATIVE_QWEN4_ROUTE_STAGE_H
#define NATIVE_QWEN4_ROUTE_STAGE_H
#include "native_qwen4_routes.h"
#include "native_qwen4_stage.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_route_stage native_qwen4_route_stage;

/* Each chunk contains 1..8 independent jobs. Use ranges[job.view] for
 * weights, activation[job.scatter/8] for input and output[job.scatter] for
 * the result. Copy descriptors during emit; buffer bytes live until fence.
 * Both callbacks return 0 on success or a positive errno on failure.
 * Fence must confirm completion of ALL readers since the previous fence,
 * even work partially submitted by a failed emit. */
typedef int (*native_qwen4_emit)(void *ctx, void *buffer,
    const native_qwen4_stage_range *ranges, size_t views,
    const native_qwen4_projection *jobs, size_t count);
typedef int (*native_qwen4_fence)(void *ctx);

/* Exclusive owner of a persistent stage. Keep ctx alive through destroy.
 * Single-threaded, non-reentrant. Create returns NULL on failure; other
 * calls return 1 on success or 0 with errno. */
native_qwen4_route_stage *native_qwen4_route_stage_create(void *device,
    const int *fds, size_t files, const native_qwen4_cold_record *records,
    size_t count, size_t budget, unsigned workers,
    native_qwen4_emit emit, native_qwen4_fence fence, void *ctx);
/* Same key layout as native_qwen4_plan_routes. All-hot bypasses callbacks
 * and I/O. Discard partial outputs on failure. Failed reads publish no
 * jobs for that batch. Fence failure takes precedence over emit failure:
 * the next run (even all-hot) or destroy retries it before proceeding.
 * Failed destroy leaves ownership with caller; retry after readers drain. */
int native_qwen4_route_stage_run(native_qwen4_route_stage *s,
    const uint32_t *keys, size_t count, size_t rows);
int native_qwen4_route_stage_stats(native_qwen4_route_stage *s,
    native_qwen4_cold_stats *stats);
int native_qwen4_route_stage_destroy(native_qwen4_route_stage *s);

#ifdef __cplusplus
}
#endif
#endif
