#ifndef NATIVE_QWEN4_ROUTE_PROJECT_H
#define NATIVE_QWEN4_ROUTE_PROJECT_H
#include "native_qwen4_project.h"
#include "native_qwen4_route_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { NATIVE_QWEN4_GU, NATIVE_QWEN4_DN } native_qwen4_side;

/* Five distinct shared MTLBuffers per dispatch, bound at offset zero:
 * format, code word, scale half, job ID (8 uints each), meta (4 uints). */
typedef struct { void *buffers[5]; } native_qwen4_project_slot;
typedef struct {
    const native_qwen4_project_slot *slots;
    size_t capacity, used;
} native_qwen4_project_arena;

/* Single owner. Integer results are 0 or positive errno. Initialize once
 * before use. Retain slots and their buffers unchanged, dedicated to this
 * arena and disjoint from all other resources (including heap aliases).
 * Only call after_fence after ALL outstanding readers have completed. */
int native_qwen4_project_arena_init(native_qwen4_project_arena *arena,
    const native_qwen4_project_slot *slots, size_t capacity);
void native_qwen4_project_after_fence(native_qwen4_project_arena *arena);

/* One dispatch per successful call; ENOSPC never wraps. EINVAL for invalid
 * arguments, EIO if the public encoder rejects the dispatch. A failed call
 * may dirty the unused slot. Borrowed Metal buffers: rotated half x and
 * float output in job order, LUTs in project bindings 6..12. Supply intact
 * route_bind jobs and their slab. Keep all inputs stable until completion.
 * Caller handles rotations, scatter, command submission and fencing. */
int native_qwen4_route_project(native_qwen4_project_arena *arena,
    native_qwen4_project *project, native_qwen4_side side, void *command,
    const native_qwen4_route_job *jobs, size_t count, void *x, void *slab,
    void *const luts[7], void *output, unsigned groups);

#ifdef __cplusplus
}
#endif
#endif
