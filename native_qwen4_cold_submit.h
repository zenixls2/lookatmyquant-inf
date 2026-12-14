#ifndef NATIVE_QWEN4_COLD_SUBMIT_H
#define NATIVE_QWEN4_COLD_SUBMIT_H
#include "native_qwen4_cold_encode.h"
#include "native_qwen4_gu_input.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_cold_submitter native_qwen4_cold_submitter;
typedef struct {
    const native_qwen4_cold_chain *chain;
    native_qwen4_gu_input *gu_input;
    native_qwen4_project_arena *arena;
    native_qwen4_cold_scratch scratch;
    void *x, *signs, *gu_in, *routes;
    uint32_t gu_disabled, dn_disabled;
} native_qwen4_cold_batch;

/* Single-owner, non-reentrant. Retains the Metal queue and owns a route
 * stage. Build layout with route_keys using this stage's stats and the
 * same archive. Return NULL/0 with errno on failure, otherwise handle/1. */
native_qwen4_cold_submitter *native_qwen4_cold_submit_create(void *queue,
    const native_qwen4_archive *archive, size_t budget, unsigned workers);
int native_qwen4_cold_submit_stats(native_qwen4_cold_submitter *s,
    native_qwen4_cold_stats *stats);
/* Synchronous, one command per staged batch. rows=1..4. All-hot permits
 * NULL batch. Borrow tracked buffers, dedicated disjoint scratch (including
 * gu_in), routes and empty arena; caller excludes hidden backing aliases.
 * x BF16[rows,2048], signs I8[2048], gu_in FP16[chunk,2048], routes
 * FP32[rows*8,2048]. Discard partial outputs on failure. If arena.used
 * remains nonzero after submission, keep resources alive and untouched
 * until a retry or destroy drains it. Failed destroy retains ownership. */
int native_qwen4_cold_submit_run(native_qwen4_cold_submitter *s,
    const native_qwen4_route_layout *layout, size_t rows,
    const native_qwen4_cold_batch *batch);
/* T1, exactly one nonempty batch. Append a dependent encoder after scatter.
 * Return 1 to commit or 0 to discard. Never submit or wait in the callback. */
typedef int (*native_qwen4_tail_fn)(void *command, const void *context);
int native_qwen4_cold_submit_tail(native_qwen4_cold_submitter *s,
    const native_qwen4_route_layout *layout, const native_qwen4_cold_batch *batch,
    native_qwen4_tail_fn tail, const void *context);
int native_qwen4_cold_submit_destroy(native_qwen4_cold_submitter *s);
#ifdef __cplusplus
}
#endif
#endif
