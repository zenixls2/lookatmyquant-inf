#ifndef NATIVE_QWEN4_MOE_SUBMIT_H
#define NATIVE_QWEN4_MOE_SUBMIT_H
#include "native_qwen4_hot_encode.h"
#include "native_qwen4_cold_submit.h"
#include "native_qwen4_reduce.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_moe_submitter native_qwen4_moe_submitter;
typedef struct {
    const native_qwen4_cold_chain *chain;
    native_qwen4_gu_input *gu_input;
    native_qwen4_reduce *reduce;
    native_qwen4_project_arena *hot, *cold; /* separate, empty, 1..8 slots each */
    native_qwen4_cold_scratch scratch; /* room for eight jobs */
    void *gu_in; /* FP16[8,2048] */
    void *x, *top_w, *shared, *routes, *output;
} native_qwen4_moe_batch;

/* Single owner, non-reentrant. Retains one serial Metal command queue, owns
 * the cold stage. Borrow immutable index and store from the SAME checkpoint
 * until successful destroy. Integer APIs return 1 on success, 0 with errno
 * on failure. create returns NULL with errno on failure. */
native_qwen4_moe_submitter *native_qwen4_moe_submit_create(void *queue,
    const native_qwen4_index *index,const native_qwen4_hot_store *store,
    size_t cold_budget,unsigned workers);
/* Snapshot only; no staging, eviction, wait or reset. */
int native_qwen4_moe_submit_stats(const native_qwen4_moe_submitter *s,
    native_qwen4_cold_stats *stats);
/* Stock row-major CPU IDs [rows,8], 1..4 rows. Tracked Metal buffers:
 * BF16 x/gated shared/output [rows,2048], FP32 top_w [rows,8] in original
 * order, FP32 routes [rows,8,2048]. Dedicated disjoint writers, including
 * metadata; exclude hidden backing aliases and keep CPU arguments separate.
 * Scratch is reused in queue order. On success output is fenced. On failure
 * discard outputs and call drain before changing/releasing ANY resources,
 * including both arenas. Failed drain/destroy retains ownership; retry.
 * run also drains previous work before touching new inputs. */
int native_qwen4_moe_submit_run(native_qwen4_moe_submitter *s,uint32_t layer,
    const uint32_t *experts,size_t count,size_t rows,const native_qwen4_moe_batch *batch);
int native_qwen4_moe_submit_drain(native_qwen4_moe_submitter *s);
int native_qwen4_moe_submit_destroy(native_qwen4_moe_submitter *s);
#ifdef NATIVE_QWEN4_STANDALONE
/* Internal router continuation. Begin after router commit and preflight;
 * finish with the same batch after validating the fenced IDs. Drain on error. */
int q4_device_begin(native_qwen4_moe_submitter *s,uint32_t layer,void *ids,
    const native_qwen4_moe_batch *b);
int q4_device_finish(native_qwen4_moe_submitter *s,uint32_t layer,const uint32_t *ids,
    const native_qwen4_moe_batch *b);
#endif
#ifdef __cplusplus
}
#endif
#endif
