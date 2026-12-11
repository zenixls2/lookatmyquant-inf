#ifndef NATIVE_DRAFT_WORKER_H
#define NATIVE_DRAFT_WORKER_H

#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*native_draft_job_fn)(void *context);

/*
 * Caller-owned, fixed-size storage. Fields are private implementation details.
 * Do not copy, move, inspect, or reinitialize a live worker.
 */
typedef struct native_draft_worker {
    pthread_mutex_t mutex;
    pthread_cond_t work;
    pthread_cond_t done;
    pthread_t thread;
    native_draft_job_fn callback;
    void *context;
    int result;
    int outstanding;
    int completed;
    int stopping;
    int terminal_error;
    unsigned resources;
} native_draft_worker;

/*
 * All functions return 0 or an errno value directly (not via errno).
 *
 * create initializes caller-provided storage, which need not be zeroed. Only
 * call it on fresh storage or after successful destroy. No heap allocation is
 * performed by this layer, including at setup. pthread_create may allocate
 * system thread/stack/TLS resources. No per-job allocation or growing queue.
 *
 * A single controlling thread owns the API: externally serialize all calls on
 * a worker, including destruction. Different workers are independent. The
 * callback executes on the persistent pthread, never on the submitting thread.
 * It must return normally (no pthread_exit, cancellation, longjmp or exceptions)
 * and must not call this worker's API. wait/destroy detect worker self-joins.
 */
int native_draft_worker_create(native_draft_worker *worker);

/*
 * Publish one callback/context and return without waiting for execution.
 * A short internal mutex acquisition is not a lock-free/wait-free guarantee.
 * EBUSY until wait consumes the prior job, even if it has already completed.
 * ECANCELED after shutdown has started (e.g. a destroy awaiting join retry).
 * EINVAL for NULL callback. A failed submit does not transfer ownership.
 * Context may be NULL. Callback, context, and all referenced memory must remain
 * valid until successful wait or destroy; do not access callback-written state
 * without synchronization before then. The caller owns/frees all job data.
 */
int native_draft_worker_submit(native_draft_worker *worker,
                               native_draft_job_fn callback, void *context);

/* Non-consuming completion query; ENOENT with no outstanding job.
 * On error, *completed is unchanged. No spinning or callback execution. */
int native_draft_worker_poll(native_draft_worker *worker, int *completed);

/* Wait for and consume one job; ENOENT if idle. result may be NULL.
 * Callback's int result (including errno-like values) is separate from the
 * executor return code. Callback failure does not poison future jobs. errno
 * is thread-local: callbacks using 1/0 + errno must save errno in their reusable
 * job context before returning; wait does not copy it to the controller.
 * A wait error leaves the slot outstanding so the caller can retry/destroy. */
int native_draft_worker_wait(native_draft_worker *worker, int *result);

/*
 * Drain any accepted job, join the persistent thread, then release primitives.
 * Does not cancel a callback or free caller storage/context. May block forever
 * if the callback does. On failure retain storage and job data and retry
 * destroy; a failed join is never treated as successful ownership release.
 * Idempotent after successful destroy. NULL returns EINVAL.
 */
int native_draft_worker_destroy(native_draft_worker *worker);

#ifdef __cplusplus
}
#endif
#endif
