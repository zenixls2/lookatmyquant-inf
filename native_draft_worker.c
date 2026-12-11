#include "native_draft_worker.h"

#include <errno.h>
#include <string.h>

enum {
    HAS_MUTEX = 1u,
    HAS_WORK = 2u,
    HAS_DONE = 4u,
    HAS_THREAD = 8u
};

static int unlock_result(native_draft_worker *worker, int result) {
    int error = pthread_mutex_unlock(&worker->mutex);
    return error ? error : result;
}

static void *run_worker(void *argument) {
    native_draft_worker *worker = argument;
    int error = pthread_mutex_lock(&worker->mutex);
    /* With a valid non-robust mutex these operations cannot fail. */
    if (error) return NULL;
    for (;;) {
        while ((!worker->outstanding || worker->completed) && !worker->stopping) {
            error = pthread_cond_wait(&worker->work, &worker->mutex);
            if (error) {
                worker->terminal_error = error;
                worker->stopping = 1;
                break;
            }
        }
        /* Shutdown drains an accepted callback but never executes it twice. */
        if (!worker->outstanding || worker->completed) break;
        native_draft_job_fn callback = worker->callback;
        void *context = worker->context;
        pthread_mutex_unlock(&worker->mutex);
        int result = callback(context);
        pthread_mutex_lock(&worker->mutex);
        worker->result = result;
        worker->completed = 1;
        pthread_cond_signal(&worker->done);
        if (worker->stopping) break;
    }
    pthread_cond_broadcast(&worker->done);
    pthread_mutex_unlock(&worker->mutex);
    return NULL;
}

int native_draft_worker_create(native_draft_worker *worker) {
    if (!worker) return EINVAL;
    memset(worker, 0, sizeof(*worker));
    int error = pthread_mutex_init(&worker->mutex, NULL);
    if (error) return error;
    worker->resources = HAS_MUTEX;
    error = pthread_cond_init(&worker->work, NULL);
    if (error) goto fail;
    worker->resources |= HAS_WORK;
    error = pthread_cond_init(&worker->done, NULL);
    if (error) goto fail;
    worker->resources |= HAS_DONE;
    error = pthread_create(&worker->thread, NULL, run_worker, worker);
    if (error) goto fail;
    worker->resources |= HAS_THREAD;
    return 0;
fail:
    /* No thread exists on these paths; primitives have no users. */
    native_draft_worker_destroy(worker);
    return error;
}

static int lock_live(native_draft_worker *worker) {
    if (!worker || !(worker->resources & HAS_THREAD)) return EINVAL;
    return pthread_mutex_lock(&worker->mutex);
}

int native_draft_worker_submit(native_draft_worker *worker,
                               native_draft_job_fn callback, void *context) {
    if (!callback) return EINVAL;
    int error = lock_live(worker);
    if (error) return error;
    if (worker->terminal_error)
        return unlock_result(worker, worker->terminal_error);
    if (worker->stopping) return unlock_result(worker, ECANCELED);
    if (worker->outstanding) return unlock_result(worker, EBUSY);
    worker->callback = callback;
    worker->context = context;
    worker->completed = 0;
    worker->outstanding = 1;
    error = pthread_cond_signal(&worker->work);
    if (error) {
        worker->outstanding = 0;
        worker->callback = NULL;
        worker->context = NULL;
    }
    return unlock_result(worker, error);
}

int native_draft_worker_poll(native_draft_worker *worker, int *completed) {
    if (!completed) return EINVAL;
    int error = lock_live(worker);
    if (error) return error;
    if (!worker->outstanding) return unlock_result(worker, ENOENT);
    if (worker->terminal_error)
        return unlock_result(worker, worker->terminal_error);
    *completed = worker->completed;
    return unlock_result(worker, 0);
}

int native_draft_worker_wait(native_draft_worker *worker, int *result) {
    int error = lock_live(worker);
    if (error) return error;
    if (pthread_equal(pthread_self(), worker->thread))
        return unlock_result(worker, EDEADLK);
    if (!worker->outstanding) return unlock_result(worker, ENOENT);
    while (!worker->completed) {
        if (worker->terminal_error)
            return unlock_result(worker, worker->terminal_error);
        error = pthread_cond_wait(&worker->done, &worker->mutex);
        if (error) return unlock_result(worker, error);
    }
    if (result) *result = worker->result;
    worker->outstanding = 0;
    worker->completed = 0;
    worker->callback = NULL;
    worker->context = NULL;
    return unlock_result(worker, 0);
}

int native_draft_worker_destroy(native_draft_worker *worker) {
    if (!worker) return EINVAL;
    int error;
    if (worker->resources & HAS_THREAD) {
        if (pthread_equal(pthread_self(), worker->thread)) return EDEADLK;
        error = pthread_mutex_lock(&worker->mutex);
        if (error) return error;
        int was_stopping = worker->stopping;
        worker->stopping = 1;
        error = pthread_cond_signal(&worker->work);
        if (error) worker->stopping = was_stopping;
        error = unlock_result(worker, error);
        if (error) return error;
        error = pthread_join(worker->thread, NULL);
        if (error) return error; /* Keep resources/context intact for retry. */
        worker->resources &= ~HAS_THREAD;
        worker->outstanding = 0;
        worker->callback = NULL;
        worker->context = NULL;
    }
    if (worker->resources & HAS_DONE) {
        error = pthread_cond_destroy(&worker->done);
        if (error) return error;
        worker->resources &= ~HAS_DONE;
    }
    if (worker->resources & HAS_WORK) {
        error = pthread_cond_destroy(&worker->work);
        if (error) return error;
        worker->resources &= ~HAS_WORK;
    }
    if (worker->resources & HAS_MUTEX) {
        error = pthread_mutex_destroy(&worker->mutex);
        if (error) return error;
        worker->resources &= ~HAS_MUTEX;
    }
    return 0;
}
