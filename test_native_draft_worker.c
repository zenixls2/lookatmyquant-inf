/* CPU-only harness; fault injection wraps pthread calls, not the callback. */
#define _POSIX_C_SOURCE 200809L
#include "native_draft_worker.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int fail_create, fail_cond_init, fail_signal, fail_join, fail_wait;
static int cond_init_calls, create_calls;
static pthread_t controller;

static int test_create(pthread_t *t, const pthread_attr_t *a,
                       void *(*entry)(void *), void *arg) {
    ++create_calls;
    if (fail_create) { fail_create = 0; return EAGAIN; }
    return pthread_create(t, a, entry, arg);
}
static int test_cond_init(pthread_cond_t *c, const pthread_condattr_t *a) {
    if (++cond_init_calls == fail_cond_init) return ENOMEM;
    return pthread_cond_init(c, a);
}
static int test_signal(pthread_cond_t *c) {
    /* Only fail controller notifications, never callback completion. */
    if (pthread_equal(pthread_self(), controller) && fail_signal) {
        fail_signal = 0;
        return EIO;
    }
    return pthread_cond_signal(c);
}
static int test_join(pthread_t t, void **value) {
    if (fail_join) { fail_join = 0; return EAGAIN; }
    return pthread_join(t, value);
}
static int test_wait(pthread_cond_t *c, pthread_mutex_t *m) {
    if (pthread_equal(pthread_self(), controller) && fail_wait) {
        fail_wait = 0;
        return EIO;
    }
    return pthread_cond_wait(c, m);
}

#define pthread_create test_create
#define pthread_cond_init test_cond_init
#define pthread_cond_signal test_signal
#define pthread_join test_join
#define pthread_cond_wait test_wait
#include "native_draft_worker.c"
#undef pthread_create
#undef pthread_cond_init
#undef pthread_cond_signal
#undef pthread_join
#undef pthread_cond_wait

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    int entered, release, finished;
    int value;
    pthread_t thread;
} gate;

static void gate_init(gate *g) {
    memset(g, 0, sizeof(*g));
    assert(!pthread_mutex_init(&g->mutex, NULL));
    assert(!pthread_cond_init(&g->cond, NULL));
}
static void gate_destroy(gate *g) {
    assert(!pthread_cond_destroy(&g->cond));
    assert(!pthread_mutex_destroy(&g->mutex));
}
static int blocked_job(void *context) {
    gate *g = context;
    assert(!pthread_mutex_lock(&g->mutex));
    g->entered = 1;
    g->thread = pthread_self();
    assert(!pthread_cond_broadcast(&g->cond));
    while (!g->release)
        assert(!pthread_cond_wait(&g->cond, &g->mutex));
    g->value = 42;
    g->finished = 1;
    assert(!pthread_cond_broadcast(&g->cond));
    assert(!pthread_mutex_unlock(&g->mutex));
    return -17;
}
static void await_entry(gate *g) {
    assert(!pthread_mutex_lock(&g->mutex));
    while (!g->entered)
        assert(!pthread_cond_wait(&g->cond, &g->mutex));
    assert(!pthread_mutex_unlock(&g->mutex));
}
static void release_gate(gate *g) {
    assert(!pthread_mutex_lock(&g->mutex));
    g->release = 1;
    assert(!pthread_cond_broadcast(&g->cond));
    assert(!pthread_mutex_unlock(&g->mutex));
}
static int simple_job(void *context) {
    if (context) ++*(int *)context;
    return 1;
}

static void lifecycle(void) {
    native_draft_worker w;
    gate g;
    gate_init(&g);
    assert(!native_draft_worker_create(&w));
    int done = 99, result = 88, count = 0;
    assert(native_draft_worker_poll(&w, &done) == ENOENT && done == 99);
    assert(native_draft_worker_wait(&w, &result) == ENOENT && result == 88);
    /* If submit ran synchronously, this test would deadlock and time out. */
    assert(!native_draft_worker_submit(&w, blocked_job, &g));
    await_entry(&g);
    assert(!pthread_equal(g.thread, controller));
    assert(!native_draft_worker_poll(&w, &done) && done == 0);
    assert(native_draft_worker_submit(&w, simple_job, &count) == EBUSY);
    release_gate(&g);
    /* Synchronize completion without consuming the executor slot. */
    assert(!pthread_mutex_lock(&g.mutex));
    while (!g.finished) assert(!pthread_cond_wait(&g.cond, &g.mutex));
    assert(!pthread_mutex_unlock(&g.mutex));
    do {
        assert(!native_draft_worker_poll(&w, &done));
    } while (!done);
    assert(native_draft_worker_submit(&w, simple_job, &count) == EBUSY);
    assert(!native_draft_worker_poll(&w, &done) && done == 1);
    assert(!native_draft_worker_wait(&w, &result) && result == -17);
    assert(g.value == 42 && count == 0);
    for (int i = 0; i < 10000; ++i) {
        assert(!native_draft_worker_submit(&w, simple_job, &count));
        assert(!native_draft_worker_wait(&w, &result) && result == 1);
    }
    assert(count == 10000 && create_calls == 1);
    assert(!native_draft_worker_submit(&w, simple_job, NULL));
    assert(!native_draft_worker_wait(&w, NULL));
    assert(!native_draft_worker_destroy(&w));
    assert(!native_draft_worker_destroy(&w));
    assert(native_draft_worker_submit(&w, simple_job, NULL) == EINVAL);
    gate_destroy(&g);
}

static void errors(void) {
    native_draft_worker w;
    memset(&w, 0, sizeof(w));
    int done = 7, count = 0, result;
    assert(native_draft_worker_create(NULL) == EINVAL);
    assert(native_draft_worker_submit(NULL, simple_job, NULL) == EINVAL);
    assert(native_draft_worker_poll(NULL, &done) == EINVAL);
    assert(native_draft_worker_wait(NULL, NULL) == EINVAL);
    assert(native_draft_worker_destroy(NULL) == EINVAL);
    assert(native_draft_worker_poll(&w, &done) == EINVAL);
    for (int i = 1; i <= 2; ++i) {
        cond_init_calls = 0;
        fail_cond_init = i;
        assert(native_draft_worker_create(&w) == ENOMEM);
        assert(!native_draft_worker_destroy(&w));
    }
    fail_cond_init = 0;
    fail_create = 1;
    assert(native_draft_worker_create(&w) == EAGAIN);
    assert(!native_draft_worker_destroy(&w));
    assert(!native_draft_worker_create(&w));
    assert(native_draft_worker_submit(&w, NULL, NULL) == EINVAL);
    assert(native_draft_worker_poll(&w, NULL) == EINVAL);
    fail_signal = 1;
    assert(native_draft_worker_submit(&w, simple_job, &count) == EIO);
    assert(native_draft_worker_wait(&w, &result) == ENOENT);
    assert(count == 0);
    assert(!native_draft_worker_submit(&w, simple_job, &count));
    assert(!native_draft_worker_wait(&w, &result) && result == 1);
    assert(count == 1);
    fail_signal = 1;
    assert(native_draft_worker_destroy(&w) == EIO);
    assert(!native_draft_worker_submit(&w, simple_job, &count));
    assert(!native_draft_worker_wait(&w, NULL));
    assert(!native_draft_worker_destroy(&w));
}

static void retry_wait_join(void) {
    native_draft_worker w;
    gate g;
    gate_init(&g);
    assert(!native_draft_worker_create(&w));
    assert(!native_draft_worker_submit(&w, blocked_job, &g));
    await_entry(&g);
    int result = 93;
    fail_wait = 1;
    assert(native_draft_worker_wait(&w, &result) == EIO && result == 93);
    assert(native_draft_worker_submit(&w, simple_job, NULL) == EBUSY);
    release_gate(&g);
    assert(!native_draft_worker_wait(&w, &result) && result == -17);
    gate_destroy(&g);
    gate_init(&g);
    assert(!native_draft_worker_submit(&w, blocked_job, &g));
    await_entry(&g);
    fail_join = 1;
    assert(native_draft_worker_destroy(&w) == EAGAIN);
    /* Failed join must not release or clear the still-live job's storage. */
    assert(w.context == &g && w.outstanding);
    assert(native_draft_worker_submit(&w, simple_job, NULL) == ECANCELED);
    release_gate(&g);
    assert(!native_draft_worker_destroy(&w));
    assert(g.finished && g.value == 42);
    gate_destroy(&g);
}

typedef struct { native_draft_worker *worker; gate *g; } release_context;
static void *release_during_destroy(void *context) {
    release_context *r = context;
    /* Observe destroy's shutdown request under its own synchronization. */
    for (;;) {
        assert(!pthread_mutex_lock(&r->worker->mutex));
        int stopping = r->worker->stopping;
        assert(!pthread_mutex_unlock(&r->worker->mutex));
        if (stopping) break;
        struct timespec pause = {0, 1000000};
        nanosleep(&pause, NULL);
    }
    release_gate(r->g);
    return NULL;
}
static void destroy_inflight(void) {
    native_draft_worker w;
    gate g;
    gate_init(&g);
    assert(!native_draft_worker_create(&w));
    assert(!native_draft_worker_submit(&w, blocked_job, &g));
    await_entry(&g);
    release_context r = {&w, &g};
    pthread_t releaser;
    assert(!pthread_create(&releaser, NULL, release_during_destroy, &r));
    assert(!native_draft_worker_destroy(&w));
    assert(g.finished && g.value == 42);
    assert(!pthread_join(releaser, NULL));
    gate_destroy(&g);
}

static int self_job(void *context) {
    native_draft_worker *w = context;
    assert(native_draft_worker_wait(w, NULL) == EDEADLK);
    assert(native_draft_worker_destroy(w) == EDEADLK);
    errno = EDOM; /* Thread-local errno is not a completion channel. */
    return 0;
}
static void callback_failure(void) {
    native_draft_worker w;
    assert(!native_draft_worker_create(&w));
    int result = 4;
    assert(!native_draft_worker_submit(&w, self_job, &w));
    assert(!native_draft_worker_wait(&w, &result) && result == 0);
    assert(!native_draft_worker_submit(&w, simple_job, NULL));
    assert(!native_draft_worker_wait(&w, &result) && result == 1);
    assert(!native_draft_worker_destroy(&w));
}

int main(int argc, char **argv) {
    assert(argc == 2);
    controller = pthread_self();
    if (!strcmp(argv[1], "lifecycle")) lifecycle();
    else if (!strcmp(argv[1], "errors")) errors();
    else if (!strcmp(argv[1], "retry")) retry_wait_join();
    else if (!strcmp(argv[1], "destroy")) destroy_inflight();
    else if (!strcmp(argv[1], "callback")) callback_failure();
    else return 2;
    return 0;
}
