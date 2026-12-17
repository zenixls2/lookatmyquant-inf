# Native single-slot draft executor

`native_draft_worker.h` / `native_draft_worker.c` provide a generic persistent
pthread executor. Jobs are **C callbacks executing on the worker thread**; there
is no Python execution backend, model dependency, or GPU API in the executor.
The native checkpoint benchmark integrates it through `--draft-background`.
Python unittest is only the compiler/test launcher.

## Native checkpoint integration

`tools/benchmarks/bench_native_target_checkpoint.py --draft-background` requires a DSpark or
DFlash2 checkpoint. The fixture forwards this flag to native code; Python does
not execute proposals. Initialization creates one pthread and a separate
Metal command queue. One fixed stack job context is reused until shutdown.
Drafter embedding/head work and DSpark context pushes use the isolated queue.
DFlash2's backbone already owns its own queue.

The native callback runs GPU waits and optional Core ML calls on the worker,
not in the target queue. Main can submit unchanged-policy asynchronous SSD
staging after publishing the draft task. It joins before reading proposals or
reusing shared target draft scratch. No next-block target verification is
submitted while the shared draft buffers are leased to the worker.

This is stream isolation and a nonblocking **submit API**, not a claim that
dependent verification becomes nonblocking or that Metal runs both queues
simultaneously. The current benchmark caller still waits for proposals at the
dependency boundary. It does not implement speculative next-block state.

Report fields: `draft_background`, `draft_queue_isolated`,
`draft_worker_jobs`, and `draft_worker_wait_seconds`. Worker wait includes
useful draft computation; it is not solely synchronization overhead.

The executor/job storage and model buffers are preallocated; Objective-C
benchmark reporting, proposal NSNumber/NSArray objects, Metal command buffers
and encoders, and optional Core ML internals can still allocate. Do not label
the complete inference pipeline allocation-free.

### First actual-checkpoint stream-isolation screen

AC-gated control/background/background/control, shared-loop 128 outputs,
capacity 192, 32 sink tokens, eight recent pages, four SSD readers, with
window prefetch enabled in both arms:

| Drafter | Caller-thread tok/s | Worker/isolated queue tok/s | Change |
|---|---:|---:|---:|
| DFlash2 | 15.386163 | 15.374934 | −0.073% |
| DSpark | 15.105586 | 15.189748 | +0.557% |

All 1,024 output IDs and complete verification windows matched controls.
Every candidate reported isolated queues and 19 completed draft jobs.
Host dependency waits were 0.932–0.979 seconds per run; this includes draft
compute, not just worker overhead. No convincing end-to-end gain is
established; keep opt-in. GPU frequency was not measured.
Raw: `~/kv-cache-validation/draft-background-short-{dflash2,dspark}-*.json`.

## Fixed memory and execution ownership

- The caller owns the exposed `native_draft_worker` storage. Treat its fields as
  private; never copy/move a live instance. `create(&worker)` initializes fresh,
  possibly uninitialized storage. Keep that storage alive through successful
  `destroy`.
- This layer calls no allocator, including during creation. It holds one fixed
  callback/context slot, not a linked list or growing queue. There is **zero
  executor allocation per submit/poll/wait**.
- `pthread_create` and platform pthread initialization may internally allocate
  thread stacks, TLS, and runtime bookkeeping. Create once before decoding;
  this API does not promise an allocation-free operating-system thread setup.
- Preallocate and reuse the job context and its input/output buffers before
  decoding. The callback itself must also avoid allocations if the full
  application requires allocation-free jobs.
- Only one controlling thread may call a given worker's API; externally
  serialize it. The callback runs concurrently with that thread, and must
  return normally without cancelling/exiting the pthread. Do not call this
  worker's API from its callback (`wait`/`destroy` reject self-join).
- Accepted context, callback code, and referenced resources must survive until
  successful `wait` or successful `destroy`. Do not mutate callback-read
  inputs or read callback-written outputs during that interval without your
  own synchronization. The worker never frees the context.

`submit` only publishes the slot and signals the worker. It does not wait for
the callback to start or finish. Its small internal mutex is not a lock-free
or hard-real-time guarantee. `poll` is a non-consuming synchronized query,
not a spin loop. Only `wait` consumes completion; submitting after completion
but before `wait` still returns `EBUSY`.

This separates CPU draft work from the controlling target thread. It does
**not** automatically isolate a GPU command stream: a callback using a GPU
must independently own/use the appropriate device queue and synchronize its
resources. A callback that submits onto the target's queue can still occupy
that queue. No GPU behavior or performance is claimed by these CPU tests.

## API and errors

All executor functions return `0` on success or an errno number directly.
They do not communicate executor errors through thread-local `errno`.

```c
int native_draft_worker_create(native_draft_worker *worker);
int native_draft_worker_submit(native_draft_worker *worker,
                              int (*callback)(void *), void *context);
int native_draft_worker_poll(native_draft_worker *worker, int *completed);
int native_draft_worker_wait(native_draft_worker *worker, int *result);
int native_draft_worker_destroy(native_draft_worker *worker);
```

`poll` takes an output pointer (rather than returning completion in the error
channel); `wait`'s result pointer may be NULL. Callback result is arbitrary,
including `1` for success and `0` for failure. A callback's result is not the
executor's return code. Callback failures do not poison the next job.

Important errors:

| Condition | Return |
| --- | --- |
| Invalid pointer, NULL callback, or non-live API use | `EINVAL` |
| Slot reserved, including completed-but-unconsumed | `EBUSY` |
| `poll`/`wait` without an outstanding job | `ENOENT` |
| Submission after shutdown started | `ECANCELED` |
| Worker calling its own `wait`/`destroy` | `EDEADLK` |
| pthread setup/notification/wait/join failure | pthread errno value |

A failed work notification rolls submission back while holding the mutex,
so the callback has not accepted the context and submission can be retried.
A failed wait leaves the slot reserved. A failed join retains the worker's
primitives and job context: retry `destroy`, **do not free or reinitialize**.
Destruction drains an accepted callback and joins before releasing storage
ownership; it never cancels work. A stuck callback can therefore block
destruction forever. Successful destruction is idempotent. Setup failure
unwinds initialized primitives; `destroy` can also be called to complete
cleanup after a setup error before reusing storage. Corrupting primitives,
using uninitialized storage without `create`, violating controller
serialization, and async pthread cancellation are outside the contract.

## Reusable context example

`errno` is thread-local: if an existing draft function returns `1`/`0` plus
`errno`, capture that error in the job context **on the worker**.

```c
struct draft_context {
    /* Preallocated inputs, scratch, and output buffers belong here. */
    int callback_errno;
};

static int draft_job(void *opaque) {
    struct draft_context *job = opaque;
    errno = 0;
    int ok = run_native_draft(job); /* application-provided C function */
    job->callback_errno = ok ? 0 : errno;
    return ok;
}

native_draft_worker worker;
struct draft_context job = {0};
int error = native_draft_worker_create(&worker); /* before decode loop */
/* Check error before continuing. */
error = native_draft_worker_submit(&worker, draft_job, &job);
/* Check error; controller can now do independent target work. */
int completed;
error = native_draft_worker_poll(&worker, &completed); /* optional */
int draft_ok;
error = native_draft_worker_wait(&worker, &draft_ok);
/* Only after successful wait: inspect draft_ok and job.callback_errno,
   consume output, then refill and resubmit the same job storage. */
error = native_draft_worker_destroy(&worker); /* check/retry on error */
```

## CPU tests

```sh
python3 -m unittest -v tests.runtime.test_native_draft_worker
```

The tests compile both the production translation unit and a C harness with
strict C11 warnings, then execute actual pthread callbacks. A gated callback
proves submit returns before completion without timing thresholds. Coverage
includes non-consuming poll, busy-before-wait, 10,000 jobs on one persistent
thread, callback failures, NULL validation, initialization unwinding,
notification rollback, wait retry, join retry preserving live context,
self-join rejection, and draining an in-flight callback during destroy.
Source checks reject heap/virtual-memory allocator calls in the executor.
