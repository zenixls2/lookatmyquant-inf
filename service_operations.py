"""Thread-safe, backend-independent admission and operation lifecycle.

An adapter submits before starting backend work, enters the returned operation
to wait for its turn, and checks cancellation at safe backend boundaries.
Keep the operation open until backend work (including iterator cleanup) ends.
Cancellation never releases a running slot prematurely.
"""

import math
import threading
import time
from collections import deque
from dataclasses import dataclass


class ServiceUnavailable(RuntimeError):
    """The service is starting or draining."""


class QueueFull(RuntimeError):
    """All running and waiting slots are occupied."""


class OperationCancelled(RuntimeError):
    """An operation was cancelled cooperatively."""


class DeadlineExceeded(OperationCancelled):
    """An operation's monotonic deadline elapsed."""


@dataclass(frozen=True)
class ServiceStatus:
    ready: bool
    draining: bool
    running: int
    queued: int


class Operation:
    """A single-use admission ticket; use as a context manager or close explicitly."""

    def __init__(self, service, deadline):
        self._service = service
        self.deadline = deadline
        self._state = "queued"
        self._error = None
        self._entered = False

    def _check_locked(self):
        if self._error is None and self.deadline is not None:
            if time.monotonic() >= self.deadline:
                self._service._cancel_locked(self, DeadlineExceeded)
        if self._error is not None:
            raise self._error()
        if self._state == "closed":
            raise RuntimeError("operation is closed")

    def checkpoint(self):
        """Raise on cancellation or deadline; safe to call from backend code."""
        with self._service._condition:
            self._check_locked()

    def cancel(self):
        """Cancel from any thread (for example on a client disconnect)."""
        with self._service._condition:
            self._service._cancel_locked(self, OperationCancelled)

    def __enter__(self):
        service = self._service
        with service._condition:
            if self._entered:
                raise RuntimeError("operation may only be entered once")
            self._entered = True
            try:
                while True:
                    self._check_locked()
                    if self._state == "running":
                        return self
                    remaining = (None if self.deadline is None else
                                 max(0, self.deadline - time.monotonic()))
                    service._condition.wait(
                        None if remaining is None else min(remaining, threading.TIMEOUT_MAX)
                    )
            except BaseException:
                self.close()
                raise

    def close(self):
        """Release the ticket after all backend work and cleanup have finished."""
        with self._service._condition:
            self._service._close_locked(self)

    def __exit__(self, *_):
        self.close()


class ServiceOperations:
    """Bounded FIFO admission, initially unready, with irreversible shutdown.

    ``max_concurrency`` limits admitted running tickets; ``max_queue`` limits
    additional waiting tickets. No worker threads or backend objects are owned.
    """

    def __init__(self, *, max_concurrency=1, max_queue=0):
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        if type(max_queue) is not int or max_queue < 0:
            raise ValueError("max_queue must be a nonnegative integer")
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self._condition = threading.Condition()
        self._ready = False
        self._draining = False
        self._running = set()
        self._queue = deque()

    def mark_ready(self):
        """Enable admission once backend initialization has succeeded."""
        with self._condition:
            if self._draining:
                raise ServiceUnavailable("service is draining")
            self._ready = True

    def status(self):
        with self._condition:
            self._promote_locked()
            return ServiceStatus(self._ready, self._draining,
                                 len(self._running), len(self._queue))

    def submit(self, *, timeout=None, deadline=None):
        """Admit immediately or raise; timeout covers both queue and execution.

        Supply a relative timeout in seconds or an absolute time.monotonic()
        deadline. The caller must enter/close every successfully returned ticket.
        """
        if timeout is not None and deadline is not None:
            raise ValueError("specify timeout or deadline, not both")
        if timeout is not None:
            if not math.isfinite(timeout) or timeout < 0:
                raise ValueError("timeout must be finite and nonnegative")
            deadline = time.monotonic() + timeout
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        with self._condition:
            if not self._ready:
                raise ServiceUnavailable("service is not ready")
            if deadline is not None and deadline <= time.monotonic():
                raise DeadlineExceeded()
            self._promote_locked()
            if len(self._running) >= self.max_concurrency and len(self._queue) >= self.max_queue:
                raise QueueFull("service queue is full")
            operation = Operation(self, deadline)
            self._queue.append(operation)
            self._promote_locked()
            return operation

    def _promote_locked(self):
        now = time.monotonic()
        for operation in tuple(self._queue):
            if operation.deadline is not None and operation.deadline <= now:
                self._queue.remove(operation)
                operation._error = DeadlineExceeded
                operation._state = "closed"
        while self._queue and len(self._running) < self.max_concurrency:
            operation = self._queue.popleft()
            operation._state = "running"
            self._running.add(operation)
        self._condition.notify_all()

    def _cancel_locked(self, operation, error):
        if operation._state == "closed" or operation._error is not None:
            return
        operation._error = error
        if operation._state == "queued":
            self._close_locked(operation)
        else:
            self._condition.notify_all()

    def _close_locked(self, operation):
        if operation._state == "closed":
            return
        if operation._state == "queued":
            self._queue.remove(operation)
        else:
            self._running.remove(operation)
        operation._state = "closed"
        self._promote_locked()

    def begin_shutdown(self, *, cancel_pending=False, cancel_running=False):
        """Stop admission; optionally cancel queued and/or running operations.

        By default previously admitted operations drain in FIFO order.
        Running cancellations are cooperative and still require ticket closure.
        """
        with self._condition:
            self._ready = False
            self._draining = True
            if cancel_pending:
                # Remove the whole queue before any slot can be promoted.
                for operation in self._queue:
                    operation._error = OperationCancelled
                    operation._state = "closed"
                self._queue.clear()
            if cancel_running:
                for operation in self._running:
                    self._cancel_locked(operation, OperationCancelled)
            self._condition.notify_all()

    def wait_drained(self, timeout=None):
        """Wait for zero outstanding tickets; return False on timeout."""
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ValueError("timeout must be finite and nonnegative")
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._running or self._queue:
                self._promote_locked()
                if not self._running and not self._queue:
                    break
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(
                    None if remaining is None else min(remaining, threading.TIMEOUT_MAX)
                )
            return True
