"""Serve native CPU inference through the existing Python HTTP/tokenizer boundary."""

import ctypes as C
import os
import secrets
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from pathlib import Path

from openai_http_server import GenerationEnd, RequestError
from tokenizer_adapter import TokenizerAdapter


class Stop(IntEnum):
    INVALID = 0
    LENGTH = 1
    EOS = 2
    CANCELLED = 3
    FORWARD_ERROR = 4
    SAMPLING_ERROR = 5


class Options(C.Structure):
    _fields_ = [
        ("vocab_size", C.c_size_t), ("start_position", C.c_size_t),
        ("max_new_tokens", C.c_size_t), ("eos_tokens", C.POINTER(C.c_size_t)),
        ("eos_count", C.c_size_t), ("temperature", C.c_double),
        ("top_p", C.c_double), ("top_k", C.c_size_t),
    ]


class Result(C.Structure):
    _fields_ = [
        ("stop", C.c_int), ("prompt_forwarded", C.c_size_t),
        ("generated", C.c_size_t), ("next_position", C.c_size_t),
        ("forward_status", C.c_int),
    ]


CancelCallback = C.CFUNCTYPE(C.c_int, C.c_void_p)
EmitCallback = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t)


def load_abi(path):
    """Bind the native_api.h ABI, including pointer-sized handles and IDs."""
    abi = C.CDLL(str(Path(path).expanduser().resolve()))
    handle = C.c_void_p
    size = C.c_size_t
    for name, args, result in (
        ("model_open", [C.c_char_p, C.c_char_p], handle),
        ("model_close", [handle], None),
        ("model_vocabulary", [handle], size),
        ("session_open", [handle, size, C.c_int], handle),
        ("session_close", [handle], None),
        ("session_generate", [
            handle, C.POINTER(Options), C.POINTER(size), size, C.c_uint64,
            CancelCallback, handle, EmitCallback, handle, C.POINTER(size),
            size, C.POINTER(Result),
        ], C.c_int),
    ):
        function = getattr(abi, "native_api_" + name)
        function.argtypes = args
        function.restype = result
    prefill_open = getattr(abi, "native_api_session_open_prefill", None)
    if prefill_open is not None:
        prefill_open.argtypes = [handle, size, C.c_int, C.c_int]
        prefill_open.restype = handle
    chunked_open = getattr(abi, "native_api_session_open_chunked", None)
    if chunked_open is not None:
        chunked_open.argtypes = [handle, size, C.c_int, size]
        chunked_open.restype = handle
    for name, args, result in (
        ("session_prefill_chunk", [handle], size),
        ("session_prefill", [handle, C.POINTER(size), size, CancelCallback, handle], C.c_int),
        ("session_snapshot", [handle, size, C.POINTER(size)], handle),
        ("session_restore", [handle, handle], C.c_int),
        ("snapshot_close", [handle], None),
    ):
        function = getattr(abi, "native_api_" + name, None)
        if function is not None:
            function.argtypes = args
            function.restype = result
    return abi


class NativeBackend:
    """One persistent model, fresh session per request and bounded text streaming."""

    def __init__(self, checkpoint, *, library, upstream, context=32768,
                 max_tokens=8192, temperature=0.0, top_p=1.0,
                 reasoning_effort="none", override=None,
                 skip_prefill_head=False, prefill_chunk=None,
                 concurrency=1, prefix_cache_bytes=0, overlap_prefill_chunk=None,
                 abi_loader=load_abi, adapter_loader=TokenizerAdapter.load):
        if not 1 <= concurrency <= 8:
            raise ValueError("Native concurrency must be between 1 and 8")
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.library = library
        self.upstream = Path(upstream).expanduser().resolve()
        self.context = context
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.override = Path(override).expanduser().resolve() if override else None
        self.skip_prefill_head = skip_prefill_head
        if prefill_chunk is not None and not 1 <= prefill_chunk <= context:
            raise ValueError("Native prefill chunk must be between 1 and context")
        if overlap_prefill_chunk is not None and (
                concurrency < 2 or prefill_chunk is None or
                not 1 <= overlap_prefill_chunk < prefill_chunk):
            raise ValueError("Overlap prefill chunk requires concurrency > 1 and "
                             "a smaller positive chunk than prefill_chunk")
        self.prefill_chunk = prefill_chunk
        if not 0 <= prefix_cache_bytes <= C.c_size_t(-1).value:
            raise ValueError("Native prefix cache byte limit is out of range")
        self.prefix_cache_bytes = prefix_cache_bytes
        self._prefix = None
        self.overlap_prefill_chunk = overlap_prefill_chunk
        self._abi_loader = abi_loader
        self._adapter_loader = adapter_loader
        self._loaded = None
        self._closed = False
        self._lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._active_sessions = 0
        self._slots = threading.BoundedSemaphore(concurrency)
        self._concurrency = concurrency
        self._executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="native-cpu")

    def _ensure_loaded(self):
        if self._loaded is not None:
            return
        adapter = self._adapter_loader(self.checkpoint, self.upstream,
                                       reasoning_effort=self.reasoning_effort)
        abi = self._abi_loader(self.library)
        if self.prefill_chunk is not None and not hasattr(abi, "native_api_session_open_chunked"):
            raise RuntimeError("Native library does not support chunked prefill")
        if self._concurrency > 1 and not hasattr(abi, "native_api_pipeline_supported"):
            raise RuntimeError("Concurrent native inference requires a GPU pipeline build")
        if self.skip_prefill_head and not hasattr(abi, "native_api_session_open_prefill"):
            raise RuntimeError("Native library does not support skipping prefill heads")
        if self.prefix_cache_bytes and not all(hasattr(abi, "native_api_" + name) for name in (
                "session_prefill_chunk", "session_prefill", "session_snapshot",
                "session_restore", "snapshot_close")):
            raise RuntimeError("Native library does not support prefix snapshots")
        model = abi.native_api_model_open(os.fsencode(self.checkpoint),
                                          os.fsencode(self.override) if self.override else None)
        if not model:
            raise RuntimeError("Native model initialization failed")
        try:
            vocabulary = abi.native_api_model_vocabulary(model)
            if not vocabulary or any(not 0 <= token < vocabulary
                                     for token in adapter.special_ids.values()):
                raise RuntimeError("Native model and tokenizer vocabulary mismatch")
            self._loaded = abi, model, vocabulary, adapter
        except BaseException:
            abi.native_api_model_close(model)
            raise

    def load(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Backend is closed")
            if self._loaded is None:
                self._executor.submit(self._load_serialized).result()

    def _load_serialized(self):
        with self._lifecycle:
            self._ensure_loaded()

    def _generate(self, request, cancelled, publish):
        if cancelled():
            return
        self._load_serialized()
        if cancelled():
            return
        abi, model, vocabulary, adapter = self._loaded
        try:
            with self._lifecycle:
                prompt = adapter.prepare_prompt({"messages": list(request.messages)})
        except adapter.server.RequestError as error:
            raise RequestError(str(error), param="messages") from error
        ids = prompt["ids"]
        available = self.context - len(ids)
        if available <= 0:
            raise RequestError("Prompt exceeds available context", param="messages",
                               code="exceed_context_size_error")
        if not ids or any(not 0 <= token < vocabulary for token in ids):
            raise RequestError("Prompt token outside native vocabulary", param="messages")
        limit = min(request.max_tokens or self.max_tokens, available)
        parser = adapter.output_parser(prompt["tool_names"])
        if cancelled():
            return
        prompt_ids = (C.c_size_t * len(ids))(*ids)
        eos_ids = (C.c_size_t * 1)(adapter.special_ids["eos"])
        output = (C.c_size_t * limit)()
        options = Options(vocabulary, 0, limit, eos_ids, len(eos_ids),
                          self.temperature if request.temperature is None else request.temperature,
                          self.top_p if request.top_p is None else request.top_p, 0)
        result = Result()
        callback_error = None

        def emit_events(events):
            for kind, value in events:
                if kind == "content" and not publish(value):
                    return False
            return not cancelled()

        @CancelCallback
        def cancel_callback(_):
            return cancelled()

        @EmitCallback
        def emit_callback(_, token):
            nonlocal callback_error
            if cancelled():
                return 1
            try:
                return not emit_events(parser.feed(token)) or parser.done
            except BaseException as error:
                # ctypes otherwise swallows exceptions escaping C callbacks.
                callback_error = error
                return 1

        with self._lifecycle:
            if cancelled():
                return
            if self.prefill_chunk is not None:
                chunk = self.prefill_chunk
                if self.overlap_prefill_chunk is not None and self._active_sessions:
                    chunk = self.overlap_prefill_chunk
                session = abi.native_api_session_open_chunked(
                    model, self.context, 0, chunk)
            elif self.skip_prefill_head:
                session = abi.native_api_session_open_prefill(model, self.context, 0, 1)
            else:
                session = abi.native_api_session_open(model, self.context, 0)
            if not session:
                raise RuntimeError("Native session initialization failed")
            self._active_sessions += 1
        try:
            if self.prefix_cache_bytes:
                start = self._prepare_prefix(abi, session, ids, cancel_callback, cancelled)
                if start is None or cancelled():
                    return
                options.start_position = start
                prompt_ids = (C.c_size_t * (len(ids) - start))(*ids[start:])
            ok = abi.native_api_session_generate(
                session, C.byref(options), prompt_ids, len(prompt_ids), secrets.randbits(64),
                cancel_callback, None, emit_callback, None, output, limit, C.byref(result))
        finally:
            with self._lifecycle:
                try:
                    abi.native_api_session_close(session)
                finally:
                    self._active_sessions -= 1
        if callback_error is not None:
            raise callback_error
        if cancelled():
            return
        if not ok:
            raise RuntimeError(f"Native generation failed: stop={result.stop}, "
                               f"forward_status={result.forward_status}")
        if result.stop == Stop.EOS or parser.done:
            finish = "stop"
        elif result.stop == Stop.LENGTH:
            finish = "length"
        else:
            raise RuntimeError(f"Unexpected native generation stop: {result.stop}")
        if emit_events(parser.close()):
            publish(GenerationEnd(finish, len(ids), result.generated))

    def _prepare_prefix(self, abi, session, ids, cancel_callback, cancelled):
        # Keep one complete prefill-chunk boundary before the final prompt
        # chunk. A hit may only reuse an identical token prefix; the final
        # chunk always runs normally to produce current-request logits.
        chunk = abi.native_api_session_prefill_chunk(session)
        target = ((len(ids) - 1) // chunk) * chunk
        start = 0
        with self._lifecycle:
            if self._prefix is not None:
                key, snapshot = self._prefix
                if len(key) <= target and tuple(ids[:len(key)]) == key:
                    if abi.native_api_session_restore(session, snapshot):
                        start = len(key)
        if target > start:
            prefix = (C.c_size_t * (target - start))(*ids[start:target])
            if not abi.native_api_session_prefill(session, prefix, len(prefix), cancel_callback, None):
                if cancelled():
                    return None
                raise RuntimeError("Native prefix prefill failed")
            if cancelled():
                return None
            with self._lifecycle:
                if cancelled():
                    return None
                # Evict before allocation, keeping the retained snapshot budget
                # strict even when concurrent misses complete together.
                if self._prefix is not None:
                    abi.native_api_snapshot_close(self._prefix[1])
                    self._prefix = None
                size = C.c_size_t()
                snapshot = abi.native_api_session_snapshot(session, self.prefix_cache_bytes, C.byref(size))
                if snapshot:
                    self._prefix = tuple(ids[:target]), snapshot
        return target

    def generate(self, request, cancel):
        while not cancel.is_set():
            if self._slots.acquire(timeout=0.05):
                break
        else:
            return
        try:
            abandoned = threading.Event()
            # One buffered event per admitted request. Completion and data
            # share a condition so an empty final buffer does not impose a
            # polling interval before the next request can be admitted.
            events = deque()
            changed = threading.Condition()

            def cancelled():
                return cancel.is_set() or abandoned.is_set()

            def publish(event):
                with changed:
                    while events and not cancelled():
                        changed.wait(timeout=0.05)
                    if cancelled():
                        return False
                    events.append(event)
                    changed.notify_all()
                    return True

            def completed(_):
                with changed:
                    changed.notify_all()

            with self._lock:
                if self._closed:
                    raise RuntimeError("Backend is closed")
                future = self._executor.submit(self._generate, request, cancelled, publish)
                future.add_done_callback(completed)
            try:
                while True:
                    with changed:
                        while not events and not future.done() and not cancelled():
                            changed.wait(timeout=0.05)
                        if cancelled() or not events:
                            break
                        event = events.popleft()
                        changed.notify_all()
                    if not cancelled():
                        yield event
            finally:
                # Closing the HTTP iterator must unblock a callback waiting for
                # queue space even when the caller did not set its cancel flag.
                with changed:
                    abandoned.set()
                    changed.notify_all()
                future.result()
        finally:
            self._slots.release()

    def _release(self):
        if self._loaded is not None:
            abi, model, _, _ = self._loaded
            self._loaded = None
            if self._prefix is not None:
                abi.native_api_snapshot_close(self._prefix[1])
                self._prefix = None
            abi.native_api_model_close(model)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        for _ in range(self._concurrency):
            self._slots.acquire()
        try:
            self._executor.submit(self._release).result()
        finally:
            self._executor.shutdown(wait=True)
            for _ in range(self._concurrency):
                self._slots.release()
