"""Small text-only OpenAI HTTP adapter; requires an injected generation backend."""
import hmac
import json
import logging
import math
import select
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator, Protocol

from service_operations import (
    DeadlineExceeded, OperationCancelled, QueueFull, ServiceOperations, ServiceUnavailable,
)


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: tuple[dict[str, str], ...]
    max_tokens: int | None
    temperature: float | None
    top_p: float | None


@dataclass(frozen=True)
class GenerationEnd:
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int

    def usage(self):
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


class GenerationBackend(Protocol):
    def generate(self, request: ChatRequest, cancel: threading.Event
                 ) -> Iterator[str | GenerationEnd]:
        """Yield decoded text, then exactly one terminal event with actual counts.

        Observe cancel during generation and release resources when closed.
        Calls may run concurrently; serialize internally if necessary.
        """
        ...


class RequestError(Exception):
    def __init__(self, message, *, status=400, param=None, code=None):
        super().__init__(message)
        self.status = status
        self.param = param
        self.code = code


def parse_request(body, models):
    if not isinstance(body, dict):
        raise RequestError("Expected a JSON object")
    supported = {"model", "messages", "max_tokens", "max_completion_tokens",
                 "temperature", "top_p", "stream", "stream_options", "n"}
    for key in body.keys() - supported:
        raise RequestError(f"Unsupported parameter: {key}", param=key)
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise RequestError("model must be a nonempty string", param="model")
    if model not in models:
        raise RequestError("Model not found", status=404, param="model", code="model_not_found")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a nonempty list", param="messages")
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] not in ("system", "developer", "user", "assistant")
                or not isinstance(message["content"], str)):
            raise RequestError("Expected text-only messages with role and content", param="messages")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise RequestError("Specify only one token limit", param="max_tokens")
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
        raise RequestError("Token limit must be a positive integer", param="max_tokens")
    for key, upper in (("temperature", 2), ("top_p", 1)):
        value = body.get(key)
        if value is not None and (type(value) not in (float, int)
                                  or not 0 <= value <= upper or not math.isfinite(value)):
            raise RequestError(f"{key} must be between 0 and {upper}", param=key)
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise RequestError("Only n=1 is supported", param="n")
    stream = body.get("stream", False)
    if type(stream) is not bool:
        raise RequestError("stream must be a boolean", param="stream")
    options = body.get("stream_options", {})
    if (not isinstance(options, dict) or options.keys() - {"include_usage"}
            or type(options.get("include_usage", False)) is not bool
            or ("stream_options" in body and not stream)):
        raise RequestError("Invalid stream_options", param="stream_options")
    return (ChatRequest(model, tuple(messages), max_tokens, body.get("temperature"),
                        body.get("top_p")), stream, options.get("include_usage", False))


def _watch_disconnect(connection, operation, cancel, disconnected, finished):
    # No keep-alive or pipelining: pending bytes after the body are unexpected.
    while not finished.is_set():
        try:
            operation.checkpoint()
            readable, _, _ = select.select([connection], [], [], 0.05)
            if readable and not connection.recv(1, socket.MSG_PEEK):
                disconnected.set()
                operation.cancel()
                cancel.set()
                return
            if readable:
                finished.wait(0.05)
        except OSError:
            disconnected.set()
            operation.cancel()
            cancel.set()
            return
        except OperationCancelled:
            cancel.set()
            return


def make_server(backend: GenerationBackend, models, *, host="127.0.0.1", port=0,
                operations=None, max_concurrency=1, max_queue=0,
                generation_timeout=None, read_timeout=10.0, api_key=None):
    """Create a stdlib HTTP server; caller owns serve_forever/shutdown/close.

    Model IDs are explicitly supplied by the caller and must be backed by its
    generator. An injected service is managed by its caller, including readiness;
    otherwise the already-initialized backend is marked ready immediately.
    Generation timeout includes queue time. Read timeout is socket inactivity
    (also bounds stalled writes). Shutdown stops admission and server_close
    waits for admitted operations and connection handlers to finish.
    Optional bearer authentication is provided; TLS is not provided.
    Connections are closed after each request; TCP half-closes are treated as
    cancellation. Cancellation is cooperative, including during prefill.
    """
    if not callable(getattr(backend, "generate", None)):
        raise TypeError("An explicit generation backend is required")
    models = tuple(models)
    if not models or any(not isinstance(model, str) or not model for model in models):
        raise ValueError("Supply at least one model ID")
    if len(set(models)) != len(models):
        raise ValueError("Model IDs must be unique")
    if not math.isfinite(read_timeout) or read_timeout <= 0:
        raise ValueError("read_timeout must be finite and positive")
    if generation_timeout is not None and (
            not math.isfinite(generation_timeout) or generation_timeout < 0):
        raise ValueError("generation_timeout must be finite and nonnegative")
    if api_key is not None and (not isinstance(api_key, str) or not api_key):
        raise ValueError("api_key must be a nonempty string")
    if operations is None:
        operations = ServiceOperations(max_concurrency=max_concurrency, max_queue=max_queue)
        operations.mark_ready()

    class Server(ThreadingHTTPServer):
        daemon_threads = False

        def shutdown(self):
            self.operations.begin_shutdown()
            super().shutdown()

        def server_close(self):
            self.operations.begin_shutdown()
            super().server_close()

    class Handler(BaseHTTPRequestHandler):
        timeout = read_timeout

        def _headers(self, status, content_type, length=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Connection", "close")
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()
            self.close_connection = True

        def _json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            self._headers(status, "application/json", len(data))
            self.wfile.write(data)

        def _error_payload(self, error):
            return {"error": {"message": str(error),
                              "type": "server_error" if error.status >= 500 else "invalid_request_error",
                              "param": error.param, "code": error.code}}

        def _error(self, error):
            self._json(error.status, self._error_payload(error))

        def _authorized(self):
            if api_key is None:
                return True
            authorization = self.headers.get("Authorization", "")
            if hmac.compare_digest(authorization.encode("utf-8"),
                                   ("Bearer " + api_key).encode("utf-8")):
                return True
            self._error(RequestError("Invalid API key", status=401, code="invalid_api_key"))
            return False

        def do_GET(self):
            if not self._authorized():
                return
            if self.path == "/readyz":
                ready = operations.status().ready
                return self._json(200 if ready else 503, {"ready": ready})
            if self.path != "/v1/models":
                return self._error(RequestError("Route not found", status=404))
            self._json(200, {"object": "list", "data": [
                {"id": model, "object": "model", "created": 0, "owned_by": "local"}
                for model in models
            ]})

        def do_POST(self):
            if not self._authorized():
                return
            if self.path != "/v1/chat/completions":
                return self._error(RequestError("Route not found", status=404))
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise RequestError("Transfer-Encoding is unsupported")
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    raise RequestError("Content-Length is required") from None
                if not 0 < length <= 1024 * 1024:
                    raise RequestError("Invalid body size")
                try:
                    raw = self.rfile.read(length)
                except TimeoutError:
                    raise RequestError("Request body timed out", status=408,
                                       code="request_timeout") from None
                if len(raw) != length:
                    raise RequestError("Incomplete request body")
                try:
                    body = json.loads(raw)
                except (ValueError, UnicodeError, RecursionError):
                    raise RequestError("Invalid JSON") from None
                request, stream, include_usage = parse_request(body, models)
            except RequestError as error:
                return self._error(error)
            self._generate(request, stream, include_usage)

        def _sse(self, payload):
            data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=True)
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _generate(self, request, stream, include_usage):
            try:
                operation = operations.submit(timeout=generation_timeout)
            except QueueFull:
                return self._error(RequestError("Service queue is full", status=429,
                                                code="queue_full"))
            except ServiceUnavailable:
                return self._error(RequestError("Service is not ready", status=503,
                                                code="service_unavailable"))
            except DeadlineExceeded:
                return self._error(RequestError("Generation deadline exceeded", status=504,
                                                code="deadline_exceeded"))
            cancel = threading.Event()
            disconnected = threading.Event()
            finished = threading.Event()
            watcher = threading.Thread(target=_watch_disconnect,
                                       args=(self.connection, operation, cancel, disconnected,
                                             finished), daemon=True)
            iterator = None
            started = False
            envelope = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()),
                        "model": request.model}
            text = []

            def chunk(delta=None, reason=None, usage=None):
                payload = dict(envelope, object="chat.completion.chunk",
                               choices=[] if delta is None else [
                                   {"index": 0, "delta": delta, "finish_reason": reason}])
                if include_usage:
                    payload["usage"] = usage
                self._sse(payload)

            try:
                watcher.start()
                operation.__enter__()
                operation.checkpoint()
                iterator = iter(backend.generate(request, cancel))
                terminal = None
                for event in iterator:
                    operation.checkpoint()
                    if terminal is not None:
                        raise ValueError("Backend yielded after terminal event")
                    if isinstance(event, GenerationEnd):
                        if (event.finish_reason not in ("stop", "length")
                                or any(type(count) is not int or count < 0 for count in
                                       (event.prompt_tokens, event.completion_tokens))):
                            raise ValueError("Invalid terminal event")
                        terminal = event
                    elif not isinstance(event, str):
                        raise ValueError("Invalid generation event")
                    else:
                        if stream:
                            if not started:
                                self._headers(200, "text/event-stream")
                                started = True
                                chunk({"role": "assistant"})
                            chunk({"content": event})
                        else:
                            text.append(event)
                operation.checkpoint()
                if terminal is None:
                    raise ValueError("Backend ended without terminal event")
                if stream:
                    if not started:
                        self._headers(200, "text/event-stream")
                        started = True
                        chunk({"role": "assistant"})
                    chunk({}, terminal.finish_reason)
                    if include_usage:
                        chunk(usage=terminal.usage())
                    self._sse("[DONE]")
                else:
                    self._json(200, dict(envelope, object="chat.completion", choices=[{
                        "index": 0, "message": {"role": "assistant", "content": "".join(text)},
                        "finish_reason": terminal.finish_reason,
                    }], usage=terminal.usage()))
            except (BrokenPipeError, ConnectionResetError):
                operation.cancel()
                cancel.set()
            except Exception as exc:
                cancel.set()
                # A cooperative backend may raise its own cancellation exception.
                # Prefer the service's authoritative reason if cancellation won.
                try:
                    operation.checkpoint()
                except OperationCancelled as cancellation:
                    exc = cancellation
                if isinstance(exc, DeadlineExceeded):
                    error = RequestError("Generation deadline exceeded", status=504,
                                         code="deadline_exceeded")
                elif isinstance(exc, OperationCancelled):
                    error = RequestError("Generation cancelled", status=503,
                                         code="operation_cancelled")
                else:
                    logging.exception("Generation failed")
                    error = RequestError("Generation failed", status=500, code="generation_failed")
                if disconnected.is_set():
                    return
                try:
                    if started:
                        self._sse(self._error_payload(error))
                    else:
                        self._error(error)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
            finally:
                finished.set()
                cancel.set()
                try:
                    if iterator is not None and hasattr(iterator, "close"):
                        iterator.close()
                except Exception:
                    logging.exception("Generation cleanup failed")
                finally:
                    if watcher.ident is not None:
                        watcher.join()
                    operation.close()

    server = Server((host, port), Handler)
    server.operations = operations
    return server
