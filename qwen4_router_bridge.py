"""Watchdog-only stock router adapter for qwen4_router_oracle.Case."""
from contextlib import contextmanager
import ctypes as C
import os
from pathlib import Path
import subprocess
from threading import Lock

import numpy as np

from parity_native_qwen4_project import ROOT, require_guard


def _build(tmp):
    dylib = tmp / "router.dylib"
    subprocess.run(["clang", "-O2", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                    "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                    "native_qwen4_router.m", "parity_native_qwen4_router.m", "-o", dylib],
                   cwd=ROOT, check=True)
    lib = C.CDLL(str(dylib), use_errno=True)
    lib.router_fixture_create.argtypes = [C.c_char_p]
    lib.router_fixture_create.restype = C.c_void_p
    lib.router_fixture_run.argtypes = [C.c_void_p]*7 + [C.POINTER(C.c_size_t)]
    lib.router_fixture_run.restype = C.c_int
    lib.router_fixture_destroy.argtypes = [C.c_void_p]
    lib.router_fixture_destroy.restype = C.c_int
    return lib


def _check(ok):
    if not ok:
        err = C.get_errno()
        raise OSError(err, f"Native router parity: {os.strerror(err)}")


class _Bridge:
    def __init__(self, lib, handle):
        self.lib, self.handle = lib, handle
        self.lock = Lock()

    def __call__(self, x, router_w):
        with self.lock:
            if not self.handle:
                raise RuntimeError("Closed router bridge")
            require_guard()
            for a, rows in ((x, 1), (router_w, 256)):
                if (not isinstance(a, np.ndarray) or a.dtype != np.uint16
                        or a.shape != (rows, 2048) or not a.flags.c_contiguous
                        or not a.flags.aligned or np.any((a & 0x7f80) == 0x7f80)):
                    raise ValueError("Expected contiguous finite BF16 router words")
            outputs = (np.empty((1, 256), np.float32), np.empty((1, 256), np.float32),
                       np.empty((1, 8), np.uint32), np.empty((1, 8), np.float32))
            arrays = (x, router_w, *outputs)
            _check(self.lib.router_fixture_run(
                self.handle, *(a.ctypes.data for a in arrays),
                (C.c_size_t*6)(*(a.nbytes for a in arrays))))
            return outputs

    def close(self):
        with self.lock:
            handle, self.handle = self.handle, None
            if handle and not self.lib.router_fixture_destroy(handle):
                # A terminal error clears pending; an unfinished fence retains
                # ownership even if this final drain attempt also fails.
                err = C.get_errno()
                _check(self.lib.router_fixture_destroy(handle))
                raise OSError(err, "Router drain failed on first attempt")


@contextmanager
def open_bridge(tmp):
    require_guard()
    lib = _build(Path(tmp).resolve(strict=True))
    source = (ROOT / "qwen4_router.metal").read_bytes()
    require_guard()
    handle = lib.router_fixture_create(source)
    _check(handle)
    bridge = _Bridge(lib, handle)
    try:
        yield bridge
    finally:
        bridge.close()
