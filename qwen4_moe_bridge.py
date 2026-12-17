"""Guarded layer-zero parity adapter. Call after qwen4_moe_oracle.references."""
from contextlib import contextmanager
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from tools.exporters.export_qwen4_project import project_source
from parity_native_qwen4_project import ROOT, read, require_guard
from qwen4_moe_oracle import META


class _Hot(C.Structure):
    _fields_ = [(k, C.c_size_t) for k in
                "layers experts slab_bytes sign_bytes payload_bytes payload_preads".split()]


class _Cold(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in "hits misses read_bytes".split()] + [
        (k, C.c_size_t) for k in "slab_bytes slot_bytes slots".split()]


def _build(tmp, *, reduce_tail=False):
    if type(reduce_tail) is not bool:
        raise ValueError("Expected boolean tail policy")
    dylib = tmp / "moe.dylib"
    objc = ("routed_moe router moe_submit hot_encode cold_submit cold_encode gu_input route_project project "
            "rotate swiglu scatter stage reduce index hot_index hot_store").split()
    c = "cold routes route_stage route_layout hot_plan".split()
    subprocess.run(["clang", "-O2", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                    f"-DNATIVE_QWEN4_T1_REDUCE_TAIL={int(reduce_tail)}",
                    "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                    *(f"native_qwen4_{m}.m" for m in objc),
                    *(f"native_qwen4_{m}.c" for m in c),
                    "parity_native_qwen4_moe.m", "-o", dylib], cwd=ROOT, check=True)
    lib = C.CDLL(str(dylib), use_errno=True)
    ptr, strings, sizes = C.c_void_p, C.POINTER(C.c_char_p), C.POINTER(C.c_size_t)
    lib.moe_fixture_create.argtypes = [C.c_char_p, strings, strings, sizes]
    lib.moe_fixture_create.restype = ptr
    lib.moe_fixture_create_routed.argtypes = [*lib.moe_fixture_create.argtypes, ptr, C.c_size_t]
    lib.moe_fixture_create_routed.restype = ptr
    lib.moe_fixture_stats.argtypes = [ptr, C.POINTER(_Hot), C.POINTER(_Cold)]
    lib.moe_fixture_run.argtypes = [ptr, C.c_size_t, *([ptr]*6), sizes]
    lib.moe_fixture_run_routed.argtypes = [ptr, *([ptr]*6), sizes]
    lib.moe_fixture_destroy.argtypes = [ptr]
    for fn in (lib.moe_fixture_stats, lib.moe_fixture_run, lib.moe_fixture_run_routed,
               lib.moe_fixture_destroy):
        fn.restype = C.c_int
    return lib


def _small_tensors(path):
    # Read only the maps and selected lookup tables, never the expert slabs.
    with path.open("rb", buffering=0) as stream:
        n = int.from_bytes(stream.read(8), "little")
        if not 0 < n <= 16 << 20:
            raise ValueError("Invalid safetensors header")
        return {key: (path, n+8, entry) for key, entry in json.loads(stream.read(n)).items()}


def _tensor(path, base, entry, count):
    dtype = entry["dtype"]
    allowed = {"U8": "u1"} if count == 256 else {"F16": "<f2", "F32": "<f4", "BF16": "<u2"}
    a, b = entry["data_offsets"]
    if (dtype not in allowed or type(a) is not int or type(b) is not int or a < 0
            or b-a != count*np.dtype(allowed[dtype]).itemsize):
        raise ValueError("Invalid lookup table or routing map")
    with path.open("rb", buffering=0) as f:
        data = np.frombuffer(os.pread(f.fileno(), b-a, base+a), allowed[dtype], count=count)
    if dtype == "BF16":
        data = (data.astype(np.uint32) << 16).view(np.float32)
    return data


def _tables(values):
    # Pinned fast_kernels._lut_inputs(staged=False, sg8=False). The three
    # HT bindings are dummy half[512]. RTR1 is unused for layer 0.
    result = [bytes(1024)]*3 + [bytes(131072)]
    for k in (2, 3, 4):
        lut = values.get(f"rtr{k}")
        if lut is None:
            result.append(bytes({2: 65536, 3: 131072, 4: 8192}[k]))
            continue
        vals = np.asarray(lut, dtype=np.float16).reshape(4096)
        if not np.isfinite(vals).all():
            raise ValueError("Nonfinite lookup table")
        if k != 4:
            # build_rtr_multitable(k, g=2): older state first, then newer.
            idx = np.arange(1 << (12+k))
            vals = np.stack((vals[idx >> k], vals[idx & 4095]), axis=1)
        result.append(vals.tobytes())
    return result


def _inputs(upstream, model):
    # references() imports this exact module from the pinned Git archive.
    runtime = sys.modules.get("runtime_mlx.qwen4.model")
    if runtime is None:
        raise RuntimeError("Run the pinned oracle before opening the bridge")
    raw = read(model / "layer_00_meta.json", 350412)
    if hashlib.sha256(raw).hexdigest() != META:
        raise ValueError("Wrong layer-0 metadata")
    meta = json.loads(raw)["experts"]
    packed, global_luts = model / "layer_00_packed.safetensors", model / "luts.safetensors"
    local = _small_tensors(packed)
    base = _small_tensors(global_luts)
    sources, tables = [], []
    for side, n in (("gu", 2048), ("dn", 512)):
        ids = _tensor(*local[f"exp.{side}.fmt"], 256)
        formats = meta[f"{side}_formats"]
        used = {runtime.ID_TO_FMT[int(i)] for i in np.unique(ids)}
        if not used or not used <= ({"rtr2", "rtr3", "rtr4"} if side == "dn"
                                    else {"rtr2", "rtr3"}):
            raise ValueError("Unexpected layer-0 format")
        # Resolve the oracle's exact side-specific override precedence on
        # header entries, before fetching any lookup data.
        overrides = runtime.expert_lut_overrides(side, formats, ids, local, base)
        resolved = base | overrides
        values = {fmt: _tensor(*resolved[fmt], 4096) for fmt in used}
        fids = runtime._moe_kernel_fids([runtime.FK_FMT_ID[f] for f in used], n)
        sources.append(project_source(upstream, n, fids).encode())
        tables.extend(_tables(values))
    sources.extend((ROOT / f"qwen4_{name}.metal").read_bytes()
                   for name in ("rotate", "swiglu", "scatter", "gu_input", "reduce"))
    return sources, tables


def _check(ok):
    if not ok:
        err = C.get_errno()
        raise OSError(err, f"Native MoE parity: {os.strerror(err)}")


def _array(a, dtype, shape):
    if (not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != dtype
            or not a.flags.c_contiguous or not a.flags.aligned):
        raise ValueError("Invalid MoE array")


class _Bridge:
    def __init__(self, lib, handle):
        self.lib, self.handle = lib, handle

    def _active(self):
        if not self.handle:
            raise RuntimeError("Closed MoE bridge")
        require_guard()

    def stats(self):
        self._active()
        hot, cold = _Hot(), _Cold()
        _check(self.lib.moe_fixture_stats(self.handle, C.byref(hot), C.byref(cold)))
        return tuple({k: getattr(s, k) for k, _ in s._fields_} for s in (hot, cold))

    def __call__(self, x, ids, weights, shared):
        self._active()
        if not isinstance(x, np.ndarray) or x.ndim != 2 or not 1 <= len(x) <= 4:
            raise ValueError("Expected 1..4 rows")
        n = len(x)
        for a, dtype, width in ((x, np.uint16, 2048), (ids, np.uint32, 8),
                                (weights, np.float32, 8), (shared, np.uint16, 2048)):
            _array(a, dtype, (n, width))
        routes = np.empty((n, 8, 2048), np.float32)
        output = np.empty_like(x)
        args = x, ids, weights, shared, routes, output
        _check(self.lib.moe_fixture_run(self.handle, n, *(a.ctypes.data for a in args),
                                        (C.c_size_t*6)(*(a.nbytes for a in args))))
        return routes, output


class _RoutedBridge(_Bridge):
    def __call__(self, x, shared):
        self._active()
        for a in (x, shared):
            _array(a, np.uint16, (1, 2048))
        ids = np.empty((1, 8), np.uint32)
        weights = np.empty((1, 8), np.float32)
        routes = np.empty((1, 8, 2048), np.float32)
        output = np.empty((1, 2048), np.uint16)
        args = x, ids, weights, shared, routes, output
        _check(self.lib.moe_fixture_run_routed(self.handle, *(a.ctypes.data for a in args),
                                               (C.c_size_t*6)(*(a.nbytes for a in args))))
        return ids, weights, routes, output


@contextmanager
def open_bridge(upstream, model, tmp, *, gate=None, reduce_tail=False):
    """With a BF16 gate, call(x, shared) returns ids, weights, routes, output bits."""
    require_guard()
    if gate is not None:
        _array(gate, np.uint16, (256, 2048))
    lib = _build(Path(tmp).resolve(strict=True), reduce_tail=reduce_tail)
    require_guard()
    root = Path(model).resolve(strict=True)
    sources, tables = _inputs(upstream, root)
    if gate is not None:
        sources = [*sources, (ROOT / "qwen4_router.metal").read_bytes()]
    require_guard()
    args = (os.fsencode(root), (C.c_char_p*(7 if gate is None else 8))(*sources),
            (C.c_char_p*14)(*tables), (C.c_size_t*14)(*map(len, tables)))
    if gate is None:
        handle = lib.moe_fixture_create(*args)
    else:
        handle = lib.moe_fixture_create_routed(*args, gate.ctypes.data, gate.nbytes)
    _check(handle)
    bridge = (_Bridge if gate is None else _RoutedBridge)(lib, handle)
    try:
        hot, cold = bridge.stats()
        if (hot["slab_bytes"] + hot["sign_bytes"] > 128 << 20
                or cold["slab_bytes"] > 16 << 20 or cold["slots"] < 8):
            raise ValueError("Unexpected parity store capacity")
        yield bridge
    finally:
        bridge.handle = None
        # A failed fence retains native ownership. Retry terminal command
        # errors once; never free a still-live submission on timeout.
        if not lib.moe_fixture_destroy(handle):
            err = C.get_errno()
            _check(lib.moe_fixture_destroy(handle))
            raise OSError(err, "MoE drain failed on first attempt")
