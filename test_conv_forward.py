"""Synthetic CPU short convolution tests and opt-in upstream MLX CPU parity."""
import ast
import ctypes as C
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("INKLING_MODEL_PY",
    str(Path.home() / "src/lookatmyquant/runtime_mlx/inkling/model.py")))
FP = C.POINTER(C.c_float)


class Tensor(C.Structure):
    _fields_ = [("data", FP), ("count", C.c_size_t), ("rank", C.c_size_t),
                ("shape", C.c_size_t * 32)]


class History(C.Structure):
    _fields_ = [("history", C.c_void_p), ("full", C.c_void_p),
                *[(name, C.c_size_t) for name in
                  ("batch", "channels", "kernel", "max_chunk")]]


def ptr(a):
    return a.ctypes.data_as(FP)


def tensor(a):
    return Tensor(ptr(a), a.size, a.ndim, (C.c_size_t * 32)(*a.shape))


def fixture(kernel):
    rng = np.random.default_rng(1234 + kernel)
    return tuple(rng.normal(size=s).astype(np.float32) for s in
                 [(7, 6), (7, 5), (kernel, 6), (2 * kernel, 5)])


def reference(x, d, w, p, dynamic):
    kernel, channels = w.shape
    out = np.empty_like(x)
    for t in range(len(x)):
        for c in range(channels):
            acc = 0.0
            for k in range(kernel):
                src = t - k if dynamic else t + k - kernel + 1
                weight = float(w[k, c])
                if dynamic:
                    weight += float(np.dot(d[t], p[(c // 3) * kernel + k]))
                if src >= 0:
                    acc += weight * float(x[src, c])
            out[t, c] = (acc + x[t, c]) / math.sqrt(
                (2 if dynamic else 1) * kernel + 1)
    return out


class ConvForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "conv.so"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-O2",
                        "-Wall", "-Wextra", "-Werror", "-pedantic", "-shared",
                        "-fPIC", *[str(ROOT / s) for s in
                                   ("conv_forward.c", "native_inference_cache.c",
                                    "kv_slab.c", "array_layout.c")],
                        "-lm", "-o", str(lib)], check=True)
        cls.lib = C.CDLL(str(lib))
        hp, tp, sz = C.POINTER(History), C.POINTER(Tensor), C.c_size_t
        cls.lib.conv_history_init.argtypes = [hp, sz, sz, sz, sz]
        cls.lib.conv_history_reset.argtypes = [hp]
        cls.lib.conv_history_reset.restype = None
        cls.lib.conv_history_free.argtypes = [hp]
        cls.lib.conv_history_free.restype = None
        cls.lib.short_conv_forward.argtypes = [hp, tp, FP, sz, C.c_int, FP]
        cls.lib.short_conv_forward_add.argtypes = [hp, tp, FP, sz, C.c_int, FP, FP]
        cls.lib.dynamic_short_conv_forward.argtypes = [
            hp, tp, tp, sz, FP, FP, sz, C.c_int, FP]

    def history(self, kernel, batch=1, max_chunk=7):
        h = History()
        self.assertEqual(self.lib.conv_history_init(
            C.byref(h), batch, 6, kernel, max_chunk), 0)
        self.addCleanup(self.lib.conv_history_free, C.byref(h))
        return h

    def call(self, h, x, d, w, p, dynamic, commit=1, heads=2):
        out = np.full_like(x, -999)
        wt, pt = tensor(w), tensor(p)
        if dynamic:
            status = self.lib.dynamic_short_conv_forward(
                C.byref(h), C.byref(wt), C.byref(pt), heads, ptr(x), ptr(d),
                len(x), commit, ptr(out))
        else:
            status = self.lib.short_conv_forward(
                C.byref(h), C.byref(wt), ptr(x), len(x), commit, ptr(out))
        return status, out

    def run_chunks(self, chunks, x, d, w, p, dynamic):
        h = self.history(len(w))
        offset, results = 0, []
        for n in chunks:
            status, out = self.call(h, x[offset:offset+n], d[offset:offset+n],
                                    w, p, dynamic)
            self.assertEqual(status, 0)
            results.append(out)
            offset += n
        return np.concatenate(results)

    def test_reference_and_chunking(self):
        for kernel in (1, 2, 4, 5):
            x, d, w, p = fixture(kernel)
            for dynamic in (False, True):
                with self.subTest(kernel=kernel, dynamic=dynamic):
                    full = self.run_chunks([7], x, d, w, p, dynamic)
                    np.testing.assert_allclose(full, reference(x, d, w, p, dynamic),
                                               rtol=2e-6, atol=2e-6)
                    for chunks in ([1]*7, [2, 1, 4], [4, 3]):
                        np.testing.assert_array_equal(
                            full, self.run_chunks(chunks, x, d, w, p, dynamic))

    def test_static_residual_fusion(self):
        for kernel in (1, 2, 4, 5):
            x, d, w, p = fixture(kernel)
            residual = x[::-1].copy()
            reference_history, fused_history = self.history(kernel), self.history(kernel)
            for start, end, commit in ((0, 2, 1), (2, 5, 0), (2, 5, 1), (5, 7, 1)):
                chunk = x[start:end]
                status, expected = self.call(reference_history, chunk, d[start:end],
                                             w, p, False, commit)
                self.assertEqual(status, 0)
                actual = np.empty_like(chunk)
                self.assertEqual(self.lib.short_conv_forward_add(
                    C.byref(fused_history), C.byref(tensor(w)), ptr(chunk),
                    len(chunk), commit, ptr(residual[start:end]), ptr(actual)), 0)
                np.testing.assert_array_equal(actual, expected + residual[start:end])
                if kernel > 1:
                    size = (kernel - 1) * 6 * 4
                    self.assertEqual(C.string_at(fused_history.history, size),
                                     C.string_at(reference_history.history, size))

    def test_arm_dynamic_projection_parity(self):
        rng = np.random.default_rng(53)
        for channels, heads, hidden, kernel in ((32, 4, 2048, 4),
                                                (30, 6, 2048, 5),
                                                (30, 6, 19, 5)):
            x = rng.normal(size=(7, channels)).astype(np.float32)
            d = rng.normal(size=(7, hidden)).astype(np.float32)
            w = rng.normal(size=(kernel, channels)).astype(np.float32)
            p = rng.normal(scale=0.1, size=(heads * kernel, hidden)).astype(np.float32)
            results = []
            for mode in ("0", "1"):
                h = History()
                self.assertEqual(self.lib.conv_history_init(
                    C.byref(h), 1, channels, kernel, 7), 0)
                self.addCleanup(self.lib.conv_history_free, C.byref(h))
                outputs = []
                with patch.dict(os.environ, {"NATIVE_ARM_CPU_OPT": mode}):
                    for start, end, commit in ((0, 2, 1), (2, 5, 0), (2, 7, 1)):
                        status, out = self.call(h, x[start:end], d[start:end],
                                                w, p, True, commit, heads)
                        self.assertEqual(status, 0)
                        outputs.append(out)
                results.append(outputs)
            for actual, expected in zip(*results):
                np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    def test_rejected_and_transient_calls_preserve_history(self):
        x, d, w, p = fixture(4)
        for dynamic in (False, True):
            h = self.history(4, max_chunk=4)
            self.assertEqual(self.call(h, x[:2], d[:2], w, p, dynamic)[0], 0)
            before = C.string_at(h.history, 3 * 6 * 4)
            for bad_w, bad_p, heads, commit, n in [
                (w[:-1], p, 2, 1, 2), (w, p, 2, 3, 2), (w, p, 2, 1, 5),
                *([(w, p[:-1], 2, 1, 2), (w, p, 4, 1, 2)] if dynamic else [])]:
                status, out = self.call(h, x[:n], d[:n], bad_w, bad_p,
                                        dynamic, commit, heads)
                self.assertNotEqual(status, 0)
                self.assertTrue(np.all(out == -999))
                self.assertEqual(C.string_at(h.history, len(before)), before)
            status, out = self.call(h, x[2:5], d[2:5], w, p, dynamic, 0)
            self.assertEqual(status, 0)
            self.assertEqual(C.string_at(h.history, len(before)), before)
            np.testing.assert_allclose(out, reference(x, d, w, p, dynamic)[2:5],
                                       rtol=2e-6, atol=2e-6)
            self.assertEqual(self.call(h, x[2:6], d[2:6], w, p, dynamic)[0], 0)
            self.lib.conv_history_reset(C.byref(h))
            status, out = self.call(h, x[6:], d[6:], w, p, dynamic)
            self.assertEqual(status, 0)
            np.testing.assert_allclose(out, reference(x[6:], d[6:], w, p, dynamic),
                                       rtol=2e-6, atol=2e-6)

    @unittest.skipUnless(os.environ.get("RUN_UPSTREAM_CONV_CPU") == "1",
                         "set RUN_UPSTREAM_CONV_CPU=1 for actual upstream MLX CPU")
    def test_actual_upstream_cpu(self):
        import mlx.core as mx

        # Execute upstream function bodies, including the compiled K=4 helpers
        # and real cache update, without importing unrelated model/GPU code.
        mx.set_default_device(mx.cpu)
        tree = ast.parse(SOURCE.read_text())
        names = {"_f32", "_short_conv4_t1", "_short_conv4_tn", "short_conv",
                 "_dyn_conv4_compiled", "dynamic_short_conv"}
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in names]
        cache_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                         and node.name == "Inkling2Cache")
        update = next(node for node in cache_cls.body if isinstance(node, ast.FunctionDef)
                      and node.name == "update_conv")
        namespace = dict(mx=mx, math=math, lru_cache=lru_cache,
                         Inkling2Cache=SimpleNamespace)
        exec(compile(ast.Module(body=functions + [update], type_ignores=[]),
                     str(SOURCE), "exec"), namespace)
        self.assertTrue(names.issubset(namespace))
        for kernel in (1, 2, 4, 5):
            x, d, w, p = fixture(kernel)
            for dynamic in (False, True):
                # Upstream update_conv [:, -need:, :] retains all rows at
                # K=1, so only its fresh-cache call matches intended semantics.
                for chunks in ([7],) if kernel == 1 else ([7], [1]*7, [2, 1, 4]):
                    cache = SimpleNamespace(conv_states=[[None]*4], _spec_recording=False)
                    cache.update_conv = namespace["update_conv"].__get__(cache)
                    offset, results = 0, []
                    for n in chunks:
                        a = mx.array(x[None, offset:offset+n])
                        if dynamic:
                            b = mx.array(d[None, offset:offset+n])
                            result = namespace["dynamic_short_conv"](
                                a, b, mx.array(w), mx.array(p), 2, cache, 0, 0)
                        else:
                            result = namespace["short_conv"](a, mx.array(w), cache, 0, 0)
                        mx.eval(result)
                        results.append(np.array(result)[0])
                        offset += n
                    actual = self.run_chunks(chunks, x, d, w, p, dynamic)
                    np.testing.assert_allclose(actual, np.concatenate(results),
                                               rtol=2e-5, atol=2e-5)
