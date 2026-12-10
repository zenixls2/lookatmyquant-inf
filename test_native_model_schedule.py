"""CPU trace parity with the actual upstream fallback traversal (no MLX)."""
import ast
import ctypes as C
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from verify_region_dependencies import dependencies, earliest_levels, ready_before

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("INKLING_MODEL_PY",
                             Path.home() / "src/lookatmyquant/runtime_mlx/inkling/model.py"))


class Cache(C.Structure):
    _fields_ = [("slots", C.c_void_p)] + [
        (name, C.c_size_t) for name in
        ("layers", "loop_start", "loop_end", "loop_passes", "slot_count")
    ] + [("shared_loop_kv", C.c_int), ("lineage", C.c_uint64)]


class Flags(C.Structure):
    _fields_ = [("is_sliding", C.c_int), ("is_block_boundary", C.c_int)]


class Mapping(C.Structure):
    _fields_ = [("conv_slot", C.c_size_t), ("kv_slot", C.c_size_t),
                ("kv_commit", C.c_int)]


class Event(C.Structure):
    _fields_ = [("kind", C.c_int), ("visit", C.c_size_t), ("pass_", C.c_size_t),
                ("block_count", C.c_size_t), ("layer", C.c_size_t),
                ("flags", Flags), ("mapping", Mapping), ("has_messages", C.c_int),
                ("message_query", C.c_size_t), ("previous_block_start", C.c_size_t),
                ("previous_block_count", C.c_size_t),
                ("normalized_blocks", C.POINTER(C.c_float))]


CALLBACK = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(Event))


class Hidden(int):
    shape = (1, 1, 1)

    def astype(self, _):
        return self

    def __getitem__(self, _):
        return self


def upstream_trace(start, end, passes, shared, flags):
    tree = ast.parse(SOURCE.read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "_forward_core")
    trace = []
    visit = 0

    def residual(query, blocks, h):
        if query == "final":
            trace.append(("final", visit, tuple(blocks), h))
            return (h,)
        return (query, tuple(blocks), h)

    class Layer:
        def __init__(self, i, sliding, boundary):
            self.i, self.is_sliding, self.is_block_boundary = i, sliding, boundary

        def __call__(self, h, blocks, positions, cache, slot, messages,
                     kv_slot=None, kv_commit=True):
            nonlocal visit
            trace.append(("layer", visit, self.i, slot,
                          slot if kv_slot is None else kv_slot, bool(kv_commit),
                          tuple(blocks), h, messages, bool(self.is_block_boundary)))
            visit += 1
            return Hidden(visit)

    namespace = {"mx": SimpleNamespace(arange=lambda *a, **kw: Hidden(0), int32=0,
                                        float32=0),
                 "block_attn_res": residual, "rms_norm": lambda h, *a: h}
    # Future annotations avoid importing the upstream dependency types.
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    model = SimpleNamespace(
        _fast=False, embed=lambda _: Hidden(0),
        cfg=SimpleNamespace(loop_start=start, loop_end=end, loop_passes=passes,
                            shared_loop_kv=shared, num_hidden_layers=len(flags),
                            rms_norm_eps=0),
        layers=[Layer(i, *f) for i, f in enumerate(flags)],
        message_in_q=list(range(end - start)), final_in_q="final", final_norm_w=None,
        lm_head=lambda h: h)
    namespace["_forward_core"](model, [], cache=SimpleNamespace(seq_len=0))
    return trace


class NativeModelScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        lib = Path(cls.tmp.name) / "schedule.so"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-Wall", "-Wextra",
                        "-Werror", "-pedantic", "-shared", "-fPIC",
                        *[str(ROOT / f) for f in ("native_model_schedule.c",
                           "native_inference_cache.c", "kv_slab.c", "array_layout.c")],
                        "-o", str(lib)], check=True)
        cls.lib = C.CDLL(str(lib))
        cls.lib.inference_cache_init.argtypes = [C.POINTER(Cache), C.c_size_t,
            C.c_size_t, C.c_size_t, C.c_size_t, C.c_int]
        cls.lib.inference_cache_free.argtypes = [C.POINTER(Cache)]
        cls.lib.inference_cache_free.restype = None
        cls.lib.native_model_traverse.argtypes = [C.POINTER(Cache), C.c_size_t,
                                                    C.POINTER(Flags), CALLBACK, C.c_void_p]
        cls.lib.native_model_traverse.restype = C.c_int

    def run_trace(self, start, end, passes, shared, flags, stop=None):
        cache = Cache()
        mapped_passes = max(1, passes) if end > start else 1
        self.assertEqual(self.lib.inference_cache_init(C.byref(cache), len(flags),
                         start, end, mapped_passes, shared), 0)
        trace, errors = [], []
        blocks, h = [], 0
        saved, previous = None, None
        events = []

        @CALLBACK
        def callback(_, ptr):
            nonlocal blocks, h, saved, previous
            try:
                e = ptr.contents
                events.append(e.kind)
                if stop is not None and len(events) == stop:
                    return 0
                if e.kind == 0:
                    self.assertEqual(len(blocks), e.block_count)
                    saved = (h, blocks.copy())
                elif e.kind == 1:
                    self.assertIsNotNone(saved)
                    begin = e.previous_block_start
                    previous = (tuple(blocks[begin:begin + e.previous_block_count]), h)
                    h, blocks = saved[0], saved[1].copy()
                    self.assertEqual(len(blocks), e.block_count)
                elif e.kind == 2:
                    self.assertEqual(len(blocks), e.block_count)
                    msg = (e.message_query, *previous) if e.has_messages else None
                    m = e.mapping
                    trace.append(("layer", e.visit, e.layer, m.conv_slot, m.kv_slot,
                                  bool(m.kv_commit), tuple(blocks), h, msg,
                                  bool(e.flags.is_block_boundary)))
                    if e.flags.is_block_boundary:
                        blocks.append(h)
                    h = e.visit + 1
                elif e.kind == 3:
                    self.assertEqual(len(blocks), e.block_count)
                    trace.append(("final", e.visit, tuple(blocks), h))
                else:
                    self.fail("unexpected event")
                return 1
            except Exception as exc:
                errors.append(exc)
                return 0

        try:
            result = self.lib.native_model_traverse(C.byref(cache), passes,
                         (Flags * len(flags))(*(Flags(*f) for f in flags)), callback, None)
            if errors:
                raise errors[0]
            self.assertEqual(result, int(stop is None))
        finally:
            self.lib.inference_cache_free(C.byref(cache))
        return trace, events

    @unittest.skipUnless(SOURCE.is_file(), "upstream fallback source unavailable")
    def test_extracted_fallback_trace(self):
        for flags in ([(i % 2, i % 2 == 0) for i in range(7)],
                      [(i % 2, False) for i in range(7)],
                      [(i % 2, True) for i in range(7)]):
            for start, end in ((2, 6), (1, 5), (0, 7), (3, 3), (0, 0), (7, 7)):
                for passes in (0, 1, 2, 4):
                    for shared in (0, 1):
                        with self.subTest(start=start, end=end, passes=passes,
                                          shared=shared, flags=flags):
                            actual, events = self.run_trace(start, end, passes, shared, flags)
                            self.assertEqual(actual, upstream_trace(start, end, passes,
                                                                    shared, flags))
                            self.assertEqual(events.count(0), 1)
                            self.assertEqual(events.count(1), max(0, passes - 1))
                            self.assertEqual(events[-1], 3)

    def test_stop_callback(self):
        _, events = self.run_trace(1, 3, 4, 1, [(0, 1)] * 4, stop=5)
        self.assertEqual(events, [2, 0, 2, 2, 1])

    def test_verification_region_dependencies(self):
        flags = [(i % 6 != 5, i % 6 == 0) for i in range(24)]
        trace, _ = self.run_trace(6, 18, 3, 1, flags)
        graph = dependencies(trace, 8)
        levels = earliest_levels(graph)
        # First shared global (layer 11) reads the previous token's final
        # pass commit (visit 35), not its previous first-pass visit.
        self.assertIn((0, 35), graph[1, 11])
        self.assertIn((1, 11), graph[1, 35])
        self.assertIn((1, 23), graph[1, 35])
        self.assertEqual(ready_before(graph, (0, 35), 1), list(range(11)))
        # The previous token's last recurrent visit (layer 17) is another
        # shared global commit, distinct from the first one.
        self.assertIn((0, 41), graph[1, 17])
        self.assertEqual(ready_before(graph, (0, 41), 1), list(range(17)))
        self.assertEqual(ready_before(graph, (0, 48), 1), list(range(49)))
        self.assertEqual(max(levels.values()), 49 + 7 * 25)
        self.assertEqual([levels[i, 48] for i in range(8)],
                         [49 + i * 25 for i in range(8)])
        accepted = dependencies(trace, 8, accepted_only=True)
        self.assertEqual(max(earliest_levels(accepted).values()), 8 * 49)
        self.assertEqual(ready_before(accepted, (0, 48), 1), [])

    def test_verification_dependency_slots_unshared(self):
        flags = [(i % 6 != 5, i % 6 == 0) for i in range(24)]
        trace, _ = self.run_trace(6, 18, 3, 0, flags)
        graph = dependencies(trace, 8)
        self.assertIn((0, 11), graph[1, 11])
        self.assertNotIn((0, 35), graph[1, 11])
        self.assertEqual(max(earliest_levels(graph).values()), 49 + 7)

    def test_invalid_schedule_is_rejected_before_callbacks(self):
        cache = Cache()
        self.assertEqual(self.lib.inference_cache_init(C.byref(cache), 4, 1, 3, 2, 1), 0)
        calls = []

        @CALLBACK
        def callback(_, ptr):
            calls.append(ptr.contents.kind)
            return 1

        flags = (Flags * 4)(*(Flags(0, 1) for _ in range(4)))
        try:
            self.assertEqual(self.lib.native_model_traverse(C.byref(cache), 3, flags,
                                                           callback, None), 0)
            flags[3].is_block_boundary = 2
            self.assertEqual(self.lib.native_model_traverse(C.byref(cache), 2, flags,
                                                           callback, None), 0)
            self.assertEqual(calls, [])
        finally:
            self.lib.inference_cache_free(C.byref(cache))


if __name__ == "__main__":
    unittest.main()
