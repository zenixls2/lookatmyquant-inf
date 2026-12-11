"""Native CPU adaptive scheduling/bound tests; no Python model inference."""
import ctypes as C
import errno
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from test_native_ssd_slot import Native, Staged, build

ROOT = Path(__file__).resolve().parent


class AdaptiveStats(C.Structure):
    _fields_ = [('pages_read', C.c_uint32), ('pages_unread', C.c_uint32),
                ('log_unread_upper', C.c_double), ('omitted_mass_upper', C.c_double),
                ('finished', C.c_int)]


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        path = Path(cls.temp.name) / 'adaptive.dylib'
        subprocess.run(['clang', '-std=c11', '-shared', '-O2', '-Wall', '-Wextra',
                        '-Werror', str(ROOT / 'native_ssd_adaptive.c'),
                        '-o', str(path)], check=True)
        cls.lib = C.CDLL(str(path), use_errno=True)
        p, u = C.c_void_p, C.c_uint32
        signatures = {
            'create': (p, [u, u]), 'destroy': (None, [p]),
            'allocated_bytes': (C.c_uint64, [p]),
            'begin': (C.c_int, [p, p, p, u, C.c_double]),
            'next': (C.c_int, [p, C.c_double, C.POINTER(C.POINTER(u)),
                             C.POINTER(u), C.POINTER(AdaptiveStats)]),
            'complete': (C.c_int, [p]),
        }
        for name, (restype, args) in signatures.items():
            fn = getattr(cls.lib, 'native_ssd_adaptive_' + name)
            fn.restype, fn.argtypes = restype, args
        cls.slotlib = build(cls.temp.name)
        signatures = {
            'slot_bounds_enable': (C.c_int, [p]),
            'slot_bounds_allocated_bytes': (C.c_uint64, [p]),
            'slot_log_mass_upper': (C.c_int, [p, u, u, p, u, C.c_double,
                                           C.c_double, C.POINTER(C.c_double)]),
            'stage_read_chunk': (C.c_int, [p, p, p, u, u, C.POINTER(Staged)]),
        }
        for name, (restype, args) in signatures.items():
            fn = getattr(cls.slotlib, 'native_ssd_' + name)
            fn.restype, fn.argtypes = restype, args

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def begin(self, planner, bounds, protected, epsilon):
        bounds = np.asarray(bounds, np.float64)
        protected = np.asarray(protected, np.uint8)
        self.assertTrue(self.lib.native_ssd_adaptive_begin(
            planner, bounds.ctypes.data, protected.ctypes.data, len(bounds), epsilon))

    def next(self, planner, log_kept):
        ids, count, stats = C.POINTER(C.c_uint32)(), C.c_uint32(), AdaptiveStats()
        ok = self.lib.native_ssd_adaptive_next(
            planner, log_kept, C.byref(ids), C.byref(count), C.byref(stats))
        self.assertTrue(ok, C.get_errno())
        return [ids[i] for i in range(count.value)], stats

    def bound(self, native, q, block, head=0, bias=0):
        q = np.ascontiguousarray(q, np.float32)
        result = C.c_double()
        self.assertTrue(self.slotlib.native_ssd_slot_log_mass_upper(
            native.slot, block, head, q.ctypes.data, len(q), len(q)**-.5,
            bias, C.byref(result)), C.get_errno())
        return result.value

    def test_more_than_sixteen_pages_bounded_chunks_and_no_allocations(self):
        planner = self.lib.native_ssd_adaptive_create(257, 3)
        self.assertTrue(planner)
        try:
            allocated = self.lib.native_ssd_adaptive_allocated_bytes(planner)
            for _ in range(20):
                self.begin(planner, np.zeros(257), np.zeros(257), 0)
                seen = []
                while True:
                    ids, stats = self.next(planner, -math.inf if not seen else math.log(len(seen)))
                    if stats.finished:
                        self.assertEqual(stats.pages_read, 257)
                        break
                    self.assertLessEqual(len(ids), 3)
                    seen += ids
                    self.assertTrue(self.lib.native_ssd_adaptive_complete(planner))
                self.assertEqual(sorted(seen), list(range(257)))
                self.assertEqual(len(set(seen)), 257)
                self.assertEqual(self.lib.native_ssd_adaptive_allocated_bytes(planner), allocated)
        finally:
            self.lib.native_ssd_adaptive_destroy(planner)

    def test_collective_mass_protection_and_unknown_bounds(self):
        planner = self.lib.native_ssd_adaptive_create(101, 1)
        try:
            # Individually small pages collectively outweigh an epsilon of .001.
            self.begin(planner, np.full(101, -10.), np.zeros(101), .001)
            ids, stats = self.next(planner, 0)
            self.assertFalse(stats.finished)
            self.assertGreater(stats.omitted_mass_upper, .004)
            self.assertTrue(self.lib.native_ssd_adaptive_complete(planner))
            self.begin(planner, [-1000, -1000], [1, 1], .1)
            for wanted in (0, 1):
                ids, stats = self.next(planner, 0)
                self.assertEqual(ids, [wanted])  # Mandatory despite tiny scores.
                self.assertTrue(self.lib.native_ssd_adaptive_complete(planner))
            self.assertTrue(self.next(planner, 0)[1].finished)
            self.begin(planner, [math.inf, -1000], [0, 0], .1)
            self.assertEqual(self.next(planner, 0)[0], [0])
            self.assertTrue(self.lib.native_ssd_adaptive_complete(planner))
            self.assertTrue(self.next(planner, 0)[1].finished)
        finally:
            self.lib.native_ssd_adaptive_destroy(planner)

    def test_errors_capacity_pending_and_monotone_partition(self):
        planner = self.lib.native_ssd_adaptive_create(2, 1)
        try:
            upper = np.zeros(3, np.float64)
            self.assertFalse(self.lib.native_ssd_adaptive_begin(
                planner, upper.ctypes.data, None, 3, .1))
            self.assertEqual(C.get_errno(), errno.ENOSPC)
            self.begin(planner, [0, 0], [0, 0], 0)
            self.next(planner, 0)
            ids, count, stats = C.POINTER(C.c_uint32)(), C.c_uint32(), AdaptiveStats()
            self.assertFalse(self.lib.native_ssd_adaptive_next(
                planner, 0, C.byref(ids), C.byref(count), C.byref(stats)))
            self.assertEqual(C.get_errno(), errno.EBUSY)
            self.assertTrue(self.lib.native_ssd_adaptive_complete(planner))
            self.assertFalse(self.lib.native_ssd_adaptive_next(
                planner, -1, C.byref(ids), C.byref(count), C.byref(stats)))
        finally:
            self.lib.native_ssd_adaptive_destroy(planner)

    def test_native_bounds_dominate_actual_mass_and_bias(self):
        native = Native(self.slotlib, self.temp.name, 64)
        try:
            self.assertEqual(self.slotlib.native_ssd_slot_bounds_allocated_bytes(native.slot), 0)
            self.assertTrue(self.slotlib.native_ssd_slot_bounds_enable(native.slot))
            allocated = self.slotlib.native_ssd_slot_bounds_allocated_bytes(native.slot)
            rng = np.random.default_rng(386)
            kv = rng.normal(size=(2, 8, 61, 128)).astype(np.float16)
            # Includes extreme cancellation and FP16-mean rounding.
            kv[0, :, :8, 0] = -4
            kv[0, :, 0, 0] = 20
            native.append(0, kv[:, :, :3])
            native.append(3, kv[:, :, 3:])
            for dim in (64, 128):
                for _ in range(12):
                    q = rng.normal(size=dim).astype(np.float32)
                    biases = rng.normal(size=61) * 3
                    for head in range(8):
                        for block in range(7):
                            values = kv[0, head, block*8:block*8+8, :dim].astype(np.float64)
                            scores = values @ q.astype(np.float64) / math.sqrt(dim)
                            scores += biases[block*8:block*8+8]
                            actual = float(np.logaddexp.reduce(scores))
                            bound = self.bound(native, q, block, head,
                                               float(biases[block*8:block*8+8].max()) + 1e-12)
                            self.assertGreaterEqual(bound, actual)
                    self.assertEqual(self.bound(native, q, 7), math.inf)
                    self.assertEqual(self.bound(native, q, 0, bias=math.inf), math.inf)
            self.assertEqual(self.slotlib.native_ssd_slot_bounds_allocated_bytes(native.slot), allocated)
            self.assertTrue(self.slotlib.native_ssd_slot_truncate(native.slot, 5))
            self.assertEqual(self.bound(native, np.ones(128), 0), math.inf)
            native.append(5, kv[:, :, 5:16])
            self.assertTrue(math.isfinite(self.bound(native, np.ones(128), 0)))
        finally:
            native.close()

    def test_salient_token_not_lost_and_chunk_payload_parity(self):
        native = Native(self.slotlib, self.temp.name, 32, rows=1, width=1, pages=1)
        planner = self.lib.native_ssd_adaptive_create(4, 1)
        try:
            self.assertTrue(self.slotlib.native_ssd_slot_bounds_enable(native.slot))
            kv = np.zeros((2, 8, 24, 128), np.float16)
            kv[0, :, :8, 0] = -4
            kv[0, :, 0, 0] = 20
            kv[0, :, 8:16, 0] = .5
            native.append(0, kv)
            q = np.zeros(128, np.float32)
            q[0] = 8
            bounds = [self.bound(native, q, b) for b in range(3)]
            self.begin(planner, bounds, [0, 0, 1], 1e-4)  # Protect recent page.
            log_z = -math.inf
            seen = []
            while True:
                ids, stats = self.next(planner, log_z)
                if stats.finished:
                    self.assertLessEqual(stats.omitted_mass_upper, 1e-4)
                    break
                for b in ids:
                    seen.append(b)
                    key = C.c_uint32(b*8)
                    slab = Staged()
                    self.assertTrue(self.slotlib.native_ssd_stage_read_chunk(
                        native.stage, native.slot, C.byref(key), 1, 128, C.byref(slab)))
                    payload = np.ctypeslib.as_array(slab.pages, shape=(2048,)).view(np.float16)
                    np.testing.assert_array_equal(payload.reshape(2, 8, 128), kv[:, 0, b*8:b*8+8])
                    scores = kv[0, 0, b*8:b*8+8, 0].astype(np.float64)*8/math.sqrt(128)
                    # Lower margin: fixture reference only, not a GPU certificate.
                    log_z = float(np.logaddexp(log_z, np.logaddexp.reduce(scores))) - 1e-12
                self.assertTrue(self.lib.native_ssd_adaptive_complete(planner))
            self.assertEqual(seen[0], 2)
            self.assertIn(0, seen)  # Mean-key top-1 missed almost all mass here.
            self.assertNotIn(1, seen)
        finally:
            native.close()
            self.lib.native_ssd_adaptive_destroy(planner)

    def test_nonempty_bounds_enable_rejected_and_chunk_overflow(self):
        native = Native(self.slotlib, self.temp.name, 24, rows=1, width=1, pages=2)
        try:
            native.append(0, np.zeros((2, 8, 24, 128), np.float16))
            self.assertFalse(self.slotlib.native_ssd_slot_bounds_enable(native.slot))
            self.assertEqual(C.get_errno(), errno.EBUSY)
            q = np.ones(128, np.float32)
            self.assertEqual(self.bound(native, q, 0), math.inf)
            keys = (C.c_uint32 * 2)(0, 8)
            result = Staged()
            # Payload slab fits, but explicit-key metadata capacity is one.
            self.assertFalse(self.slotlib.native_ssd_stage_read_chunk(
                native.stage, native.slot, keys, 2, 128, C.byref(result)))
            self.assertEqual(C.get_errno(), errno.ENOSPC)
            self.assertEqual(result.page_count, 0)
        finally:
            native.close()


if __name__ == '__main__':
    unittest.main()
