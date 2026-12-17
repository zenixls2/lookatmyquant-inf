"""CPU-only synthetic route planning; no reader or model linkage."""
import ctypes as C
import errno
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

from tests import ROOT


HOT = 2**32 - 1


class Job(C.Structure):
    _fields_ = [('view', C.c_uint8), ('scatter', C.c_uint8)]


class Plan(C.Structure):
    _fields_ = [('keys', C.c_uint32 * 32), ('jobs', Job * 32),
                ('job_offset', C.c_uint8 * 33), ('unique', C.c_uint8),
                ('batches', C.c_uint8), ('width', C.c_uint8)]


class RoutesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        lib = Path(build.name) / 'routes.dylib'
        src = ROOT / 'native_qwen4_routes.c'
        subprocess.run(['clang', '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2',
                        '-shared', '-fPIC', str(src), '-o', str(lib)], check=True)
        cls.plan = C.CDLL(str(lib), use_errno=True).native_qwen4_plan_routes
        cls.plan.argtypes = [C.POINTER(C.c_uint32), C.c_size_t, C.c_size_t,
                             C.c_size_t, C.c_size_t, C.POINTER(Plan)]

    def round_trip(self, keys, slots=8):
        data = (C.c_uint32 * len(keys))(*keys)
        p = Plan()
        self.assertEqual(self.plan(data, len(keys), len(keys)//8, HOT, slots, p), 1)
        unique = list(dict.fromkeys(k for k in keys if k != HOT))
        self.assertEqual(p.keys[:p.unique], unique)
        self.assertEqual(p.width, min(8, slots))
        self.assertEqual(p.batches, (len(unique)+p.width-1)//p.width)
        self.assertEqual(p.job_offset[0], 0)
        self.assertEqual(p.job_offset[p.batches], len(keys)-keys.count(HOT))
        outputs = [None] * len(keys)
        for b in range(p.batches):
            views = unique[b*p.width:(b+1)*p.width]
            jobs = p.jobs[p.job_offset[b]:p.job_offset[b+1]]
            self.assertEqual([j.scatter for j in jobs],
                             [i for i, key in enumerate(keys) if key in views])
            for job in jobs:
                # Tag synthetic outputs by activation row, not just weight key.
                outputs[job.scatter] = (job.scatter//8, views[job.view])
        self.assertEqual(outputs, [None if k == HOT else (i//8, k) for i, k in enumerate(keys)])
        self.assertEqual(list(data), keys)

    def test_extremes_and_cross_batch_repeats(self):
        self.round_trip([HOT]*8)
        self.round_trip([HOT-1]*32)
        self.round_trip(list(range(32)))
        self.round_trip(list(range(32)), 1)
        self.round_trip(list(range(8)) + [8, 0, HOT, 8, 1, 2, 0, 9])

    def test_randomized(self):
        rng = random.Random(491)
        for rows in range(1, 5):
            for _ in range(200):
                pool = rng.randint(1, 64)
                keys = [HOT if rng.randrange(4) == 0 else rng.randrange(pool)
                        for _ in range(rows*8)]
                self.round_trip(keys, rng.randint(1, 16))

    def test_bounds_atomic_failure(self):
        keys = (C.c_uint32 * 32)(*range(32))
        p = Plan()
        C.memset(C.byref(p), 0xa5, C.sizeof(p))
        original = bytes(p)
        for args in ((None, 8, 1, 8, 8, p), (keys, 8, 1, 8, 8, None),
                     (keys, 0, 0, 8, 8, p), (keys, 40, 5, 40, 8, p),
                     (keys, 7, 1, 8, 8, p), (keys, 9, 1, 9, 8, p),
                     (keys, 32, 4, 31, 8, p), (keys, 8, 1, HOT+1, 8, p),
                     (keys, 8, 1, 8, 0, p)):
            C.set_errno(0)
            self.assertEqual(self.plan(*args), 0)
            self.assertEqual(C.get_errno(), errno.EINVAL)
            self.assertEqual(bytes(p), original)
