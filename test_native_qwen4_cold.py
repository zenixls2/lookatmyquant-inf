"""CPU-only synthetic archive tests: python3 -m unittest test_native_qwen4_cold."""
import ctypes as C
import errno
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class Record(C.Structure):
    _fields_ = [('file', C.c_uint32), ('offset', C.c_uint64), ('bytes', C.c_size_t)]


class View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('bytes', C.c_size_t)]


class Stats(C.Structure):
    _fields_ = [('hits', C.c_uint64), ('misses', C.c_uint64),
                ('read_bytes', C.c_uint64), ('slab_bytes', C.c_size_t),
                ('slot_bytes', C.c_size_t), ('slots', C.c_size_t)]


class ColdReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory()
        src = Path(__file__).resolve().parent
        lib = Path(cls.build.name) / 'reader.dylib'
        subprocess.run(['clang', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-shared', '-fPIC', '-pthread', str(src / 'native_qwen4_cold.c'),
                        '-o', str(lib)], check=True)
        cls.lib = C.CDLL(str(lib), use_errno=True)
        cls.lib.native_qwen4_cold_create.argtypes = [
            C.POINTER(C.c_int), C.c_size_t, C.POINTER(Record), C.c_size_t,
            C.c_size_t, C.c_uint]
        cls.lib.native_qwen4_cold_create.restype = C.c_void_p
        cls.lib.native_qwen4_cold_create_inplace.argtypes = [
            C.POINTER(C.c_int), C.c_size_t, C.POINTER(Record), C.c_size_t,
            C.c_void_p, C.c_size_t, C.c_uint]
        cls.lib.native_qwen4_cold_create_inplace.restype = C.c_void_p
        cls.lib.native_qwen4_cold_destroy.argtypes = [C.c_void_p]
        cls.lib.native_qwen4_cold_destroy.restype = None
        cls.lib.native_qwen4_cold_submit.argtypes = [
            C.c_void_p, C.POINTER(C.c_uint32), C.c_size_t]
        cls.lib.native_qwen4_cold_wait.argtypes = [
            C.c_void_p, C.POINTER(View), C.c_size_t]
        cls.lib.native_qwen4_cold_get_stats.argtypes = [C.c_void_p, C.POINTER(Stats)]

    @classmethod
    def tearDownClass(cls):
        cls.build.cleanup()

    def setUp(self):
        self.file = tempfile.TemporaryFile()
        self.payloads = [bytes((i * 31 + j) % 256 for j in range(8000 - i * 137))
                         for i in range(6)]
        for i, b in enumerate(self.payloads):
            os.pwrite(self.file.fileno(), b, i * 8192 + 17)
        self.records = (Record * 6)(*(Record(0, i * 8192 + 17, len(b))
                                     for i, b in enumerate(self.payloads)))
        self.store = self.create(3 * 8192 + 4095)
        self.assertTrue(self.store)

    def tearDown(self):
        self.lib.native_qwen4_cold_destroy(self.store)
        self.file.close()

    def create(self, budget, workers=4):
        return self.lib.native_qwen4_cold_create(
            (C.c_int * 1)(self.file.fileno()), 1, self.records, 6, budget, workers)

    def submit(self, keys):
        return self.lib.native_qwen4_cold_submit(
            self.store, (C.c_uint32 * len(keys))(*keys), len(keys))

    def wait(self, keys):
        views = (View * len(keys))()
        self.assertEqual(self.lib.native_qwen4_cold_wait(self.store, views, len(keys)), 1)
        for k, v in zip(keys, views):
            self.assertEqual(v.data % 4096, 0)
            self.assertEqual(v.bytes, len(self.payloads[k]))
            self.assertEqual(C.string_at(v.data, v.bytes), self.payloads[k])
        return views

    def stats(self):
        stats = Stats()
        self.assertEqual(self.lib.native_qwen4_cold_get_stats(self.store, C.byref(stats)), 1)
        return stats

    def test_parallel_exact_duplicate_and_hits(self):
        keys = [0, 1, 0, 2]
        self.assertEqual(self.submit(keys), 1)
        views = self.wait(keys)
        self.assertEqual(views[0].data, views[2].data)
        self.assertEqual(self.stats().misses, 3)
        self.assertEqual(self.submit(keys), 1)
        self.wait(keys)
        self.assertEqual(self.stats().read_bytes, sum(map(len, self.payloads[:3])))
        self.assertEqual(self.stats().slab_bytes, 3 * 8192)

    def test_pin_hits_before_miss_evictions(self):
        self.assertEqual(self.submit([0, 1, 2]), 1)
        self.wait([0, 1, 2])
        self.assertEqual(self.submit([3, 0, 2]), 1)
        self.wait([3, 0, 2])
        self.assertEqual(self.stats().misses, 4)

    def test_busy_and_wrong_wait_count(self):
        self.assertEqual(self.submit([0]), 1)
        self.assertEqual(self.submit([1]), 0)
        self.assertEqual(C.get_errno(), errno.EBUSY)
        self.assertEqual(self.lib.native_qwen4_cold_wait(self.store, (View * 2)(), 2), 0)
        self.assertEqual(C.get_errno(), errno.EINVAL)
        self.wait([0])

    def test_oversized_or_invalid_batch_preserves_cache(self):
        self.assertEqual(self.submit([0]), 1)
        self.wait([0])
        for keys, error in [([0, 1, 2, 3], errno.ENOSPC), ([6], errno.EINVAL)]:
            self.assertEqual(self.submit(keys), 0)
            self.assertEqual(C.get_errno(), error)
        self.assertEqual(self.submit([0]), 1)
        self.wait([0])
        self.assertEqual(self.stats().misses, 1)

    def test_short_read_never_published_and_retry(self):
        os.ftruncate(self.file.fileno(), 0)
        self.assertEqual(self.submit([0]), 1)
        views = (View * 1)(View(None, 123))
        self.assertEqual(self.lib.native_qwen4_cold_wait(self.store, views, 1), 0)
        self.assertEqual(C.get_errno(), errno.EIO)
        self.assertEqual(views[0].bytes, 123)
        os.pwrite(self.file.fileno(), self.payloads[0], self.records[0].offset)
        self.assertEqual(self.submit([0]), 1)
        self.wait([0])
        self.assertEqual(self.stats().misses, 2)

    def test_validation(self):
        for budget, workers, error in [(1, 4, errno.ENOSPC), (8192, 0, errno.EINVAL),
                                        (8192, 33, errno.EINVAL)]:
            self.assertFalse(self.create(budget, workers))
            self.assertEqual(C.get_errno(), error)
        for record in (Record(1, 0, 1), Record(0, 0, 0), Record(0, 2**63, 1),
                       Record(0, 2**63 - 1, 2), Record(0, 6 * 8192, 1)):
            self.records[0] = record
            self.assertFalse(self.create(8192))
            self.assertEqual(C.get_errno(), errno.EINVAL)

    def test_submit_malloc_high_water(self):
        # Instrument only the reader's own malloc calls, not libc or pthreads.
        root = Path(__file__).resolve().parent
        path = Path(self.build.name) / 'counted.dylib'
        subprocess.run(['clang', '-std=c11', '-Wall', '-Wextra', '-Werror',
                        '-shared', '-fPIC', '-pthread', '-I', str(root),
                        '-x', 'c', '-', '-o', str(path)], check=True, text=True, input=r'''
#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
static int calls;
static void *counted_malloc(size_t bytes) {
    ++calls;
    return malloc(bytes);
}
#define malloc counted_malloc
#include "native_qwen4_cold.c"
int malloc_calls(void) { return calls; }
''')
        counted = C.CDLL(str(path), use_errno=True)
        for name in ('create', 'destroy', 'submit', 'wait'):
            symbol = 'native_qwen4_cold_' + name
            fn = getattr(counted, symbol)
            fn.argtypes = getattr(self.lib, symbol).argtypes
            fn.restype = getattr(self.lib, symbol).restype
        store = counted.native_qwen4_cold_create(
            (C.c_int * 1)(self.file.fileno()), 1, self.records, 6, 8192, 1)
        self.assertTrue(store)
        try:
            baseline = counted.malloc_calls()
            self.assertGreater(baseline, 0)
            for count, extra in [(1, 0), (4, 1), (4, 1), (2, 1), (5, 2)]:
                keys = (C.c_uint32 * count)()
                views = (View * count)()
                self.assertTrue(counted.native_qwen4_cold_submit(store, keys, count))
                self.assertTrue(counted.native_qwen4_cold_wait(store, views, count))
                self.assertEqual(counted.malloc_calls(), baseline + extra)
        finally:
            counted.native_qwen4_cold_destroy(store)

    def test_destroy_inflight(self):
        self.assertEqual(self.submit([0, 1, 2]), 1)
        self.lib.native_qwen4_cold_destroy(self.store)
        self.store = None

    def test_external_storage_ownership(self):
        allocation = C.create_string_buffer(3 * 8192 + 4095)
        base = (C.addressof(allocation) + 4095) & ~4095
        fds = (C.c_int * 1)(self.file.fileno())
        self.assertFalse(self.lib.native_qwen4_cold_create_inplace(
            fds, 1, self.records, 6, base + 1, 3 * 8192, 4))
        self.assertEqual(C.get_errno(), errno.EINVAL)
        store = self.lib.native_qwen4_cold_create_inplace(
            fds, 1, self.records, 6, base, 3 * 8192, 4)
        self.assertTrue(store)
        try:
            self.assertEqual(self.lib.native_qwen4_cold_submit(
                store, (C.c_uint32 * 1)(0), 1), 1)
            views = (View * 1)()
            self.assertEqual(self.lib.native_qwen4_cold_wait(store, views, 1), 1)
            self.assertGreaterEqual(views[0].data, base)
            self.assertLess(views[0].data, base + 3 * 8192)
            self.assertEqual(C.string_at(views[0].data, views[0].bytes), self.payloads[0])
        finally:
            self.lib.native_qwen4_cold_destroy(store)
        # Caller still owns and can write its allocation after store destruction.
        C.memset(base, 0x5a, 3 * 8192)
        self.assertEqual(C.string_at(base, 4), b'ZZZZ')


if __name__ == '__main__':
    unittest.main()
