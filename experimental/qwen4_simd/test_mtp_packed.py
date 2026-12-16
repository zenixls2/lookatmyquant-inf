"""CPU tests. Set Q4_PACKED_BUILD to exercise the compiled C allocator plan."""
import ctypes as C
import errno
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import build_mtp_packed as build
from check_mtp_packed import traffic, verify_prepared


class TrafficTests(unittest.TestCase):
    def test_shared_rotations(self):
        # Generate the real verification shaders without a tokenizer or GPU.
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            build.build_mtp.sources(src, '// unused token table\n')
            build.build_mtp.apply(src, build.warm.PATCH)
            build.warm.add_joint(src, build.inventory(src))
            for patch in (build.PATCH, build.PREPARE):
                build.build_mtp.apply(src, patch)
            for name in ('rotate', 'hc_project'):
                shader = src / f'qwen4_{name}.metal'
                self.assertIn('lamq_hadamard(', shader.read_text())
                subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                                '-Werror', '-c', shader, '-o', src / f'{name}.air'], check=True)
                subprocess.run(['clang', '-fobjc-arc', '-fsyntax-only',
                                src / f'native_qwen4_{name}.m'], check=True)

    def test_prepared_commands(self):
        self.assertEqual(set(build.inputs(True)) - set(build.inputs()), {build.PREPARE})
        normal = ['q4joint 64 4 3 0', 'q4joint 67 4 1 1']
        markers = ['q4record_next 64 37', 'q4record_next 67 37']
        verify_prepared(normal, False)
        verify_prepared(normal + markers, True)
        for extra in ([], markers[:1], markers[::-1], markers * 2,
                      [markers[0], 'q4record_next 67 36']):
            with self.assertRaises(ValueError):
                verify_prepared(normal + extra, True)
        with self.assertRaises(ValueError):
            verify_prepared(normal + markers, False)

    def test_build_delta(self):
        build.require_delta({'lib': 1}, {'lib': 2}, {'lib'})
        for after in ({'lib': 1}, {'lib': 2, 'shader': 1}, {}):
            with self.assertRaises(ValueError):
                build.require_delta({'lib': 1}, after, {'lib'})

    def test_accounting(self):
        lines = ['q4banks slots=28 slab=1264320512',
                 'q4parts 64 0 3 8 1024 0',
                 'qwen4_layer_cache slots=1120 stride=1318912 hits=16 misses=8 bytes=1024']
        self.assertEqual(traffic(lines, True)[1:], (8, 1024))
        for before, after in [('1120', '960'), ('hits=16', 'hits=17'),
                              ('bytes=1024', 'bytes=999'), ('slots=28', 'slots=24')]:
            with self.assertRaises(ValueError):
                traffic([s.replace(before, after) for s in lines], True)
        with self.assertRaises(ValueError):
            traffic(lines, False)


class Record(C.Structure):
    _fields_ = [('file', C.c_uint32), ('offset', C.c_uint64), ('bytes', C.c_size_t),
                ('part_offset', C.c_uint64 * 7), ('part_bytes', C.c_size_t * 7)]


@unittest.skipUnless(os.getenv('Q4_PACKED_BUILD'), 'Requires a packed joint build')
class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ['Q4_PACKED_BUILD'])
        _, bundle = build.check(root, joint=True)
        cls.lib = C.CDLL(str(bundle/build.LIB), use_errno=True)
        for name in ('q4_verify_plan', 'native_qwen4_bank_plan'):
            fn = getattr(cls.lib, name)
            fn.argtypes = [C.POINTER(Record), C.c_size_t, C.c_size_t, C.POINTER(C.c_size_t)]
            fn.restype = C.c_int

    def setUp(self):
        self.records = (Record * 10240)()
        self.banks = (C.c_size_t * 41)()
        for i, r in enumerate(self.records):
            r.file = i % 80
            r.bytes = 4096 + int(i == 40)

    def test_largest_record_and_prompt_bank(self):
        for fn, slots in [(self.lib.q4_verify_plan, 28), (self.lib.native_qwen4_bank_plan, 9)]:
            self.assertEqual(fn(self.records, len(self.records), 80, self.banks), 1)
            self.assertEqual(list(self.banks), [0]+[i*4096*slots for i in range(2,42)])

    def test_reject_invalid_and_over_budget_atomically(self):
        for i in range(40):
            self.records[i].bytes = 1318912
        for file, error in [(0, errno.ENOSPC), (80, errno.EINVAL), (1, errno.EINVAL)]:
            self.records[0].file = file
            self.banks[40] = 99
            self.assertEqual(self.lib.q4_verify_plan(self.records, 10240, 80, self.banks), 0)
            self.assertEqual(C.get_errno(), error)
            self.assertEqual(list(self.banks), [0]*40+[99])


if __name__ == '__main__':
    unittest.main()
