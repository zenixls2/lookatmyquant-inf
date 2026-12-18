"""Check the native ranked reader against an independent pinned cache simulation."""
import ctypes as C
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import build_mtp_adaptive as build
from test_mtp_packed import Record


class View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('bytes', C.c_size_t)]


class RankedTests(unittest.TestCase):
    def test_config(self):
        self.assertEqual(build.draft_inputs({}, False), {})
        self.assertEqual(build.draft_inputs({}, False, ranked=True),
                         {'mtp_adaptive/warm/ranked.patch': build.digest(build.ADAPTIVE/'warm/ranked.patch')})
        with self.assertRaisesRegex(ValueError, 'prompt expert reuse'):
            build.build(None, None, ranked=True)
        with self.assertRaisesRegex(ValueError, 'prompt expert reuse'):
            build.build(None, None, eight=True, reuse_prompt_experts=True, ranked=True)

    @unittest.skipUnless(os.getenv('Q4_RANKED_BUILD'), 'Requires --ranked-experts export')
    def test_native_evictions(self):
        # Exports define overlapping Objective-C classes. Isolate the new
        # library when the packed or adaptive allocator suite also runs.
        if __name__ != '__main__' and (os.getenv('Q4_PACKED_BUILD') or os.getenv('Q4_ADAPTIVE_BUILD')):
            subprocess.run([sys.executable, '-B', __file__, 'RankedTests.test_native_evictions'], check=True)
            return
        _, bundle = build.check(Path(os.environ['Q4_RANKED_BUILD']))
        lib = C.CDLL(str(bundle/build.packed.LIB))
        create = lib.q4_verify_create
        create.restype = C.c_void_p
        create.argtypes = [C.POINTER(C.c_int), C.c_size_t, C.POINTER(Record),
                           C.c_size_t, C.c_void_p, C.c_size_t, C.c_uint]
        submit, wait = lib.native_qwen4_cold_submit, lib.native_qwen4_cold_wait
        submit.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.c_size_t]
        wait.argtypes = [C.c_void_p, C.POINTER(View), C.c_size_t]
        destroy = lib.native_qwen4_cold_destroy
        destroy.argtypes, destroy.restype = [C.c_void_p], None
        records = (Record*10240)()
        for i, r in enumerate(records):
            r.file, r.offset, r.bytes = i//256, i%256, 1
        with tempfile.TemporaryFile() as f, patch.dict(os.environ):
            f.write(bytes(range(256)))
            f.flush()
            fds = (C.c_int*80)(*([f.fileno()]*80))
            for k in list(os.environ):
                if k.startswith('LAMQ_EXPERT_'):
                    del os.environ[k]
            for capacity in (32, 64):
                if capacity == 64:
                    os.environ['LAMQ_EXPERT_WIDE'] = '1'
                size = 4096*40*capacity
                with mmap.mmap(-1, size) as slab:
                    base = C.addressof(C.c_byte.from_buffer(slab))
                    reader = create(fds, 80, records, len(records), base, size, 4)
                    self.assertTrue(reader)
                    try:
                        self.check_slots(reader, submit, wait, capacity, base)
                    finally:
                        destroy(reader)

    def check_slots(self, reader, submit, wait, capacity, base):
        slots, scores = {}, {}
        for step in range(48):
            keys = [(step*8+j)%113 for j in range(8)]
            if step%3 == 2:
                keys += list(reversed(keys))
            victims = sorted(scores.keys()-set(keys), key=scores.get)
            for key in victims[:max(0, len(scores.keys() | set(keys))-capacity)]:
                del slots[key], scores[key]
            n = len(keys)
            self.assertTrue(submit(reader, (C.c_uint32*n)(*keys), n))
            views = (View*n)()
            self.assertTrue(wait(reader, views, n))
            for i, (key, view) in enumerate(zip(keys, views)):
                self.assertEqual(view.bytes, 1)
                self.assertEqual(C.c_ubyte.from_address(view.data).value, key)
                self.assertEqual(view.data, slots.setdefault(key, view.data))
                self.assertTrue(base <= view.data < base+capacity*4096)
                tick = 32*step+i
                bonus = 0
                if capacity == 64:
                    bonus = 16*(7-i%8)
                    if key in scores:
                        bonus += max(0, min(256, scores[key][0]+128-tick))
                scores[key] = tick+bonus, tick
            self.assertEqual(len(slots), len(set(slots.values())))


if __name__ == '__main__':
    unittest.main()
