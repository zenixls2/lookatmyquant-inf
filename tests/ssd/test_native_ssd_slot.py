"""CPU-only native slot parity and optional comparative staging benchmark."""
import argparse
import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

import numpy as np

from tests import ROOT
from ssd_sparse_kv import SSDSlot, PAGE_BYTES
from tests.ssd.test_native_ssd_attention_metal_gpu import stage as reference_stage
from tests.ssd.test_native_ssd_attention_metal import Config

END = 2**32 - 1


class Visibility(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in ('historical_end', 'local_start', 'visible_end')]


class Staged(C.Structure):
    _fields_ = [('page_count', C.c_uint32), ('selection_width', C.c_uint32),
                ('pages', C.POINTER(C.c_uint16)), ('descriptors', C.POINTER(C.c_uint32)),
                ('selection', C.POINTER(C.c_uint32))]


class Stats(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in ('read_bytes', 'write_bytes', 'page_hits')] + [
        (name, C.c_uint32) for name in ('length', 'index_bytes', 'hot_bytes')] + [
        ('file_bytes', C.c_uint64), ('nocache', C.c_int)]

class AppendSource(C.Structure):
    _fields_ = [('slot', C.c_void_p), ('keys', C.c_void_p), ('values', C.c_void_p),
                ('dim', C.c_uint32), ('ring_capacity', C.c_uint32),
                ('ring_start', C.c_uint32)]

class SinkRetention(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in ('length', 'page_count', 'selection_width')]


def build(directory):
    path = Path(directory) / 'slot.dylib'
    bridge = Path(directory) / 'validate.c'
    bridge.write_text(
        '#include "native_ssd_attention_metal.h"\n'
        'int validate(native_ssd_attention_config c, const native_ssd_page *p,'
        ' const uint32_t *s) { return native_ssd_attention_validate(c, p, s); }\n')
    subprocess.run(['clang', '-shared', '-O3', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT), str(ROOT / 'native_ssd_slot.c'), str(bridge),
                    '-o', str(path)], check=True)
    lib = C.CDLL(str(path), use_errno=True)
    ptr, u32 = C.c_void_p, C.c_uint32
    signatures = {
        'slot_create': (ptr, [C.c_char_p, u32, u32, C.c_int]),
        'slot_destroy': (None, [ptr]),
        'slot_append': (C.c_int, [ptr, u32, u32, ptr]),
        'slot_truncate': (C.c_int, [ptr, u32]),
        'slot_commit_path': (C.c_int, [ptr, u32, u32, ptr, u32, ptr, C.c_size_t]),
        'slot_stats': (C.c_int, [ptr, C.POINTER(Stats)]),
        'slot_group_append': (C.c_int, [C.POINTER(AppendSource), C.c_size_t, u32, u32]),
        'stage_create': (ptr, [u32, u32, u32]),
        'stage_destroy': (None, [ptr]),
        'stage_set_read_workers': (C.c_int, [ptr, u32]),
        'stage_run': (C.c_int, [ptr, ptr, ptr, u32, u32, u32, C.POINTER(Visibility),
                              u32, u32, C.POINTER(Staged)]),
        'stage_prefetch': (C.c_int, [ptr, ptr, u32, u32, u32, C.POINTER(Visibility),
                                   u32, u32, C.POINTER(Staged)]),
        'stage_sink': (C.c_int, [ptr, ptr, u32, u32, u32, u32, C.POINTER(Staged)]),
        'stage_sink_retained': (C.c_int, [ptr, ptr, u32, u32, u32, u32,
                                C.POINTER(SinkRetention), ptr, ptr, ptr, C.POINTER(Staged)]),
    }
    for name, (restype, argtypes) in signatures.items():
        fn = getattr(lib, 'native_ssd_' + name)
        fn.restype, fn.argtypes = restype, argtypes
    lib.validate.argtypes = [Config, ptr, ptr]
    lib.validate.restype = C.c_int
    return lib


class Native:
    def __init__(self, lib, directory, capacity, hot=0, nocache=False, rows=120, width=128, pages=2048):
        self.lib = lib
        self.slot = lib.native_ssd_slot_create(str(directory).encode(), capacity, hot, nocache)
        if not self.slot:
            raise OSError(C.get_errno(), 'slot create')
        self.stage = lib.native_ssd_stage_create(rows, width, pages)
        if not self.stage:
            lib.native_ssd_slot_destroy(self.slot)
            raise OSError(C.get_errno(), 'stage create')

    def close(self):
        self.lib.native_ssd_stage_destroy(self.stage)
        self.lib.native_ssd_slot_destroy(self.slot)

    def append(self, start, kv):
        kv = np.ascontiguousarray(kv, dtype=np.float16)
        assert self.lib.native_ssd_slot_append(self.slot, start, kv.shape[2], kv.ctypes.data)

    def stats(self):
        result = Stats()
        assert self.lib.native_ssd_slot_stats(self.slot, C.byref(result))
        return result

    def run(self, q, vis, sink, budget):
        q = np.ascontiguousarray(q, dtype=np.float32)
        result = Staged()
        visibility = (Visibility * len(vis))(*(Visibility(*v) for v in vis))
        if not self.lib.native_ssd_stage_run(self.stage, self.slot, q.ctypes.data, *q.shape,
                                             visibility, sink, END if budget is None else budget,
                                             C.byref(result)):
            raise OSError(C.get_errno(), 'stage run')
        config = Config(q.shape[0], q.shape[1], 8, q.shape[2], result.page_count,
                        result.selection_width, 0, 0, 0, 0, q.shape[2]**-.5)
        assert self.lib.validate(config, result.descriptors, result.selection)
        pages = np.ctypeslib.as_array(result.pages, shape=(result.page_count * 16 * q.shape[-1],))
        pages = pages.view(np.float16).reshape(-1, 2, 8, q.shape[-1])
        descriptors = np.ctypeslib.as_array(result.descriptors, shape=(result.page_count * 3,)).reshape(-1, 3)
        selection = np.ctypeslib.as_array(result.selection, shape=(q.shape[0]*q.shape[1]*result.selection_width,))
        return pages, descriptors, selection.reshape(*q.shape[:2], result.selection_width)


def verify(native, ref, kv, q, vis, sink, budget):
    pages, desc, selection = native.run(q, vis, sink, budget)
    seen = set()
    for t in range(q.shape[0]):
        for h in range(q.shape[1]):
            kh = h // (q.shape[1] // 8)
            query = np.pad(q[t, h], (0, 128-q.shape[-1]))
            historical, local, visible = vis[t]
            wanted = list(ref.select(query, kh, historical, local, sink, budget, visible))
            ids = selection[t, h][selection[t, h] != END]
            np.testing.assert_array_equal(desc[ids, 0] // 8, wanted)
            assert np.all(desc[ids, 2] == kh)
            seen.update(map(int, ids))
    assert seen == set(range(len(desc)))
    assert len({(int(p), int(h)) for p, _, h in desc}) == len(desc)
    for i, (p, count, h) in enumerate(desc):
        np.testing.assert_array_equal(pages[i, :, :count], kv[:, h, p:p+count, :q.shape[-1]])
        assert np.isnan(pages[i, :, count:]).all()
    return pages, desc, selection


class SlotTest(unittest.TestCase):
    def test_resident_recent_exact_partition_and_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            lib = build(directory)
            # Use the production partition helper, including page rounding.
            wrapper = Path(directory) / 'partition.c'
            wrapper.write_text('#include "native_ssd_slot.h"\n'
                               'uint32_t start(uint32_t b,uint32_t s,uint32_t r) '
                               '{return native_ssd_recent_start(b,s,r);}\n')
            dylib = Path(directory) / 'partition.dylib'
            subprocess.run(['clang', '-shared', '-I', str(ROOT), str(wrapper),
                            '-o', str(dylib)], check=True)
            start = C.CDLL(str(dylib)).start
            start.argtypes = [C.c_uint32]*3
            start.restype = C.c_uint32
            rng = np.random.default_rng(211)
            for sink, recent in ((11, 3), (0, 0), (11, 0), (0, 3)):
                for retain in (False, True):
                    with self.subTest(sink=sink, recent=recent, retain=retain):
                        self._check_resident_partition(lib, directory, start, rng, sink, recent, retain)

    def _check_resident_partition(self, lib, directory, start, rng, sink, recent, retain):
        baseline = Native(lib, directory, 256)
        resident = Native(lib, directory, 256, rows=8*24)
        width = 8
        capacity = recent*8+7+width
        ring = np.full((2, 8, capacity, 128), np.nan, np.float16)
        committed = np.empty((2, 8, 0, 128), np.float16)
        retention = SinkRetention()
        pages = np.empty((16, 2, 8, 128), np.float16)
        descriptors = np.empty((16, 3), np.uint32)
        selection = np.empty((8, 24, 2), np.uint32)
        try:
            for accepted in [1, 7, 0, 4, 8, 2, 0, 8]*5:
                base = committed.shape[2]
                begin = start(base, sink, recent)

                # Compare the exact chronological selected sets before every command.
                reference, staged = Staged(), Staged()
                vis = Visibility(base, base, base)
                assert lib.native_ssd_stage_prefetch(baseline.stage, baseline.slot,
                    1, 24, 128, C.byref(vis), sink, recent, C.byref(reference))
                if retain:
                    before = resident.stats().read_bytes
                    cached = retention.selection_width and retention.length == min(base, (sink+7)//8*8)
                    rows = max(1, accepted)
                    assert lib.native_ssd_stage_sink_retained(resident.stage, resident.slot,
                        rows, 24, 128, sink, C.byref(retention), pages.ctypes.data,
                        descriptors.ctypes.data, selection.ctypes.data, C.byref(staged))
                    if cached:
                        self.assertEqual(resident.stats().read_bytes, before)
                    selected_rows = np.ctypeslib.as_array(staged.selection,
                        shape=(rows*24*staged.selection_width,)).reshape(rows, -1)
                    for row in selected_rows:
                        np.testing.assert_array_equal(row, selected_rows[0])
                else:
                    assert lib.native_ssd_stage_sink(resident.stage, resident.slot,
                        1, 24, 128, sink, C.byref(staged))

                def selected(result, head):
                    descriptors = np.ctypeslib.as_array(result.descriptors,
                        shape=(result.page_count*3,)).reshape(-1, 3)
                    pages = np.ctypeslib.as_array(result.pages,
                        shape=(result.page_count*16*128,)).view(np.float16).reshape(-1, 2, 8, 128)
                    indices = np.ctypeslib.as_array(result.selection,
                        shape=(24*result.selection_width,)).reshape(24, -1)[head*3]
                    positions, payload = [], []
                    for i in indices[indices != END]:
                        position, count, _ = descriptors[i]
                        positions.extend(range(position, position+count))
                        payload.append(pages[i, :, :count])
                    return positions, np.concatenate(payload, axis=1) if payload else committed[:, head, :0]

                # GPU writes can fill the entire transaction even when acceptance is
                # zero. The old selected suffix must survive all these speculative writes.
                tail = rng.normal(size=(2, 8, width, 128)).astype(np.float16)
                ring[:, :, (base+np.arange(width))%capacity] = tail
                for head in range(8):
                    expected_positions, expected = selected(reference, head)
                    positions, prefix = selected(staged, head)
                    positions.extend(range(begin, base))
                    suffix = ring[:, head, np.arange(begin, base)%capacity]
                    self.assertEqual(positions, expected_positions)
                    np.testing.assert_array_equal(np.concatenate([prefix, suffix], axis=1), expected)
                    # A later recurrent visit observes earlier staged writers,
                    # even when those writers wrap the resident ring.
                    first = 3
                    visible_ring = ring[:, head, np.arange(begin, base+first)%capacity]
                    np.testing.assert_array_equal(visible_ring,
                        np.concatenate([suffix, tail[:, head, :first]], axis=1))
                self.assertLessEqual(base-begin+width, capacity)

                if accepted:
                    source = AppendSource(resident.slot, ring[0].ctypes.data,
                                          ring[1].ctypes.data, 128, capacity, base%capacity)
                    assert lib.native_ssd_slot_group_append(C.byref(source), 1, base, accepted)
                    baseline.append(base, tail[:, :, :accepted])
                    committed = np.concatenate([committed, tail[:, :, :accepted]], axis=2)
            if recent:
                self.assertLess(resident.stats().read_bytes, baseline.stats().read_bytes//2)
        finally:
            baseline.close()
            resident.close()

    def test_boundary_prefetch_and_ring_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            lib = build(directory)
            slots = [Native(lib, directory, 128, rows=48, width=4, pages=32)
                     for _ in range(2)]
            try:
                rng = np.random.default_rng(42)
                kv = rng.standard_normal((2, 8, 37, 64)).astype(np.float16)
                # Wrap across the physical ring end, commit only 37 of 40 rows.
                ring = np.full((2, 8, 40, 64), np.nan, dtype=np.float16)
                ring[:, :, (np.arange(37) + 35) % 40] = kv
                sources = (AppendSource * 2)(*[
                    AppendSource(n.slot, ring[0].ctypes.data, ring[1].ctypes.data,
                                 64, 40, 35) for n in slots])
                self.assertFalse(lib.native_ssd_slot_group_append(sources, 2, 1, 37))
                self.assertTrue(all(n.stats().length == 0 for n in slots))
                self.assertTrue(lib.native_ssd_slot_group_append(sources, 2, 0, 37))
                for n in slots:
                    self.assertEqual(n.stats().length, 37)
                    result = Staged()
                    visibility = (Visibility * 2)(Visibility(37, 32, 37),
                                                  Visibility(37, 36, 37))
                    self.assertTrue(lib.native_ssd_stage_prefetch(
                        n.stage, n.slot, 2, 24, 64, visibility, 8, 1, C.byref(result)))
                    self.assertEqual(result.page_count, 24)
                    desc = np.ctypeslib.as_array(result.descriptors,
                                                 shape=(24 * 3,)).reshape(-1, 3)
                    pages = np.ctypeslib.as_array(result.pages,
                                                 shape=(24 * 16 * 64,))
                    pages = pages.view(np.float16).reshape(24, 2, 8, 64)
                    self.assertEqual(set(desc[:, 0]), {0, 24, 32})
                    for page, (position, count, head) in zip(pages, desc):
                        np.testing.assert_array_equal(
                            page[:, :count], kv[:, head, position:position+count])
                        self.assertTrue(np.isnan(page[:, count:]).all())
                    # The stage must not read into an unarchived GPU tail.
                    visibility[0] = Visibility(37, 32, 38)
                    before = n.stats().read_bytes
                    self.assertFalse(lib.native_ssd_stage_prefetch(
                        n.stage, n.slot, 2, 24, 64, visibility, 8, 1, C.byref(result)))
                    self.assertEqual(n.stats().read_bytes, before)
            finally:
                for n in slots:
                    n.close()

    def test_retained_sink_slot_ownership_and_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            lib = build(directory)
            slots = [Native(lib, directory, 64, rows=8*24) for _ in range(2)]
            caches = [(SinkRetention(), np.empty((8, 2, 8, 64), np.float16),
                       np.empty((8, 3), np.uint32), np.empty((8, 24), np.uint32))
                      for _ in slots]
            try:
                def prepare(index, value, rows):
                    slot = slots[index]
                    state, pages, desc, selection = caches[index]
                    result = Staged()
                    # Deliberately share the CPU staging scratch between slots.
                    assert lib.native_ssd_stage_sink_retained(slots[0].stage, slot.slot,
                        rows, 24, 64, 5, C.byref(state), pages.ctypes.data,
                        desc.ctypes.data, selection.ctypes.data, C.byref(result))
                    self.assertEqual(result.page_count, 8)
                    self.assertTrue(np.all(pages == value))

                for i, slot in enumerate(slots):
                    slot.append(0, np.full((2, 8, 8, 128), i+1, np.float16))
                    prepare(i, i+1, 1)
                for i, slot in enumerate(slots):
                    before = slot.stats().read_bytes
                    prepare(i, i+1, 8)
                    self.assertEqual(slot.stats().read_bytes, before)
                # Reset invalidates the snapshot even if the new committed
                # length is identical when the next command prepares.
                assert lib.native_ssd_slot_truncate(slots[0].slot, 0)
                C.memset(C.byref(caches[0][0]), 0, C.sizeof(SinkRetention))
                slots[0].append(0, np.full((2, 8, 8, 128), 9, np.float16))
                prepare(0, 9, 2)
                before = slots[1].stats().read_bytes
                prepare(1, 2, 3)
                self.assertEqual(slots[1].stats().read_bytes, before)
            finally:
                for slot in slots:
                    slot.close()

    def test_commit_path(self):
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as directory:
            lib = build(directory)
            native = Native(lib, directory, 64, hot=8)
            ref = SSDSlot(directory, hot_pages=8)
            try:
                kv = rng.normal(size=(2, 8, 29, 128)).astype(np.float16)
                native.append(0, kv)
                ref.append(0, kv)
                path = np.array([0, 8, 3, 11], np.uint32)
                scratch = np.empty((2, 8, len(path), 128), np.float16)
                self.assertFalse(lib.native_ssd_slot_commit_path(
                    native.slot, 17, 12, path.ctypes.data, len(path),
                    scratch.ctypes.data, scratch.size-1))
                self.assertEqual(native.stats().length, 29)
                self.assertTrue(lib.native_ssd_slot_commit_path(
                    native.slot, 17, 12, path.ctypes.data, len(path),
                    scratch.ctypes.data, scratch.size))
                ref.commit_path(17, path.tolist(), 12)
                accepted = np.concatenate((kv[:, :, :17], kv[:, :, 17+path]), axis=2)
                q = rng.normal(size=(1, 24, 128)).astype(np.float32)
                verify(native, ref, accepted, q, [(21, 16, 21)], 0, None)
                verify(native, ref, accepted, q, [(21, 16, 21)], 0, 1)
                prefix = np.array([0, 1], np.uint32)
                self.assertTrue(lib.native_ssd_slot_commit_path(
                    native.slot, 17, 4, prefix.ctypes.data, len(prefix), None, 0))
                ref.commit_path(17, prefix.tolist(), 4)
                verify(native, ref, accepted[:, :, :19], q, [(19, 16, 19)], 0, None)
            finally:
                native.close()
                ref.close()

    def test_parity(self):
        rng = np.random.default_rng(43)
        with tempfile.TemporaryDirectory() as directory:
            lib = build(directory)
            for hot in (0, 16):
                native = Native(lib, directory, 260, hot)
                ref = SSDSlot(directory, hot_pages=hot)
                try:
                    kv = rng.normal(size=(2, 8, 253, 128)).astype(np.float16)
                    for start, stop in ((0, 3), (3, 17), (17, 253), (101, 107), (107, 253)):
                        ref.append(start, kv[:, :, start:stop])
                        native.append(start, kv[:, :, start:stop])
                    # Tail after rollback: no rejected positions enter the descriptors.
                    ref.truncate(249)
                    self.assertTrue(lib.native_ssd_slot_truncate(native.slot, 249))
                    for dim in (64, 128):
                        q = rng.normal(size=(5, 24, dim)).astype(np.float32)
                        q[0] = 0  # stable ties, earliest cold blocks
                        vis = [(245+t, 220+t, 245+t) for t in range(5)]
                        for sink in (0, 13, 400):
                            for budget in (0, 1, 5, 30, None):
                                verify(native, ref, kv[:, :, :249], q, vis, sink, budget)
                    stats = native.stats()
                    self.assertEqual(stats.length, 249)
                    self.assertEqual(stats.index_bytes, ref.summary()['index_bytes'])
                    self.assertEqual(stats.file_bytes, ref.summary()['file_bytes'])
                    self.assertEqual(stats.write_bytes, ref.write_bytes)
                finally:
                    native.close()
                    ref.close()

    def test_parallel_reads(self):
        rng = np.random.default_rng(52)
        with tempfile.TemporaryDirectory() as directory:
            lib = build(directory)
            for hot in (0, 8):
                native = Native(lib, directory, 260, hot)
                try:
                    native.append(0, rng.normal(size=(2, 8, 253, 128)).astype(np.float16))
                    self.assertFalse(lib.native_ssd_stage_set_read_workers(native.stage, 0))
                    self.assertFalse(lib.native_ssd_stage_set_read_workers(native.stage, 33))
                    for dim in (64, 128):
                        q = rng.normal(size=(3, 24, dim)).astype(np.float32)
                        vis = [(251+t, 240, 251+t) for t in range(3)]
                        self.assertTrue(lib.native_ssd_stage_set_read_workers(native.stage, 1))
                        expected = tuple(x.copy() for x in native.run(q, vis, 8, 5))
                        for workers in (2, 8, 32):
                            self.assertTrue(lib.native_ssd_stage_set_read_workers(native.stage, workers))
                            before = native.stats().read_bytes
                            actual = native.run(q, vis, 8, 5)
                            for a, b in zip(actual, expected):
                                np.testing.assert_array_equal(a, b)
                            if not hot:
                                self.assertEqual(native.stats().read_bytes-before, len(actual[0])*PAGE_BYTES)
                finally:
                    native.close()

    def test_capacity_and_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            native = Native(build(directory), directory, 32, width=1, pages=1)
            try:
                q = np.zeros((1, 24, 128), np.float32)
                pages, desc, selection = native.run(q, [(0, 0, 0)], 0, 0)
                self.assertEqual(len(pages), 0)
                self.assertTrue(np.all(selection == END))
                native.append(0, np.zeros((2, 8, 9, 128), np.float16))
                with self.assertRaises(OSError):
                    native.run(q, [(9, 9, 9)], 0, None)
                self.assertEqual(native.stats().read_bytes, 0)
                with self.assertRaises(OSError):
                    native.run(q, [(8, 8, 8)], 8, 0)
                self.assertEqual(native.stats().read_bytes, 0)
            finally:
                native.close()


def benchmark(repeats):
    rng = np.random.default_rng(549)
    with tempfile.TemporaryDirectory() as directory:
        lib = build(directory)
        for length in (1029, 8197):
            kv = rng.normal(size=(2, 8, length, 128)).astype(np.float16)
            q = rng.normal(size=(5, 24, 128)).astype(np.float32)
            position = length - len(q)
            vis = [(position+t, position+t-8, length) for t in range(len(q))]
            for nocache in (False, True):
                ref = SSDSlot(directory, hot_pages=0, nocache=nocache)
                native = Native(lib, directory, length, nocache=nocache, width=32, pages=120*32)
                try:
                    ref.append(0, kv)
                    native.append(0, kv)
                    for budget in (0, 8, 16):
                        times = [[], []]
                        for _ in range(repeats+1):
                            start = time.perf_counter()
                            _, p1, d1, s1, _, read = reference_stage(ref, q, position, budget)
                            times[0].append((time.perf_counter()-start)*1000)
                            before = native.stats().read_bytes
                            start = time.perf_counter()
                            p2, d2, s2 = native.run(q, vis, 8, budget)
                            times[1].append((time.perf_counter()-start)*1000)
                            assert native.stats().read_bytes-before == read == len(p2)*PAGE_BYTES
                            np.testing.assert_array_equal(d1, d2)
                            np.testing.assert_array_equal(s1, s2)
                            np.testing.assert_array_equal(p1, p2)
                        print(f'length={length} nocache={nocache} budget={budget} pages={len(p2)} '
                              f'bytes={read} python_ms={np.median(times[0][1:]):.3f} '
                              f'native_ms={np.median(times[1][1:]):.3f}', flush=True)
                finally:
                    native.close()
                    ref.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', type=int)
    args = parser.parse_args()
    if args.benchmark:
        benchmark(args.benchmark)
    else:
        unittest.main(argv=[__file__])
