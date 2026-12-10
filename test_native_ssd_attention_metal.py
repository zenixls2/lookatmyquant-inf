"""Offline ABI, metadata, shader compilation and mathematical fixtures (no GPU)."""
import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).parent
END = 2**32 - 1


class Config(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in (
        'tokens heads kv_heads dim pages selection_width position0 window rel_extent rel_dim'.split()
    )] + [('scale', C.c_float)]


class Page(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in ('position', 'count', 'kv_head')]


class TailConfig(C.Structure):
    _fields_ = [('history', Config), ('align_rows', C.c_uint32)]

class RingConfig(C.Structure):
    _fields_ = [('tail', TailConfig), ('ring_capacity', C.c_uint32), ('ring_count', C.c_uint32),
                ('ring_start', C.c_uint32)]


class NativeSSDAttentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        wrapper = tmp/'wrapper.c'
        wrapper.write_text('''#include "native_ssd_attention_metal.h"
_Static_assert(sizeof(native_ssd_attention_config)==44,"config ABI");
_Static_assert(sizeof(native_ssd_page)==12,"page ABI");
_Static_assert(sizeof(native_ssd_attention_tail_config)==48,"tail config ABI");
_Static_assert(sizeof(native_ssd_attention_ring_config)==60,"ring config ABI");
int sizes(native_ssd_attention_config *c,size_t *b) {return native_ssd_attention_sizes(c,b);}
int validate(native_ssd_attention_config c,const native_ssd_page *p,const uint32_t *s) {
    return native_ssd_attention_validate(c,p,s);
}
int tail_sizes(native_ssd_attention_tail_config *c,size_t *b) {
    return native_ssd_attention_tail_sizes(c,b);
}
int tail_validate(native_ssd_attention_tail_config c,const native_ssd_page *p,const uint32_t *s) {
    return native_ssd_attention_tail_validate(c,p,s);
}
int ring_sizes(native_ssd_attention_ring_config *c,size_t *b) {
    return native_ssd_attention_ring_sizes(c,b);
}
''')
        library = tmp/'reference.dylib'
        subprocess.run(['clang', '-shared', '-I', str(ROOT), '-Wall', '-Wextra', '-Werror',
                        str(wrapper), '-o', str(library)], check=True)
        cls.lib = C.CDLL(str(library))
        cls.lib.sizes.argtypes = [C.POINTER(Config), C.POINTER(C.c_size_t)]
        cls.lib.validate.argtypes = [Config, C.POINTER(Page), C.POINTER(C.c_uint32)]
        cls.lib.tail_sizes.argtypes = [C.POINTER(TailConfig), C.POINTER(C.c_size_t)]
        cls.lib.tail_validate.argtypes = [TailConfig, C.POINTER(Page), C.POINTER(C.c_uint32)]
        cls.lib.ring_sizes.argtypes = [C.POINTER(RingConfig), C.POINTER(C.c_size_t)]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_sizes(self):
        c = Config(2, 4, 2, 128, 3, 2, 100, 0, 32, 16)
        b = (C.c_size_t*8)()
        self.assertTrue(self.lib.sizes(C.byref(c), b))
        self.assertEqual(list(b), [4096, 12288, 36, 64, 32, 512, 2048, 4096])
        self.assertAlmostEqual(c.scale, 128**-0.5)
        for field, value in [('heads', 3), ('dim', 32), ('pages', END),
                             ('selection_width', END), ('selection_width', 0),
                             ('position0', 2**31-1), ('window', 2**31), ('rel_dim', 0)]:
            old = getattr(c, field)
            setattr(c, field, value)
            self.assertFalse(self.lib.sizes(C.byref(c), b), field)
            setattr(c, field, old)
        c.pages = c.rel_dim = c.rel_extent = 0
        self.assertTrue(self.lib.sizes(C.byref(c), b))
        self.assertEqual(list(b), [4096, 2, 12, 64, 32, 4, 4, 4096])

    def test_ring_geometry(self):
        c = RingConfig(TailConfig(Config(2, 24, 8, 128, 1, 1, 103, 0, 1024, 16), 1), 8, 3)
        b = (C.c_size_t*12)()
        self.assertTrue(self.lib.ring_sizes(C.byref(c), b))
        self.assertEqual(list(b)[8:], [4096, 4096, 16384, 16384])
        c.ring_count = 7
        self.assertFalse(self.lib.ring_sizes(C.byref(c), b))
        c.ring_count = 3
        c.ring_start = 7
        self.assertTrue(self.lib.ring_sizes(C.byref(c), b))
        c.ring_start = 8
        self.assertFalse(self.lib.ring_sizes(C.byref(c), b))
        c.ring_start = 0
        c.tail.history.position0 = 2
        self.assertFalse(self.lib.ring_sizes(C.byref(c), b))

    def test_metadata(self):
        c = Config(1, 4, 2, 64, 3, 2, 100, 0, 0, 0)
        pages = (Page*3)(Page(96, 5, 0), Page(8, 8, 0), Page(16, 8, 1))
        selection = (C.c_uint32*8)(1, 0, 0, END, 2, END, END, END)
        self.assertTrue(self.lib.validate(c, pages, selection))
        for index, value in [(0, 0), (0, 2), (1, 3), (2, 2)]:
            old = selection[index]
            selection[index] = value
            self.assertFalse(self.lib.validate(c, pages, selection))
            selection[index] = old
        for field, value in [('count', 9), ('count', 0), ('kv_head', 2), ('position', 2**31-1)]:
            old = getattr(pages[0], field)
            setattr(pages[0], field, value)
            self.assertFalse(self.lib.validate(c, pages, selection))
            setattr(pages[0], field, old)
        c.pages = 0
        self.assertTrue(self.lib.validate(c, None, (C.c_uint32*8)(*([END]*8))))

    def test_sparse_stream_math(self):
        rng = np.random.default_rng(49)
        for dim in (64, 128):
            # Physical slab is deliberately shuffled and shared between query heads.
            descriptors = [(96, 5, 0), (8, 8, 0), (92, 8, 1), (64, 8, 0)]
            pages = rng.normal(size=(4, 2, 8, dim)).astype(np.float16)
            pages[0, :, 5:] = np.nan  # padding must never enter the softmax
            selections = [[1, 0], [3, 0], [2], [], [0], [1, 3], [], [2]]
            q = rng.normal(size=(8, dim)).astype(np.float32)
            relative = rng.normal(size=(8, 35)).astype(np.float32)
            weight = rng.normal(size=(40, 35)).astype(np.float32)
            sinks = rng.normal(size=8).astype(np.float32)
            for window in (0, 4):
                for row, selected in enumerate(selections):
                    # Model the kernel's online recurrence on page-local FP16 loads.
                    maximum, total = -np.inf, 0.0
                    result = np.zeros(dim, np.float32)
                    for index in selected:
                        start, count, kh = descriptors[index]
                        self.assertEqual(kh, (row % 4)//2)
                        for i in range(count):
                            distance = 98+row//4-start-i
                            key, value = pages[index, :, i].astype(np.float32)
                            score = -1e9
                            if distance >= 0 and (not window or distance < window):
                                score = q[row]@key / np.sqrt(dim)
                                if distance < len(weight):
                                    score += relative[row]@weight[distance]
                            next_max = max(maximum, score)
                            factor = np.exp(maximum-next_max)
                            prob = np.exp(score-next_max)
                            result = result*factor + value*prob
                            total = total*factor + prob
                            maximum = next_max
                    final = max(maximum, sinks[row])
                    factor = np.exp(maximum-final)
                    result = result*factor/(total*factor + np.exp(sinks[row]-final))
                    # Independently normalize the selected absolute-position logits.
                    keys, values, positions = [], [], []
                    for index in selected:
                        start, count, _ = descriptors[index]
                        keys.extend(pages[index, 0, :count])
                        values.extend(pages[index, 1, :count])
                        positions.extend(range(start, start+count))
                    distances = 98+row//4-np.array(positions, dtype=np.int32)
                    valid = (distances >= 0) & ((distances < window) if window else True)
                    near = valid & (distances < len(weight))
                    keys = np.array(keys, dtype=np.float64).reshape(-1, dim)
                    logits = keys@q[row]/np.sqrt(dim)
                    logits[near] += weight[distances[near]].astype(np.float64)@relative[row]
                    logits[~valid] = -1e9
                    scores = np.append(logits, sinks[row])
                    values = np.vstack((np.array(values).reshape(-1, dim), np.zeros(dim)))
                    probs = np.exp(scores-scores.max())
                    expected = probs@values/probs.sum()
                    np.testing.assert_allclose(result, expected, atol=2e-6, rtol=2e-5)

    def test_tail_metadata(self):
        c = TailConfig(Config(3, 4, 2, 64, 2, 1, 13, 0, 0, 0), 1)
        b = (C.c_size_t*10)()
        self.assertTrue(self.lib.tail_sizes(C.byref(c), b))
        self.assertEqual(list(b)[8:], [768, 768])
        pages = (Page*2)(Page(8, 5, 0), Page(8, 5, 1))
        selection = (C.c_uint32*12)(*([0, 0, 1, 1]*3))
        self.assertTrue(self.lib.tail_validate(c, pages, selection))
        pages[0].count = 6  # would duplicate current token zero
        self.assertFalse(self.lib.tail_validate(c, pages, selection))
        pages[0].count = 5
        c.align_rows = 2
        self.assertFalse(self.lib.tail_sizes(C.byref(c), b))
        c.align_rows = 0
        c.history.pages = 0
        self.assertTrue(self.lib.tail_validate(c, None, (C.c_uint32*12)(*([END]*12))))

    def test_tail_stream_math(self):
        rng = np.random.default_rng(59)
        tokens, heads, kv_heads, old = 4, 6, 2, 13
        for dim in (64, 128):
            k = rng.normal(size=(old+tokens, kv_heads, dim)).astype(np.float16)
            v = rng.normal(size=k.shape).astype(np.float16)
            q = rng.normal(size=(tokens, heads, dim)).astype(np.float32)
            relative = rng.normal(size=(tokens, heads, 35)).astype(np.float32)
            weight = rng.normal(size=(9, 35)).astype(np.float32)
            sinks = rng.normal(size=(tokens, heads)).astype(np.float32)
            # Reverse physical pages, with partial last page and separate tail.
            descriptors = [(8, 5, 1), (0, 8, 1), (8, 5, 0), (0, 8, 0)]
            pages = np.full((4, 2, 8, dim), np.nan, dtype=np.float16)
            for index, (start, count, kh) in enumerate(descriptors):
                pages[index, 0, :count] = k[start:start+count, kh]
                pages[index, 1, :count] = v[start:start+count, kh]
            for align in (False, True):
                for window in (0, 2, 8):
                    for t in range(tokens):
                        for h in range(heads):
                            kh = h//(heads//kv_heads)
                            select = [3, 2] if kh == 0 else [1, 0]
                            if h % 3 == 1:
                                select = select[1:]
                            elif h % 3 == 2:
                                select = []
                            keys, values, positions = [], [], []
                            for index in select:
                                start, count, _ = descriptors[index]
                                keys.extend(pages[index, 0, :count])
                                values.extend(pages[index, 1, :count])
                                positions.extend(range(start, start+count))
                            keys.extend(k[old:, kh])
                            values.extend(v[old:, kh])
                            positions.extend(range(old, old+tokens))
                            maximum, total = -np.inf, 0.
                            numerator = np.zeros(dim)
                            for key, value, pos in zip(keys, values, positions):
                                distance = old+t-pos
                                valid = distance >= 0 and (not window or distance < window)
                                if align and not valid:
                                    continue
                                score = -1e9
                                if valid:
                                    score = q[t, h]@key.astype(np.float32)/np.sqrt(dim)
                                    if distance < len(weight):
                                        score += relative[t, h]@weight[distance]
                                next_max = max(maximum, score)
                                factor = np.exp(maximum-next_max)
                                prob = np.exp(score-next_max)
                                numerator = numerator*factor + value*prob
                                total = total*factor + prob
                                maximum = next_max
                            final = max(maximum, sinks[t, h])
                            factor = np.exp(maximum-final)
                            result = numerator*factor/(total*factor + np.exp(sinks[t, h]-final))
                            # Reference directly addresses contiguous history/tail;
                            # selected positions may be discontinuous or empty.
                            distance = old+t-np.arange(old+tokens)
                            valid = (distance >= 0) & ((distance < window) if window else True)
                            selected = np.isin(np.arange(old+tokens), positions)
                            mask = selected & valid
                            logits = k[:, kh].astype(np.float64)@q[t, h]/np.sqrt(dim)
                            near = mask & (distance < len(weight))
                            logits[near] += weight[distance[near]].astype(np.float64)@relative[t, h]
                            logits[~valid] = -1e9
                            included = mask if align else selected
                            scores = np.append(logits[included], sinks[t, h])
                            vals = np.vstack((v[included, kh], np.zeros(dim)))
                            probs = np.exp(scores-scores.max())
                            np.testing.assert_allclose(result, probs@vals/probs.sum(),
                                                       atol=2e-6, rtol=2e-5)

    def test_absolute_ordered_split_geometry(self):
        # Partial pages, gaps, a non-aligned recent boundary and a wrapped
        # ring must not shift any later key into another dense split.
        for pages in ([(0, 8), (8, 8), (16, 7)], [(0, 3), (9, 5), (19, 4)], []):
            ring_begin, position0, tokens = 23, 70, 8
            ring_capacity, ring_start = 64, 49
            for align in (False, True):
                for row in range(tokens):
                    end = position0 + (row + 1 if align else tokens)
                    selected = {p+i for p, count in pages for i in range(count)}
                    selected.update(range(ring_begin, end))
                    for split in range(4):
                        def offsets(begin, count):
                            return range((split-begin) % 4, count, 4)

                        archive = [p+i for p, count in pages for i in offsets(p, count)]
                        ring = [ring_begin+i for i in offsets(ring_begin, position0-ring_begin)]
                        tail = [position0+i for i in offsets(position0, end-position0)]
                        self.assertEqual(archive + ring + tail,
                                         [j for j in range(split, end, 4) if j in selected])
                        for j in ring:
                            i = j-ring_begin
                            remaining = ring_capacity-ring_start
                            physical = ring_start+i if i < remaining else i-remaining
                            self.assertEqual(physical, (ring_start+i) % ring_capacity)

    def test_grouped_ordered_split_geometry(self):
        # Pairing must never cross KV heads, even for odd repeat counts.
        # Differing selections (including early sentinels and rejected pages)
        # must leave each head's chronological split membership unchanged.
        descriptors = [(0, 8, 0), (9, 5, 0), (17, 4, 0),
                       (0, 8, 1), (9, 5, 1), (17, 4, 1)]
        choices = [[0, 1, END], [0, 2, END], [1, END, END],
                   [3, 4, 5], [3, 4, END], [0, 5, END]]
        heads, kv_heads, position0, ring_begin, tokens = 6, 2, 70, 23, 8
        repeats = heads // kv_heads
        pairs = (repeats + 1) // 2
        for split in range(4):
            covered = []
            for group in range(kv_heads * pairs):
                kvhead, first = group // pairs, (group % pairs) * 2
                rows = list(range(kvhead*repeats+first,
                                  kvhead*repeats+min(first+2, repeats)))
                covered.extend(rows)
                streams = {row: [] for row in rows}
                page_end = {row: 0 for row in rows}
                live = set(rows)
                for j in range(3):
                    selected = {}
                    for row in rows:
                        if row not in live:
                            continue
                        index = choices[row][j]
                        if index == END:
                            live.remove(row)
                            continue
                        start, count, kh = descriptors[index]
                        if kh != kvhead or start < page_end[row]:
                            continue
                        page_end[row] = start + count
                        selected.setdefault(index, []).append(row)
                    for index, consumers in selected.items():
                        start, count, _ = descriptors[index]
                        for key in range(start+(split-start) % 4, start+count, 4):
                            for row in consumers:
                                streams[row].append(key)
                for row in rows:
                    streams[row].extend(range(ring_begin+(split-ring_begin) % 4,
                                              position0+tokens, 4))
                    expected = set(range(ring_begin, position0+tokens))
                    for index in choices[row]:
                        if index == END:
                            break
                        start, count, kh = descriptors[index]
                        if kh == row//repeats:
                            expected.update(range(start, start+count))
                    self.assertEqual(streams[row], [key for key in sorted(expected)
                                                    if key % 4 == split])
            self.assertEqual(covered, list(range(heads)))

    def test_offline_compile(self):
        subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-c', '-fno-fast-math',
                        str(ROOT/'native_ssd_attention_metal.metal'), '-o',
                        str(Path(self.tmp.name)/'ssd.air')], check=True)
        subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror', '-fsyntax-only',
                        str(ROOT/'native_ssd_attention_metal.m')], check=True)


if __name__ == '__main__':
    unittest.main()
