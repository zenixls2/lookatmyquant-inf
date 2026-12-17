"""Compile-only by default; --gpu runs serialized opt-in streaming GPU parity."""
import argparse
import ctypes as C
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from tests import ROOT
from tests.ssd.test_native_ssd_attention_metal import Config


class Tail(C.Structure):
    _fields_ = [('history', Config), ('align_rows', C.c_uint32)]


class Ring(C.Structure):
    _fields_ = [('tail', Tail), ('ring_capacity', C.c_uint32),
                ('ring_count', C.c_uint32), ('ring_start', C.c_uint32)]


def build(directory):
    directory = Path(directory)
    library = directory / 'stream.dylib'
    subprocess.run(['clang', '-I', str(ROOT), '-shared', '-fobjc-arc', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-framework', 'Foundation', '-framework', 'Metal',
                    str(ROOT / 'native_ssd_stream_metal.m'),
                    str(ROOT / 'tests/ssd/test_native_ssd_stream_metal.m'),
                    '-o', str(library)], check=True)
    air, metal = directory / 'stream.air', directory / 'stream.metallib'
    subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-c', '-fno-fast-math',
                    str(ROOT / 'native_ssd_stream_metal.metal'), '-o', str(air)], check=True)
    subprocess.run(['xcrun', '-sdk', 'macosx', 'metallib', str(air),
                    '-o', str(metal)], check=True)
    lib = C.CDLL(str(library))
    lib.run_ssd_stream_fixture.argtypes = [C.c_char_p, Ring, C.c_uint32,
                                         C.POINTER(C.c_void_p)]
    lib.run_ssd_stream_fixture.restype = C.c_int
    return lib, metal


class CompileTests(unittest.TestCase):
    def test_compile_without_creating_device(self):
        with tempfile.TemporaryDirectory() as directory:
            build(directory)

    def test_persistent_state_sizes_do_not_grow_with_history(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'sizes.c'
            source.write_text(
                '#include "native_ssd_stream_metal.h"\n'
                'int sizes(native_ssd_attention_ring_config *c,size_t *b) {'
                'return native_ssd_stream_sizes(c,b);}\n')
            path = Path(directory) / 'sizes.dylib'
            subprocess.run(['clang', '-shared', '-Wall', '-Wextra', '-Werror',
                            '-I', str(ROOT), str(source), '-o', str(path)], check=True)
            lib = C.CDLL(str(path))
            lib.sizes.argtypes = [C.POINTER(Ring), C.POINTER(C.c_size_t)]
            config = Ring(Tail(Config(3, 24, 8, 128, 3, 4, 203, 0, 19, 40), 1), 8, 3, 7)
            sizes = (C.c_size_t*14)()
            self.assertTrue(lib.sizes(C.byref(config), sizes))
            state = list(sizes)[12:]
            self.assertEqual(state, [3*24*128*4, 3*24*2*4])
            config.tail.history.pages = 17
            config.tail.history.selection_width = 18
            self.assertTrue(lib.sizes(C.byref(config), sizes))
            self.assertEqual(list(sizes)[12:], state)
            config.ring_start = 8
            self.assertFalse(lib.sizes(C.byref(config), sizes))


def gpu(report_path=None):
    power = subprocess.check_output(['pmset', '-g', 'batt'], text=True)
    if "'AC Power'" not in power:
        raise RuntimeError('GPU validation requires AC power')
    with tempfile.TemporaryDirectory() as directory:
        lib, metal = build(directory)
        results = []
        rng = np.random.default_rng(347)
        configurations = [(dim, heads, window, 200, 3, False)
                          for dim in (64, 128) for heads in (8, 24) for window in (0, 48)]
        configurations += [(64, 8, 0, 0, 0, False), (128, 24, 48, 0, 3, False),
                           (128, 24, 0, 200, 3, True), (64, 8, 0, 8, 0, True)]
        for dim, heads, window, history, ring_count, sharp in configurations:
            tokens, ring_capacity, ring_start = 3, 8, 7
            position = history + ring_count
            length = position + tokens
            kv = rng.normal(size=(2, 8, length, dim)).astype(np.float16)
            q = rng.normal(size=(tokens, heads, dim)).astype(np.float32)
            if sharp:
                kv[0, :, :, 0] = -4
                kv[0, :, 0, 0] = 100
                q[:, :, 0] = 100  # Stable softmax with logits > 800.
            relative = rng.normal(size=(tokens, heads, 40)).astype(np.float32)*.1
            weight = rng.normal(size=(19, 40)).astype(np.float32)
            sinks = rng.normal(size=(tokens, heads)).astype(np.float32)
            sinks[:, ::2] = -np.inf
            # Reverse physical order: not just chronological batch splitting.
            descriptors = np.array([(b*8, 8, h) for b in range(history//8)
                                    for h in range(8)][::-1], np.uint32).reshape(-1, 3)
            pages = np.array([kv[:, h, p:p+count] for p, count, h in descriptors],
                             np.float16).reshape(-1, 2, 8, dim)
            tail = np.ascontiguousarray(kv[:, :, position:].transpose(0, 2, 1, 3))
            ring = np.zeros((2, 8, ring_capacity, dim), np.float16)
            for i in range(ring_count):
                ring[:, :, (ring_start+i)%ring_capacity] = kv[:, :, history+i]
            expected = np.zeros_like(q)
            for t in range(tokens):
                positions = np.arange(position+t+1)
                if window:
                    positions = positions[position+t-positions < window]
                distances = position+t-positions
                for h in range(heads):
                    kh = h//(heads//8)
                    scores = kv[0, kh, positions].astype(np.float64) @ q[t, h] / np.sqrt(dim)
                    near = distances < len(weight)
                    scores[near] += weight[distances[near]].astype(np.float64) @ relative[t, h]
                    maximum = max(scores.max(), float(sinks[t, h]))
                    probabilities = np.exp(scores-maximum)
                    denominator = probabilities.sum() + np.exp(float(sinks[t, h])-maximum)
                    expected[t, h] = probabilities @ kv[1, kh, positions].astype(np.float64) / denominator
            for chunk in (1, 3, 17):
                output = np.full_like(q, np.nan)
                host = [q, pages, descriptors, np.zeros(1, np.uint32), sinks,
                        relative, weight, output, tail[0], tail[1], ring[0], ring[1]]
                host = [np.ascontiguousarray(x) for x in host]
                config = Ring(Tail(Config(tokens, heads, 8, dim, len(pages), 1,
                    position, window, len(weight), 40, dim**-.5), 1),
                    ring_capacity, ring_count, ring_start)
                pointers = (C.c_void_p*12)(*(x.ctypes.data for x in host))
                if not lib.run_ssd_stream_fixture(str(metal).encode(), config, chunk, pointers):
                    raise RuntimeError('native streaming fixture failed')
                np.testing.assert_allclose(host[7], expected, atol=5e-5, rtol=5e-5)
                results.append(dict(dim=dim, heads=heads, window=window,
                    history_tokens=history, resident_ring_tokens=ring_count,
                    sharp_attention=sharp, chunk_pages=chunk,
                    max_absolute_error=float(np.max(np.abs(
                        host[7].astype(np.float64)-expected.astype(np.float64))))))
        report = dict(passed=True, cases=len(results), atol=5e-5, rtol=5e-5,
                      max_absolute_error=max(x['max_absolute_error'] for x in results),
                      ac_power_check=power.strip(), physical_ssd_reads_measured=False,
                      full_model_qualified=False, results=results)
        if report_path is not None:
            with Path(report_path).open('x') as destination:
                destination.write(json.dumps(report, indent=2)+'\n')
        print(f"PASS: {len(results)} streaming GPU cases; "
              f"max absolute error {report['max_absolute_error']:.9g}; "
              'dim64/128, heads8/24, window/relative bias, wrapped resident ring, '
              'causal tail, empty history, sharp logits>800, chunks1/3/17')
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.gpu:
        gpu(args.output)
    else:
        unittest.main(argv=[__file__])
