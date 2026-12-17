"""Opt-in actual GPU parity/latency: python -m tests.ssd.test_native_ssd_attention_metal_gpu --gpu.

Default invocation compiles and verifies CPU staging only; unittest discovery never submits GPU work.
Staging uses the real SSDSlot with no application hot cache; OS caching may occur.
GPU times exclude staging, allocation, compilation, warmup and readback.
Reported allocation is logical Metal buffer length, not measured physical RSS.
The full FP16 history is retained on CPU solely as the independent oracle;
64-dimension cases read real 128-dimension disk pages and stage a 64-dim slice.
"""
import argparse
import ctypes as C
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from tests import ROOT
from ssd_sparse_kv import SSDSlot, HEADS, DIM, PAGE_TOKENS, PAGE_BYTES
from tests.ssd.test_native_ssd_attention_metal import Config, END
from tests.inkling.test_native_kv_metal import Config as DenseConfig


def build(directory):
    library = Path(directory) / 'ssd_fixture.dylib'
    subprocess.run(['clang', '-I', str(ROOT), '-shared', '-fobjc-arc', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-framework', 'Foundation', '-framework', 'Metal', '-framework', 'QuartzCore',
                    *(str(ROOT / name) for name in ('native_ssd_attention_metal.m',
                       'native_kv_metal.m', 'tests/ssd/test_native_ssd_attention_metal_gpu.m')),
                    '-o', str(library)], check=True)
    for name in ('native_ssd_attention_metal', 'native_kv_metal'):
        subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-c', '-fno-fast-math',
                        str(ROOT / (name + '.metal')), '-o', str(Path(directory) / (name + '.air'))],
                       check=True)
        subprocess.run(['xcrun', '-sdk', 'macosx', 'metallib',
                        str(Path(directory) / (name + '.air')), '-o',
                        str(Path(directory) / (name + '.metallib'))], check=True)
    return library


def expected(kv, q, relative, weight, sinks, position, window, choices):
    """Materialized double-precision softmax from original logical history."""
    tokens, heads, dim = q.shape
    out = np.zeros_like(q)
    for t in range(tokens):
        for h in range(heads):
            kh = h // (heads // HEADS)
            positions = np.array([p for b in choices[t][h]
                                  for p in range(b * PAGE_TOKENS,
                                      min((b+1)*PAGE_TOKENS, kv.shape[2]))], dtype=np.int64)
            dist = position + t - positions
            valid = (dist >= 0) & ((dist < window) if window else True)
            keys = kv[0, kh, positions].astype(np.float64)
            logits = keys @ q[t, h] / np.sqrt(dim)
            near = valid & (dist < len(weight))
            if len(weight):
                logits[near] += weight[dist[near]].astype(np.float64) @ relative[t, h]
            logits[~valid] = -1e9
            scores = np.append(logits, sinks[t, h])
            prob = np.exp(scores - scores.max())
            out[t, h] = prob[:-1] @ kv[1, kh, positions].astype(np.float64) / prob.sum()
    return out


def stage(slot, q, position, budget):
    """Deduplicate per-row selections, stage only their union in reverse physical order."""
    tokens, heads, dim = q.shape
    start = time.perf_counter()
    before = slot.read_bytes
    ranking_q = np.pad(q, ((0, 0), (0, 0), (0, DIM-dim)))
    choices = [[list(slot.select(ranking_q[t, h], h // (heads // HEADS), position+t,
                       position+t-8, 8, budget)) for h in range(heads)] for t in range(tokens)]
    union = sorted({(b, h // (heads // HEADS)) for row in choices
                    for h, blocks in enumerate(row) for b in blocks}, reverse=True)
    indices = {key: i for i, key in enumerate(union)}
    pages = np.full((len(union), 2, 8, dim), np.nan, dtype=np.float16)
    descriptors = np.empty((len(union), 3), dtype=np.uint32)
    for i, (block, kh) in enumerate(union):
        count = min(8, slot.length - block*8)
        pages[i, :, :count] = slot._read(block, kh)[:, :count, :dim]
        descriptors[i] = block*8, count, kh
    width = max(1, max(len(blocks) for row in choices for blocks in row))
    selection = np.full((tokens, heads, width), END, dtype=np.uint32)
    for t, row in enumerate(choices):
        for h, blocks in enumerate(row):
            selection[t, h, :len(blocks)] = [indices[b, h // (heads // HEADS)] for b in blocks]
    read = slot.read_bytes - before
    assert read == len(union)*PAGE_BYTES and not slot.hot
    assert len(union) <= tokens*heads*width
    if budget is not None:
        # One sink page and at most three local/tail pages in this fixture.
        assert len(union) <= HEADS*4 + tokens*heads*budget
    return choices, pages, descriptors, selection, (time.perf_counter()-start)*1000, read


def dispatch(run, directory, sparse, dense, arrays, resident, repeats):
    output = arrays[-1]
    output.fill(np.nan)
    pointers = (C.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
    times = (C.c_double * 3)()
    allocated = C.c_size_t()
    shader = 'native_kv_metal.metallib' if resident else 'native_ssd_attention_metal.metallib'
    if not run(str(directory / shader).encode(), sparse, dense, resident, pointers,
               repeats, times, C.byref(allocated)):
        raise RuntimeError('Metal dispatch failed')
    assert allocated.value == sum(a.nbytes for a in arrays)
    assert np.isfinite(output).all()
    return list(times), allocated.value


def fixture(library, repeats, use_gpu):
    if use_gpu:
        run = C.CDLL(str(library)).run_ssd_fixture
        run.argtypes = [C.c_char_p, Config, DenseConfig, C.c_int, C.POINTER(C.c_void_p),
                        C.c_uint, C.POINTER(C.c_double), C.POINTER(C.c_size_t)]
    rng = np.random.default_rng(549)
    tokens, heads = 5, 24
    for dim, length in ((64, 69), (128, 69), (128, 1029)):
        position = length - tokens
        kv = rng.normal(size=(2, HEADS, length, DIM)).astype(np.float16)
        with tempfile.TemporaryDirectory() as directory:
            slot = SSDSlot(directory, hot_pages=0)
            try:
                slot.append(0, kv)
                for window, rel_dim in ((0, 35), (17, 0)):
                    q = rng.normal(size=(tokens, heads, dim)).astype(np.float32)
                    relative = rng.normal(size=(tokens, heads, rel_dim)).astype(np.float32)
                    weight = rng.normal(size=(48 if rel_dim else 0, rel_dim)).astype(np.float32)
                    sinks = rng.normal(size=(tokens, heads)).astype(np.float32)
                    rel_buffer = relative if rel_dim else np.zeros(1, np.float32)
                    weight_buffer = weight if rel_dim else np.zeros(1, np.float32)
                    for budget in (0, 2, 8, None):
                        choices, pages, desc, selection, stage_ms, read = stage(slot, q, position, budget)
                        c = Config(tokens, heads, HEADS, dim, len(pages), selection.shape[-1],
                                   position, window, len(weight), rel_dim, dim**-.5)
                        expected_out = expected(kv[..., :dim], q, relative, weight, sinks, position, window, choices)
                        if length > 1000 and budget in (0, 2):
                            assert pages.nbytes < kv[..., :dim].nbytes
                        for i, (pos, count, kh) in enumerate(desc):
                            np.testing.assert_array_equal(pages[i, :, :count],
                                                          kv[:, kh, pos:pos+count, :dim])
                            assert np.isnan(pages[i, :, count:]).all()
                        assert np.isfinite(expected_out).all()
                        if budget is None:
                            assert len(pages) == HEADS*((length+7)//8)
                        if not use_gpu:
                            continue
                        out = np.empty_like(q)
                        times, allocated = dispatch(run, library.parent, c, DenseConfig(), [q, pages, desc, selection,
                            sinks, rel_buffer, weight_buffer, out], False, repeats)
                        np.testing.assert_allclose(out, expected_out, atol=3e-5, rtol=2e-4)
                        print(f'dim={dim} length={length} window={window} budget={budget} pages={len(pages)} '
                              f'width={c.selection_width} read_bytes={read} slab_bytes={pages.nbytes} '
                              f'allocated_buffer_bytes={allocated} index_bytes={slot.summary()["index_bytes"]} '
                              f'stage_ms={stage_ms:.3f} '
                              f'upload_ms={times[0]:.3f} gpu_ms={times[1]:.3f} wall_ms={times[2]:.3f} '
                              f'max_error={np.max(abs(out-expected_out)):.3g}', flush=True)
                        if budget is None:
                            dense = DenseConfig(tokens, heads, HEADS, dim, position, 0, position,
                                                position, window, len(weight), rel_dim, dim**-.5)
                            ck, cv = [np.ascontiguousarray(x[:, :position, :dim]) for x in kv]
                            tk, tv = [np.ascontiguousarray(x[:, position:, :dim].transpose(1, 0, 2)) for x in kv]
                            dense_out = np.empty_like(q)
                            timing, dense_bytes = dispatch(run, library.parent, c, dense, [q, ck, cv, tk, tv, sinks,
                                rel_buffer, weight_buffer, dense_out], True, repeats)
                            np.testing.assert_allclose(dense_out, expected_out, atol=3e-5, rtol=2e-4)
                            np.testing.assert_allclose(out, dense_out, atol=3e-5, rtol=2e-4)
                            print(f'resident dim={dim} length={length} window={window} allocated_buffer_bytes={dense_bytes} '
                                  f'upload_ms={timing[0]:.3f} gpu_ms={timing[1]:.3f} wall_ms={timing[2]:.3f} '
                                  f'max_error={np.max(abs(out-dense_out)):.3g}', flush=True)
            finally:
                slot.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', help='explicitly submit Metal work')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    with tempfile.TemporaryDirectory() as directory:
        library = build(directory)
        fixture(library, args.repeats, args.gpu)
        if not args.gpu:
            print('Offline compilation and CPU staging passed; no GPU work submitted.')
