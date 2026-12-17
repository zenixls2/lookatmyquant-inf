"""Actual GPU attention and cache mutation checks, independent of MLX."""
import ctypes as C
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from tests import ROOT
from tests.inkling.test_native_kv_metal import Config, stream


def main():
    rng = np.random.default_rng(218)
    with tempfile.TemporaryDirectory() as directory:
        library = Path(directory) / "kv.dylib"
        subprocess.run([
            "clang", "-I", str(ROOT), "-shared", "-fobjc-arc", "-O2", "-framework", "Foundation",
            "-framework", "Metal", str(ROOT / "native_kv_metal.m"),
            str(ROOT / "tests/inkling/test_native_kv_metal_gpu.m"), "-o", str(library),
        ], check=True)
        run = C.CDLL(str(library)).run_kv
        run.argtypes = [C.c_char_p, Config, C.c_int, C.POINTER(C.c_void_p),
                        C.POINTER(C.c_double)]
        for dim in (64, 128):
            for old, window in ((0, 0), (253, 0), (1021, 1024)):
                c = Config(8, 24, 8, dim, old + 16, old + 12, old,
                           old + 100, window, 64, 35, 1 / np.sqrt(dim))
                def normal(shape, dtype=np.float32):
                    return rng.normal(size=shape).astype(dtype)
                q = normal((8, 24, dim))
                ck, cv = [normal((8, c.capacity, dim), np.float16) for _ in range(2)]
                tk, tv = [normal((8, 8, dim), np.float16) for _ in range(2)]
                sink, rel, weight = normal((8, 24)), normal((8, 24, 35)), normal((64, 35))
                expected = stream(q, ck, cv, tk, tv, sink, rel, weight, c)
                for commit in (0, 1, 2):
                    arrays = [x.copy() for x in (q, ck, cv, tk, tv, sink, rel, weight)]
                    arrays.append(np.zeros_like(q))
                    pointers = (C.c_void_p * 9)(*(x.ctypes.data for x in arrays))
                    ms = C.c_double()
                    assert run(str(ROOT / "native_kv_metal.metal").encode(),
                               c, commit, pointers, C.byref(ms))
                    retry_expected = expected
                    if commit == 2:
                        retry_config = Config.from_buffer_copy(c)
                        retry_config.old += 3
                        retry_config.position0 += 3
                        prefix_k, prefix_v = ck.copy(), cv.copy()
                        for t in range(3):
                            index = (c.origin + c.old + t) % c.capacity
                            prefix_k[:, index], prefix_v[:, index] = tk[t], tv[t]
                        retry_expected = stream(q, prefix_k, prefix_v, tv, tk,
                                                sink, rel, weight, retry_config)
                    np.testing.assert_allclose(arrays[8], retry_expected, atol=8e-6, rtol=8e-5)
                    for index, initial, tail in ((1, ck, tk), (2, cv, tv)):
                        expected_cache = initial.copy()
                        if commit:
                            for t in range(c.tokens):
                                expected_cache[:, (c.origin+c.old+t) % c.capacity] = tail[t]
                        if commit == 2:
                            replacement = tv if index == 1 else tk
                            for t in range(c.tokens):
                                expected_cache[:, (c.origin+c.old+3+t) % c.capacity] = replacement[t]
                        np.testing.assert_array_equal(arrays[index], expected_cache)
                    print(f"dim={dim} old={old} window={window} commit={commit} "
                          f"max_error={np.max(np.abs(arrays[8]-retry_expected)):.8g} "
                          f"gpu_ms={ms.value:.3f}", flush=True)


if __name__ == "__main__":
    main()
