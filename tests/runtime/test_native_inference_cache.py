"""CPU-only synthetic inference cache checks."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class NativeInferenceCacheTests(unittest.TestCase):
    def test_cache_primitives(self):
        flags = [os.environ.get("CC", "cc"), "-I", str(ROOT), "-std=c99", "-Wall", "-Wextra",
                 "-Werror", "-pedantic"]
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "cache.o"
            exe = Path(tmp) / "test_cache"
            subprocess.run([*flags, "-Dcalloc=cache_test_calloc", "-c",
                            str(ROOT / "native_inference_cache.c"), "-o", str(obj)], check=True)
            subprocess.run([*flags, str(obj), str(ROOT / "kv_slab.c"),
                            str(ROOT / "array_layout.c"),
                            str(ROOT / "tests/runtime/test_native_inference_cache.c"),
                            "-o", str(exe)], check=True)
            for lazy in ("0", "1"):
                subprocess.run([str(exe)], env={**os.environ, "NATIVE_KV_LAZY_ALLOC": lazy},
                               check=True)
