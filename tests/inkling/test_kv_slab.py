"""CPU-only synthetic global FP16 slab tests."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class KVSlabTests(unittest.TestCase):
    def test_sequential_and_transactional(self):
        flags = [os.environ.get("CC", "cc"), "-I", str(ROOT), "-std=c99", "-Wall", "-Wextra",
                 "-Werror", "-pedantic"]
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "kv_slab.o"
            exe = Path(tmp) / "test_kv_slab"
            subprocess.run([*flags, "-Dcalloc=kv_test_calloc", "-c",
                            str(ROOT / "kv_slab.c"), "-o", str(obj)], check=True)
            subprocess.run([*flags, str(obj), str(ROOT / "array_layout.c"),
                            str(ROOT / "tests/inkling/test_kv_slab.c"), "-o", str(exe)], check=True)
            for lazy in ("0", "1"):
                subprocess.run([str(exe)], env={**os.environ, "NATIVE_KV_LAZY_ALLOC": lazy},
                               check=True)


if __name__ == "__main__":
    unittest.main()
