"""CPU command mock and offline Metal compilation only."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class SwiGLUTest(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'encoder'
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_swiglu.m', 'tests/qwen4/experts/test_native_qwen4_swiglu.m',
                            '-o', exe], cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                            '-Werror', '-c', ROOT / 'qwen4_swiglu.metal',
                            '-o', Path(tmp) / 'swiglu.air'], check=True)


if __name__ == '__main__':
    unittest.main()
