"""CPU mock and offline compiler only; no Metal device or command queue."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class ScatterTest(unittest.TestCase):
    def test_mock_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'scatter'
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_scatter.m', 'tests/qwen4/experts/test_native_qwen4_scatter.m',
                            '-o', exe], cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-Werror', '-c',
                            'qwen4_scatter.metal', '-o', Path(tmp) / 'scatter.air'],
                           cwd=ROOT, check=True)
