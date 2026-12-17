"""Synthetic files and Objective-C mocks; no Metal device or checkpoint."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class HotStoreTest(unittest.TestCase):
    def test_preflight_loading_and_resident_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'store'
            subprocess.run(['clang', '-I', str(ROOT), '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                            '-framework', 'Foundation', 'tests/qwen4/experts/test_native_qwen4_hot_store.m',
                            '-o', exe], cwd=ROOT, check=True)
            subprocess.run([exe], check=True)


if __name__ == '__main__':
    unittest.main()
